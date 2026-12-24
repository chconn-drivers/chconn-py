"""`AsyncClient`: the calls of `Client` as coroutines.

The queries run on the same native runtime as the sync client's. A coroutine
waits for it with one trip through its event loop per block, and makes the
Python values on the loop's thread. An insert reads its data on a thread.
"""

import asyncio
import contextvars
import functools
import itertools
import weakref
from contextlib import asynccontextmanager

from . import _arrow, _native
from ._native import (
    Client,
    _close,
    _start_arrow,
    _start_connection,
    _start_insert,
    _start_rows,
    _start_timezone,
)
from ._result import QueryResult


class _Waker:
    """Wakes one event loop for the waits that are done. Only the loop holds it,
    as a reader of its socket, so it goes, and the socket, when that is closed."""

    def __init__(self, loop):
        self.native = _native._Waker()
        self.waits = {}
        self.numbers = itertools.count()
        # The loop keeps the context it is given: not that of the caller.
        contextvars.Context().run(loop.add_reader, self.native.fileno(), self.wake)

    def wake(self):
        for n in self.native.take():
            woken = self.waits.pop(n, None)
            if woken is not None and not woken.done():
                woken.set_result(None)


# A weak reference to the `_Waker` of each loop; `_no_waker` for one without.
_wakers: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _no_waker():
    return None


def _waker(loop):
    """The `_Waker` of `loop`; `None` when it can have none: on Windows, or on a
    loop without `add_reader`."""
    try:
        ref = _wakers.get(loop)
        if ref is _no_waker:
            return None
        waker = ref and ref()
        if waker is None:
            _wakers[loop] = _no_waker
            waker = _Waker(loop)
            _wakers[loop] = weakref.ref(waker)
        return waker
    except Exception:
        return None


async def _wait(notify, forget=None):
    """Waits until what is given to `notify` is told, on any thread; `forget` is
    given it when this is cancelled."""
    loop = asyncio.get_running_loop()
    woken = loop.create_future()
    waker = _waker(loop)
    if waker is not None:
        n = next(waker.numbers)
        waker.waits[n] = woken
        done = waker.native, n
    else:
        def wake():
            if not woken.done():
                woken.set_result(None)

        done = functools.partial(loop.call_soon_threadsafe, wake)
    try:
        notify(done)
        await woken
    except BaseException:
        if waker is not None:
            waker.waits.pop(n, None)
        if forget is not None:
            forget(done)
        raise


async def _call(call):
    """The result of a native call; the call is stopped if this is."""
    try:
        while True:
            await _wait(call._notify)
            done = call.done()
            call._report()
            if done:
                return call.result()
    except BaseException:
        call.cancel()
        raise


async def _take(stream, *into):
    """Takes the next block of a native stream; False at its end."""
    while True:
        taken = stream._take(*into)
        if taken is None:
            return False
        if taken:
            return True
        await _wait(stream._notify, stream._forget)


@asynccontextmanager
async def _closing(thing, close, cancel):
    """`thing`, closed at the end with the native function `close`, or after an
    error with `cancel`, which does not wait."""
    try:
        yield thing
    except BaseException:
        # The error is raised at once: a silent server may take seconds, and
        # nothing can be awaited in a task dropped with its loop closed.
        cancel()
        raise
    await _wait(close)


class _Blocks:
    """Iterates over the blocks of a native stream: `make` makes an item of what
    `_take` put into a list. Not a generator, which a cancelled `anext()` would
    end: this one goes on with the block that came meanwhile."""

    def __init__(self, stream, make, /):
        self._stream = stream
        self._make = make
        self._ended = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._ended or not await _take(self._stream, got := []):
            self._ended = True
            raise StopAsyncIteration
        return self._make(got)


class _Rows:
    """Iterates over the rows of a native stream, as `_Blocks`."""

    def __init__(self, stream, /):
        self._blocks = _Blocks(stream, iter)
        self._rows = iter(())
        self._waiting = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        for row in self._rows:
            return row
        if self._waiting:    # two blocks would come, for one place
            raise RuntimeError("another task is already waiting for this iterator's next row")
        self._waiting = True
        try:
            self._rows = await anext(self._blocks)
        finally:
            self._waiting = False
        return next(self._rows)


class AsyncRowStream:
    """The rows of a running query, from `AsyncClient.query_rows_stream`."""

    def __init__(self, stream, /):
        self._stream = stream

    @property
    def column_names(self):
        return self._stream.column_names

    @property
    def column_types(self):
        return self._stream.column_types

    @property
    def query_id(self):
        return self._stream.query_id

    def blocks(self):
        """Each block's rows, as a list of tuples."""
        return _Blocks(self._stream, lambda rows: rows)

    def __aiter__(self):
        return _Rows(self._stream)

    async def close(self):
        """Cancels the query if it is still running, and waits until its
        connection is free."""
        await _wait(self._stream._close)


class AsyncArrowStream:
    """The batches of a running query, from `AsyncClient.query_arrow_stream`."""

    def __init__(self, stream, /):
        self._stream = stream

    @property
    def schema(self):
        """The result's `pyarrow.Schema`."""
        return self._stream.schema

    def __aiter__(self):
        import pyarrow as pa

        return _Blocks(self._stream, lambda got: pa.record_batch(got[0]))

    async def close(self):
        """Cancels the query if it is still running, and waits until its
        connection is free."""
        await _wait(self._stream._close)


class AsyncClient:
    """`Client` for asyncio: the same arguments and methods, awaited."""

    def __init__(self, url=None, **options):
        self._client = Client(url, **options)

    async def server_timezone(self):
        """The server's time zone."""
        return await _call(_start_timezone(self._client))

    async def ping(self):
        """Checks that a connection can be opened and runs a query on it."""
        await self.command("SELECT 1")

    async def command(self, sql, *, parameters=None, settings=None, timeout=None, query_id=None,
                      on_progress=None):
        """See `Client.command`."""
        stream = await _call(_start_rows(self._client, sql, parameters, settings, timeout,
                                         query_id, on_progress, True, False))
        if stream is None:  # an INSERT
            return None
        first = []
        async with _closing(stream, stream._close, stream._cancel):
            if await _take(stream, first, True):
                while await _take(stream, None):
                    pass
        return first[0] if first else None

    async def query(self, sql, *, parameters=None, settings=None, timeout=None, query_id=None,
                    on_progress=None):
        """See `Client.query`."""
        rows = []
        async with self._rows(sql, parameters, settings, timeout, query_id, on_progress) as s:
            while await _take(s, rows):
                pass
        return QueryResult(s.column_names, s.column_types, rows, s.query_id)

    async def query_np(self, sql, *, parameters=None, settings=None, timeout=None, query_id=None,
                       on_progress=None):
        """See `Client.query_np`."""
        from . import _numpy  # noqa: F401  a missing NumPy raises before the query

        async with self._rows(sql, parameters, settings, timeout, query_id, on_progress) as s:
            arrays = s._arrays()
            while await _take(s, arrays):
                pass
        return arrays.finish()

    @asynccontextmanager
    async def query_rows_stream(self, sql, *, parameters=None, settings=None, timeout=None,
                                query_id=None, on_progress=None):
        """An `AsyncRowStream` for `async with`: see `Client.query_rows_stream`."""
        async with self._rows(sql, parameters, settings, timeout, query_id, on_progress,
                              lent=True) as s:
            yield AsyncRowStream(s)

    @asynccontextmanager
    async def query_arrow_stream(self, sql, *, parameters=None, settings=None, timeout=None,
                                 query_id=None, on_progress=None, strings="utf8",
                                 low_cardinality="dictionary"):
        """An `AsyncArrowStream` for `async with`: see `Client.query_arrow_stream`."""
        async with self._arrow(None, sql, parameters, settings, timeout, query_id, on_progress,
                               strings, low_cardinality) as s:
            yield AsyncArrowStream(s)

    async def query_arrow(self, sql, *, parameters=None, settings=None, timeout=None,
                          query_id=None, on_progress=None, strings="utf8",
                          low_cardinality="dictionary"):
        """See `Client.query_arrow`."""
        return await self._arrow_to("read_all", sql, parameters, settings, timeout, query_id,
                                    on_progress, strings, low_cardinality)

    async def query_df(self, sql, *, parameters=None, settings=None, timeout=None, query_id=None,
                       on_progress=None, strings="utf8", low_cardinality="dictionary"):
        """See `Client.query_df`."""
        return await self._arrow_to("to_pandas", sql, parameters, settings, timeout, query_id,
                                    on_progress, strings, low_cardinality)

    async def query_polars(self, sql, *, parameters=None, settings=None, timeout=None,
                           query_id=None, on_progress=None, strings="view",
                           low_cardinality="dictionary"):
        """See `Client.query_polars`."""
        return await self._arrow_to("to_polars", sql, parameters, settings, timeout, query_id,
                                    on_progress, strings, low_cardinality)

    async def insert(self, table, data, *, column_names=None, settings=None, timeout=None,
                     query_id=None):
        """See `Client.insert`. `data` is read on another thread."""
        return await self._insert("insert", table, data, column_names, settings, timeout, query_id)

    async def insert_arrow(self, table, data, *, settings=None, timeout=None, query_id=None):
        """See `Client.insert_arrow`. `data` is read on another thread."""
        return await self._insert("insert_arrow", table, data, None, settings, timeout, query_id)

    async def insert_df(self, table, df, *, settings=None, timeout=None, query_id=None):
        """See `Client.insert_df`. `df` is read on another thread."""
        return await self._insert("insert_df", table, df, None, settings, timeout, query_id)

    @asynccontextmanager
    async def connection(self):
        """An `AsyncConnection` for `async with`: see `Client.connection`."""
        conn = await _call(_start_connection(self._client))
        async with _closing(AsyncConnection(conn), lambda done: _close(conn, done),
                            lambda: _close(conn)) as c:
            yield c

    async def close(self):
        """See `Client.close`."""
        await _wait(lambda done: _close(self._client, done))

    async def __aenter__(self):
        return self

    async def __aexit__(self, ty, value, tb):
        await self.close()

    @asynccontextmanager
    async def _rows(self, *args, lent=False):
        stream = await _call(_start_rows(self._client, *args, False, lent))
        async with _closing(stream, stream._close, stream._cancel):
            yield stream

    @asynccontextmanager
    async def _arrow(self, then, *args):
        stream = await _call(_start_arrow(self._client, *args, then))
        async with _closing(stream, stream._close, stream._cancel):
            yield stream

    async def _arrow_to(self, then, *args):
        _arrow.imports(then)
        async with self._arrow(then, *args) as s:
            while await _take(s, None):
                pass
        return await asyncio.to_thread(getattr(_arrow, then), s._kept())

    async def _insert(self, *args):
        call = _start_insert(self._client, *args)
        try:
            return await _call(call)
        except asyncio.CancelledError:
            # The data is the caller's again only once the thread let go of it.
            await _wait(call._notify)
            raise


class AsyncConnection(AsyncClient):
    """One connection with its own session, from `AsyncClient.connection`."""

    def __init__(self, connection, /):
        self._client = connection
