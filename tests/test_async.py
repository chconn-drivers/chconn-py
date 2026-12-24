import asyncio
import gc
import os
import subprocess
import sys
import threading
import time
import tracemalloc
import weakref
from contextlib import asynccontextmanager
from urllib.parse import urlsplit
from uuid import uuid4

import pytest

import chconn
from chconn import _native
from test_insert import kilobytes
from test_lifecycle import (
    assert_leaves_processes,
    fork_warning,
    running,
    wait_child,
    wait_running,
)

LONG = "SELECT number, sleepEachRow(0.05) z FROM numbers(1000)"
SMALL = {"max_block_size": 5}
ONE_SHOT = ["command", "query", "query_arrow", "query_df", "query_polars", "query_np"]


def needs(method):
    for lib in {"query_arrow": ["pyarrow"], "query_df": ["pyarrow", "pandas"], "query_polars": ["polars"],
                "query_np": ["numpy"], "query_arrow_stream": ["pyarrow"]}.get(method, []):
        pytest.importorskip(lib)


@pytest.fixture(params=["asyncio", "uvloop"])
def run(request):
    """Runs a coroutine on a new event loop."""
    return asyncio.run if request.param == "asyncio" else pytest.importorskip("uvloop").run


@pytest.fixture
def arun(run, url):
    """Runs `f(client)` with an `AsyncClient` on a new event loop."""
    def go(f, **options):
        async def main():
            async with chconn.AsyncClient(url, **options) as c:
                return await f(c)
        return run(main())
    return go


async def started(url, qid):
    await asyncio.to_thread(wait_running, url, qid)


async def left(url, qid, within=5):
    await asyncio.to_thread(assert_leaves_processes, url, qid, within)


@pytest.mark.parametrize("pinned", [False, True])
def test_every_method(arun, client, table_name, pinned):
    pa = pytest.importorskip("pyarrow")
    pd = pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    pytest.importorskip("numpy")
    client.command(f"CREATE TABLE {table_name} (a UInt8) ENGINE = MergeTree ORDER BY a")

    async def use(c):
        t = table_name
        await c.ping()
        assert await c.server_timezone() == client.server_timezone
        assert await c.insert(t, [(1,)], column_names=["a"]) == 1
        assert await c.insert_arrow(t, pa.table({"a": pa.array([2], pa.uint8())})) == 1
        assert await c.insert_df(t, pd.DataFrame({"a": [3]})) == 1
        assert await c.insert_df(t, pl.DataFrame({"a": [4]})) == 1
        sql = f"SELECT a FROM {t} WHERE a < {{m:UInt8}} ORDER BY a"
        p = {"parameters": {"m": 9}, "settings": {"max_threads": 1}, "timeout": 20}
        assert await c.command(sql, **p) == 1
        assert await c.command("SELECT 1 WHERE 0") is None
        r = await c.query(sql, query_id=(qid := str(uuid4())), **p)
        assert r.result_rows == [(1,), (2,), (3,), (4,)] and r.query_id == qid
        assert (r.column_names, r.column_types) == (("a",), ("UInt8",))
        assert (await c.query_arrow(sql, **p)).column("a").to_pylist() == [1, 2, 3, 4]
        assert (await c.query_df(sql, **p))["a"].tolist() == [1, 2, 3, 4]
        assert (await c.query_polars(sql, **p))["a"].to_list() == [1, 2, 3, 4]
        assert (await c.query_np(sql, **p))["a"].tolist() == [1, 2, 3, 4]
        async with c.query_rows_stream(sql, **p) as rows:
            assert rows.column_names == ("a",) and rows.column_types == ("UInt8",) and rows.query_id
            assert [r async for r in rows] == [(1,), (2,), (3,), (4,)]
        async with c.query_rows_stream(sql, **p) as rows:
            assert [r async for b in rows.blocks() for r in b] == [(1,), (2,), (3,), (4,)]
        async with c.query_arrow_stream(sql, **p) as s:
            assert s.schema.names == ["a"]
            assert [x async for b in s for x in b.column("a").to_pylist()] == [1, 2, 3, 4]

    async def f(c):
        if not pinned:
            return await use(c)
        async with c.connection() as conn:
            await use(conn)
            await conn.command("CREATE TEMPORARY TABLE tmp_chpy (a UInt8)")
            await conn.insert("tmp_chpy", [(1,)], column_names=["a"])
            assert await conn.command("SELECT count() FROM tmp_chpy") == 1
            with pytest.raises(chconn.UsageError, match="already a pinned"):
                async with conn.connection():
                    pass
        with pytest.raises(chconn.UsageError, match="closed"):
            await conn.ping()

    arun(f)


def test_results_match_the_sync_client(arun, client):
    pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    sql = ("SELECT number n, toString(number) s, if(number % 3 = 0, NULL, number) x, [number] a, "
           "toLowCardinality(toString(number % 7)) l FROM numbers(200000)")

    async def f(c):
        return await c.query(sql), await c.query_arrow(sql), await c.query_polars(sql)

    rows, arrow, pol = arun(f)
    assert rows.result_rows == client.query(sql).result_rows
    want = client.query_arrow(sql)
    assert arrow.schema.equals(want.schema, check_metadata=True) and arrow.to_pylist() == want.to_pylist()
    assert pol.equals(client.query_polars(sql))


def test_an_empty_result_keeps_its_schema(arun):
    pytest.importorskip("pyarrow")

    async def f(c):
        sql = "SELECT number AS n FROM numbers(0)"
        assert (await c.query_arrow(sql)).schema.names == ["n"]
        r = await c.query(sql)
        assert r.result_rows == [] and r.column_names == ("n",)

    arun(f)


def test_the_loop_runs_meanwhile(arun):
    async def f(c):
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        t = asyncio.create_task(tick())
        await c.query("SELECT sleep(1)")
        t.cancel()
        assert ticks > 40

    arun(f)


def test_errors(arun, client, table_name):
    pytest.importorskip("polars")
    client.command(f"CREATE TABLE {table_name} (a UInt8) ENGINE = Memory")

    async def f(c):
        with pytest.raises(chconn.ServerError) as e:
            await c.query("SELECT nope")
        assert e.value.code == 47
        with pytest.raises(chconn.ServerError):
            await c.command("INSERT INTO nope_chpy SELECT 1")
        with pytest.raises(chconn.ServerError):
            await c.query_arrow("SELECT throwIf(number = 100000) FROM numbers(200000)")
        with pytest.raises(chconn.ServerError):
            async with c.query_rows_stream("SELECT throwIf(number = 100000) FROM numbers(200000)") as rows:
                async for _ in rows:
                    pass
        with pytest.raises(chconn.UsageError, match="column `a`, row 1"):
            await c.insert(table_name, [(1,), (300,)], column_names=["a"])
        with pytest.raises(chconn.UsageError, match="DataFrame"):
            await c.insert_df(table_name, [1])
        with pytest.raises(chconn.UsageError, match="strings must be"):
            await c.query_arrow("SELECT 1", strings="x")
        with pytest.raises(chconn.UnsupportedError, match="Decimal256"):
            await c.query_polars("SELECT toDecimal256(1, 2) d")
        with pytest.raises(TypeError):
            await c.query("SELECT 1", parameters=1)
        assert await c.command("SELECT 1") == 1

    arun(f, pool_size=1)
    assert client.command(f"SELECT count() FROM {table_name}") == 0


def test_closed_client(run, url):
    async def main():
        c = chconn.AsyncClient(url)
        assert await c.command("SELECT 1") == 1
        await c.close()
        await c.close()
        for call in [c.command("SELECT 1"), c.insert("t", [(1,)]), c.ping(), c.query_arrow("SELECT 1")]:
            with pytest.raises(chconn.UsageError, match="closed"):
                await call

    run(main())


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("method", ONE_SHOT)
def test_cancel_in_the_middle(arun, url, method, pinned):
    needs(method)

    async def f(c):
        async with (c.connection() if pinned else unpinned(c)) as target:
            qid = f"chpy-{uuid4()}"
            t = asyncio.create_task(getattr(target, method)(LONG, query_id=qid, settings=SMALL))
            await started(url, qid)
            t.cancel()
            start = time.monotonic()
            with pytest.raises(asyncio.CancelledError):
                await t
            assert time.monotonic() - start < 3
            await left(url, qid)
            # Its one connection is free and in order.
            assert await target.command("SELECT 7", timeout=5) == 7

    arun(f, pool_size=1)


@asynccontextmanager
async def unpinned(c):
    yield c


@pytest.mark.parametrize("sql", [
    # Cancelled before the first block, and an INSERT with no result.
    "SELECT sleepEachRow(1) FROM numbers(60) SETTINGS max_block_size = 1, max_threads = 1",
    "INSERT INTO FUNCTION null('n UInt64') SELECT number + sleepEachRow(0.05) FROM numbers(1000) "
    "SETTINGS max_block_size = 5",
])
def test_cancel_a_command(arun, url, sql):
    async def f(c):
        qid = f"chpy-{uuid4()}"
        t = asyncio.create_task(c.command(sql, query_id=qid))
        await started(url, qid)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        await left(url, qid)
        assert await c.command("SELECT 7", timeout=5) == 7

    arun(f, pool_size=1)


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("method", ONE_SHOT + ["connection"])
def test_a_call_cancelled_once_its_result_is_there(arun, url, method, pinned):
    needs(method)
    if method == "connection" and pinned:
        pytest.skip("it has no connection() of its own")
    qid = f"chpy-{uuid4()}"

    async def call(target):
        if method == "connection":
            async with target.connection():
                pass
        else:
            await getattr(target, method)(LONG, query_id=qid, settings=SMALL)

    async def f(c):
        async with (c.connection() if pinned else unpinned(c)) as target:
            t = asyncio.create_task(call(target))
            await asyncio.sleep(0)
            time.sleep(0.5)    # the result comes while the loop is busy
            t.cancel()
            with pytest.raises(asyncio.CancelledError) as e:
                await t
            await left(url, qid)
            # Also while the exception, with the frames in its traceback, is kept.
            assert e.value.__traceback__
            assert await asyncio.wait_for(target.command("SELECT 7"), 5) == 7

    arun(f, pool_size=1)


@pytest.mark.parametrize("again", [False, True])
@pytest.mark.parametrize("kind", ["rows", "blocks", "arrow"])
def test_a_cancelled_read_loses_no_block(arun, kind, again):
    method = "query_arrow_stream" if kind == "arrow" else "query_rows_stream"
    needs(method)

    async def f(c):
        seen = 0
        async with getattr(c, method)("SELECT number, sleepEachRow(0.01) z FROM numbers(100)",
                                      settings=SMALL) as s:
            timeouts = 0
            it = None
            while True:
                # The same iterator goes on; a new one of blocks does too.
                if it is None or (again and kind != "rows"):
                    it = aiter(s.blocks() if kind == "blocks" else s)
                try:
                    # Shorter than a block takes.
                    b = await asyncio.wait_for(anext(it), 0.02)
                except TimeoutError:
                    timeouts += 1
                    continue
                except StopAsyncIteration:
                    break
                got = {"rows": lambda: [b[0]], "blocks": lambda: [r[0] for r in b],
                       "arrow": lambda: b.column(0).to_pylist()}[kind]()
                assert got == list(range(seen, seen + len(got)))
                seen += len(got)
            with pytest.raises(StopAsyncIteration):
                await anext(it)
        assert seen == 100 and timeouts > 5

    arun(f)


@pytest.mark.parametrize("kind", ["rows", "blocks", "arrow"])
def test_an_ended_iterator_stays_so(arun, kind):
    method = "query_arrow_stream" if kind == "arrow" else "query_rows_stream"
    needs(method)

    async def f(c):
        async with getattr(c, method)("SELECT number FROM numbers(3)") as s:
            it = aiter(s.blocks() if kind == "blocks" else s)
            assert [x async for x in it]
            with pytest.raises(StopAsyncIteration):
                await anext(it)
            await s.close()
            with pytest.raises(StopAsyncIteration):
                await anext(it)
        sql = "SELECT number, throwIf(number = 50, 'mine') FROM numbers(100)"
        async with getattr(c, method)(sql, settings=SMALL) as s:
            it = aiter(s.blocks() if kind == "blocks" else s)
            for _ in range(2):
                with pytest.raises(chconn.ServerError, match="mine"):
                    async for _ in it:
                        pass

    arun(f)


def test_the_rows_of_one_iterator_are_read_by_one_task(arun):
    async def f(c):
        async with c.query_rows_stream(LONG, settings=SMALL) as s:
            it = aiter(s)
            t = asyncio.create_task(anext(it))
            await asyncio.sleep(0)
            with pytest.raises(RuntimeError, match="already"):
                await anext(it)
            assert (await t)[0] == 0
            assert [(await anext(it))[0] for _ in range(9)] == list(range(1, 10))

    arun(f)


def test_a_block_that_cannot_be_converted_ends_its_arrow_stream(arun):
    pytest.importorskip("pyarrow")

    async def f(c):
        async with c.connection() as conn:
            async with conn.query_arrow_stream("SELECT unhex('ff') FROM numbers(100000000)") as s:
                for _ in range(2):
                    with pytest.raises(chconn.Error, match="(?i)utf-?8"):
                        async for _ in s:
                            pass
                assert await conn.command("SELECT 7") == 7

    arun(f)


@pytest.mark.parametrize("method", ["query_rows_stream", "query_arrow_stream"])
def test_leaving_a_stream_cancels_its_query(arun, url, method):
    needs(method)

    async def f(c):
        for how in "break", "raise", "cancel", "close":
            qid = f"chpy-{uuid4()}"

            async def read():
                async with getattr(c, method)(LONG, query_id=qid, settings=SMALL) as s:
                    async for _ in s:
                        if how == "raise":
                            raise KeyError
                        if how == "cancel":
                            asyncio.current_task().cancel()
                            await asyncio.sleep(1)
                        if how == "close":
                            await s.close()
                            with pytest.raises(chconn.UsageError, match="closed"):
                                async for _ in s:
                                    pass
                        break

            want = {"raise": KeyError, "cancel": asyncio.CancelledError}.get(how)
            if want:
                with pytest.raises(want):
                    await asyncio.create_task(read())
            else:
                await read()
            await left(url, qid)
            assert await c.command("SELECT 7", timeout=5) == 7

    arun(f, pool_size=1)


def test_a_pinned_connection_refuses_a_second_stream(arun):
    async def f(c):
        async with c.connection() as conn:
            async with conn.query_rows_stream(LONG, settings=SMALL):
                with pytest.raises(chconn.UsageError, match="still open"):
                    await conn.command("SELECT 1")
            assert await conn.command("SELECT 1") == 1

    arun(f)


def test_timeouts(arun, url):
    async def f(c):
        with pytest.raises(chconn.TimeoutError):
            await c.query(LONG, settings=SMALL, timeout=0.3)
        qid = f"chpy-{uuid4()}"
        with pytest.raises(TimeoutError) as e:
            async with asyncio.timeout(0.5):
                await c.query(LONG, settings=SMALL, query_id=qid)
        assert not isinstance(e.value, chconn.Error)
        await left(url, qid)
        assert await c.command("SELECT 7", timeout=5) == 7

    arun(f, pool_size=1)


def test_many_at_once(arun):
    async def f(c):
        async def one(i):
            if i % 3 == 0:
                r = await c.query("SELECT number + {i:UInt32} FROM numbers(1000)", parameters={"i": i})
                return sum(x for x, in r.result_rows) - 499500
            if i % 3 == 1:
                async with c.query_rows_stream("SELECT {i:UInt32} FROM numbers(1000)",
                                               parameters={"i": i}) as rows:
                    return sum([x async for x, in rows])
            return 1000 * await c.command("SELECT {i:UInt32}", parameters={"i": i})

        assert await asyncio.gather(*map(one, range(200))) == [1000 * i for i in range(200)]
        start = time.monotonic()
        await asyncio.gather(*(c.command("SELECT sleep(1)") for _ in range(8)))
        assert time.monotonic() - start < 4

    arun(f, pool_size=8)


def test_waiting_for_a_connection_can_be_cancelled(arun):
    async def f(c):
        async with c.connection():
            for call in c.command("SELECT 1"), c.insert("t", [(1,)], column_names=["a"]):
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(call, 0.2)
        assert await c.command("SELECT 7", timeout=5) == 7

    arun(f, pool_size=1)


def test_cancel_an_insert(arun, client, url, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt64) ENGINE = Memory")
    threads, at = set(), []

    def data():
        for i in range(300_000):
            if i % 1000 == 0:
                time.sleep(0.01)
            threads.add(threading.get_ident())
            at.append(i)
            yield (i,)

    async def f(c):
        qid = f"chpy-{uuid4()}"
        t = asyncio.create_task(c.insert(table_name, data(), column_names=["a"], query_id=qid))
        await started(url, qid)
        while len(at) < 100_000:
            await asyncio.sleep(0.01)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        # Nothing reads the data any more.
        n = len(at)
        await asyncio.sleep(0.3)
        assert len(at) == n
        await left(url, qid)
        assert await c.command("SELECT 7", timeout=5) == 7

    arun(f, pool_size=1)
    assert threading.get_ident() not in threads


@pytest.mark.parametrize("kind", ["column", "row", "array", "tuple", "batches"])
def test_cancel_an_insert_that_reads_an_iterator(arun, client, table_name, kind):
    """One that gives a column, a row, a value or Arrow batches, and does not end soon."""
    ty = "Tuple(UInt64, UInt64)" if kind == "tuple" else "Array(UInt64)" if kind == "array" else "UInt64"
    client.command(f"CREATE TABLE {table_name} (a {ty}) ENGINE = Memory")
    at = []

    def data(item=None):
        for i in range(1500):    # for 3 s at least
            time.sleep(0.002)
            at.append(i)
            yield i if item is None else item

    async def f(c):
        if kind == "batches":
            pa = pytest.importorskip("pyarrow")
            empty = pa.record_batch({"a": pa.array([], pa.uint64())})
            insert = c.insert_arrow(table_name, pa.RecordBatchReader.from_batches(empty.schema, data(empty)))
        elif kind == "column":
            insert = c.insert(table_name, {"a": data()})
        else:
            insert = c.insert(table_name, [data() if kind == "row" else (data(),)], column_names=["a"])
        t = asyncio.create_task(insert)
        while len(at) < 10:
            await asyncio.sleep(0.01)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        await asyncio.sleep(0.1)
        n = len(at)
        await asyncio.sleep(0.2)
        assert len(at) == n < 1000
        assert await c.command("SELECT 7", timeout=5) == 7

    arun(f, pool_size=1)


def test_a_loop_closed_early(url):
    # The loop stops with a query, a stream and an insert under way, and its
    # tasks are never finished.
    c = chconn.AsyncClient(url)
    ids = [f"chpy-{uuid4()}" for _ in range(2)]

    async def stream():
        async with c.query_rows_stream(LONG, query_id=ids[1], settings=SMALL) as rows:
            async for _ in rows:
                pass

    loop = asyncio.new_event_loop()
    tasks = [loop.create_task(c.query(LONG, query_id=ids[0], settings=SMALL)), loop.create_task(stream())]
    loop.run_until_complete(asyncio.sleep(0.5))
    for qid in ids:
        wait_running(url, qid)
    loop.set_exception_handler(lambda *_: None)  # "Task was destroyed but it is pending"
    loop.close()
    del tasks
    # A coroutine and what it waits for are a cycle. The runtime lets go of it
    # with the block it waits for.
    deadline = time.monotonic() + 5
    while any(running(url, qid) for qid in ids):
        assert time.monotonic() < deadline
        gc.collect()
        time.sleep(0.1)

    # Another loop goes on with the client.
    async def after():
        assert await c.command("SELECT 7", timeout=5) == 7
        await c.close()

    asyncio.run(after())


def test_a_client_used_from_two_loops_at_once(url):
    c = chconn.AsyncClient(url, pool_size=4)
    got = []

    async def main():
        got.extend(await asyncio.gather(*(c.command("SELECT 7") for _ in range(20))))

    threads = [threading.Thread(target=lambda: asyncio.run(main())) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert got == [7] * 40
    asyncio.run(c.close())


def test_progress(arun):
    pytest.importorskip("pyarrow")

    async def f(c):
        sql, loop_thread = "SELECT number, sleepEachRow(0.02) z FROM numbers(60)", threading.get_ident()
        for method in "command", "query", "query_arrow":
            got = []
            await getattr(c, method)(sql, settings=SMALL,
                                     on_progress=lambda p: got.append((p.rows, threading.get_ident())))
            assert sum(n for n, _ in got) == 60 and {t for _, t in got} == {loop_thread} and len(got) > 3
        got = []
        async with c.query_rows_stream(sql, settings=SMALL, on_progress=got.append) as rows:
            assert len([r async for r in rows]) == 60
        assert sum(p.rows for p in got) == 60
        got = []
        await c.command("INSERT INTO FUNCTION null('n UInt64') SELECT number FROM numbers(1000)",
                        on_progress=got.append)
        assert sum(p.written_rows for p in got) == 1000

    arun(f)


@pytest.mark.parametrize("method", ["command", "query", "query_arrow", "query_rows_stream", "insert"])
def test_an_exception_from_on_progress_cancels(arun, url, method):
    needs(method)

    class Stop(Exception):
        pass

    def stop(p):
        raise Stop

    async def f(c):
        qid = f"chpy-{uuid4()}"
        a = {"query_id": qid, "settings": SMALL, "on_progress": stop}
        with pytest.raises(Stop):
            if method == "query_rows_stream":
                async with c.query_rows_stream(LONG, **a) as rows:
                    async for _ in rows:
                        pass
            elif method == "insert":
                await c.command("INSERT INTO FUNCTION null('n UInt64') "
                                "SELECT number + sleepEachRow(0.05) FROM numbers(1000)", **a)
            else:
                await getattr(c, method)(LONG, **a)
        await left(url, qid)
        assert await c.command("SELECT 7", timeout=5) == 7

    arun(f, pool_size=1)


@fork_warning
def test_fork(run, url):
    c = chconn.AsyncClient(url)

    async def alone():
        assert await c.command("SELECT 7", timeout=10) == 7

    run(alone())
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            run(alone())
            code = 0
        finally:
            os._exit(code)
    assert wait_child(pid) == 0
    run(alone())
    run(c.close())


EXIT = """
import asyncio, sys, threading, time
import chconn
from chconn import _native

class Late:
    # Holds the exit up once Python is finalizing.
    def __init__(self):
        self.sleep = time.sleep

    def __del__(self):
        self.sleep(0.3)

def rows():
    for i in range(200_000):
        if i % 1000 == 0:
            time.sleep(0.02)
        yield (i,)

async def stream():
    async with c.query_rows_stream("SELECT number, sleepEachRow(0.01) FROM numbers(3000)",
                                   settings={"max_block_size": 1}, on_progress=lambda p: None) as s:
        async for _ in s:
            pass

sys.late = Late()
url, table, daemon = sys.argv[1:]
c = chconn.AsyncClient(url)
loop = asyncio.new_event_loop()
tasks = [loop.create_task(x) for x in (stream(), stream(), c.insert(table, rows(), column_names=["a"]))]
if daemon == "daemon":
    threading.Thread(target=loop.run_forever, daemon=True).start()
    time.sleep(0.6)
else:
    loop.run_until_complete(asyncio.sleep(0.6))
print("ok")
"""


def test_an_insert_reads_a_generator_in_parts(arun, client, table_name):
    client.command(f"CREATE TABLE {table_name} (k UInt32, s String) ENGINE = Null")
    peak = arun(lambda c: peak_of(c.insert(table_name, kilobytes(300_000), column_names=["k", "s"])))
    assert peak < 50 << 20


def test_a_generator_that_uses_the_only_connection(arun, client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt32) ENGINE = Memory")

    async def f(c):
        loop = asyncio.get_running_loop()

        def rows():
            for i in range(100):
                sql = c.command("SELECT {i:UInt32}", parameters={"i": i})
                yield (asyncio.run_coroutine_threadsafe(sql, loop).result(10),)

        assert await c.insert(table_name, rows(), column_names=["a"]) == 100
        async with c.connection() as c:
            assert await c.insert(table_name, rows(), column_names=["a"]) == 100

    arun(f, pool_size=1)
    assert client.command(f"SELECT sum(a) FROM {table_name}") == 2 * sum(range(100))


@pytest.mark.parametrize("kind", ["rows", "iterator", "columns", "arrow", "df"])
def test_an_insert_looks_at_its_data_before_it_takes_a_connection(run, kind):
    """As the sync one does: here no server listens."""
    pa = pytest.importorskip("pyarrow")
    pd = pytest.importorskip("pandas")

    async def main():
        async with chconn.AsyncClient(host="127.0.0.1", port=1, connect_timeout=1) as c:
            def insert(data, **k):
                method = {"arrow": c.insert_arrow, "df": c.insert_df}.get(kind, c.insert)
                return method("t", data, **k)
            names = {"column_names": ["a"]}
            empty, bad, good = {
                "rows": (([], names), ([(1,)], {}), ([(1,)], names)),
                "iterator": ((iter(()), names), (iter([(1,)]), {}), (iter([(1,)]), names)),
                "columns": (({"a": []}, {}), ({"a": [1], "b": []}, {}), ({"a": [1]}, {})),
                "arrow": ((pa.table({"a": pa.array([], pa.int8())}), {}), (5, {}), (pa.table({"a": [1]}), {})),
                "df": ((pd.DataFrame({"a": []}), {}), (5, {}), (pd.DataFrame({"a": [1]}), {})),
            }[kind]
            assert await insert(empty[0], **empty[1]) == 0
            with pytest.raises(chconn.UsageError):
                await insert(bad[0], **bad[1])
            with pytest.raises(chconn.NetworkError):
                await insert(good[0], **good[1])

    run(main())


def test_an_insert_reads_the_iterators_of_its_columns_once(arun, client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8, b UInt8) ENGINE = Memory")

    async def f(c):
        assert await c.insert(table_name, {"a": iter([1, 2]), "b": (3, 4)}) == 2

    arun(f)
    assert client.query(f"SELECT * FROM {table_name}").result_rows == [(1, 3), (2, 4)]


@pytest.mark.parametrize("kind", ["rows", "arrow"])
def test_cancelled_reads_leave_no_waiter(arun, kind):
    method = "query_arrow_stream" if kind == "arrow" else "query_rows_stream"
    needs(method)

    def waiting():
        gc.collect()
        return sum(isinstance(o, asyncio.Future) for o in gc.get_objects())

    async def f(c):
        sql = "SELECT number + sleepEachRow(2) n FROM numbers(3)"
        async with getattr(c, method)(sql, settings={"max_block_size": 1}) as s:
            it = aiter(s)
            before = waiting()
            for _ in range(200):
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(anext(it), 0.002)
            assert waiting() <= before + 3
            got = [x async for x in it]
            assert [r[0] if kind == "rows" else r.column(0)[0].as_py() for r in got] == [0, 1, 2]

    arun(f)


@pytest.mark.parametrize("how", ["read", "closed", "left"])
@pytest.mark.parametrize("method", ["query_rows_stream", "query_arrow_stream"])
def test_a_callback_that_holds_its_stream_does_not_keep_it(arun, method, how):
    needs(method)

    class Callback:
        def __call__(self, p):
            self.rows = getattr(self, "rows", 0) + p.rows

    async def f(c):
        async def use():
            call = Callback()
            async with getattr(c, method)("SELECT number FROM numbers(100000)", on_progress=call) as s:
                call.stream = s
                if how == "read":
                    async for _ in s:
                        pass
                    assert call.rows == 100_000
                elif how == "closed":
                    await s.close()
            return weakref.ref(call)

        ref = await use()
        gc.collect()
        assert ref() is None

    arun(f)


def test_a_row_that_cannot_be_read_ends_the_stream(arun, url):
    async def f(c):
        qid = f"chpy-{uuid4()}"
        sql = "SELECT if(number = 20, unhex('ff'), 'a') || toString(sleepEachRow(0.02)) FROM numbers(1000)"
        async with c.query_rows_stream(sql, settings=SMALL, query_id=qid) as s:
            errors = []
            for _ in range(3):
                with pytest.raises(chconn.Error, match="(?i)utf-?8") as e:
                    async for _ in s:
                        pass
                errors.append(e.value)
            assert errors[0] is errors[1] is errors[2]
            await left(url, qid)

    arun(f)


def test_cancel_an_insert_before_it_has_a_connection(arun):
    at = []

    def rows():
        for i in range(2000):
            time.sleep(0.005)
            at.append(i)
            yield (i,)

    async def f(c):
        t = asyncio.create_task(c.insert("no_such_table", rows(), column_names=["a"]))
        while len(at) < 10:
            await asyncio.sleep(0.01)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        # Nothing reads the data any more.
        n = len(at)
        await asyncio.sleep(0.1)
        assert len(at) == n < 1000
        with pytest.raises(KeyError, match="mine"):
            await c.insert("no_such_table", (1 // 0 if i else {}["mine"] for i in range(5)), column_names=["a"])
        assert await c.command("SELECT 7", timeout=5) == 7

    arun(f, pool_size=1)


async def peak_of(insert):
    tracemalloc.start()
    try:
        assert await insert == 300_000
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("where", ["main", "daemon"])
def test_python_exits_with_calls_open(client, url, table_name, where):
    client.command(f"CREATE TABLE {table_name} (a UInt64) ENGINE = Null")
    start = time.monotonic()
    r = subprocess.run([sys.executable, "-c", EXIT, url, table_name, where],
                       capture_output=True, text=True, timeout=60, check=False)
    # The insert, whose data lasts 4 s, is stopped.
    assert time.monotonic() - start < 3
    assert r.returncode == 0 and r.stdout == "ok\n" and r.stderr == "", r.stderr


class Stalled:
    """A proxy to the server that stops passing on what it sends."""

    def __init__(self, host, port):
        self.server, self.stalled, self.writers = (host, port), False, []

    async def __aenter__(self):
        self.listener = await asyncio.start_server(self.accept, "127.0.0.1", 0)
        self.port = self.listener.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_):
        self.listener.close()
        for w in self.writers:
            w.close()

    async def accept(self, reader, writer):
        up_reader, up_writer = await asyncio.open_connection(*self.server)
        self.writers += writer, up_writer

        async def copy(src, dst, back):
            while data := await src.read(65536):
                if not (back and self.stalled):
                    dst.write(data)
        await asyncio.gather(copy(reader, up_writer, False), copy(up_reader, writer, True))


@pytest.mark.parametrize("method", ONE_SHOT)
def test_a_cancelled_call_does_not_wait_for_a_silent_server(run, url, method):
    needs(method)
    u = urlsplit(url)

    async def main():
        async with Stalled(u.hostname, u.port) as proxy:
            there = u._replace(netloc=u.netloc.replace(f":{u.port}", f":{proxy.port}")
                               .replace(u.hostname, "127.0.0.1")).geturl()
            c = chconn.AsyncClient(there)
            t = asyncio.create_task(getattr(c, method)(LONG, settings=SMALL))
            await asyncio.sleep(0.6)
            proxy.stalled = True
            await asyncio.sleep(0.1)
            start = time.monotonic()
            t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t
            assert time.monotonic() - start < 1

    run(main())


def test_calls_at_once_on_a_pinned_connection_take_turns(arun):
    async def f(c):
        async with c.connection() as conn:
            for _ in range(20):
                assert await asyncio.gather(*(conn.command(f"SELECT {i}") for i in range(10))) == [*range(10)]

    arun(f)


def test_a_generator_may_change_a_value_it_gave(arun, client, table_name):
    client.command(f"CREATE TABLE {table_name} (i UInt32, a Array(UInt32)) ENGINE = Memory")

    def rows():
        a = [0]
        for i in range(70_000):
            a[0] = i
            yield (i, a)

    async def main(c):
        return await c.insert(table_name, rows(), column_names=["i", "a"])

    assert arun(main) == 70_000
    assert client.query(f"SELECT countIf(a[1] = i) FROM {table_name}").first_row == (70_000,)


@pytest.mark.parametrize("start", ["_start_rows", "_start_arrow"])
def test_a_callback_that_holds_its_call_does_not_keep_it(client, url, start):
    class Callback:
        def __call__(self, p):
            pass

    def use():
        cb = Callback()
        more = (False, False) if start == "_start_rows" else ("utf8", "dictionary", None)
        cb.call = getattr(_native, start)(client, LONG, None, SMALL, None, qid, cb, *more)
        wait_running(url, qid)
        return weakref.ref(cb)

    qid = f"chpy-{uuid4()}"
    ref = use()
    gc.collect()
    assert ref() is None
    assert_leaves_processes(url, qid, within=5)


def test_the_collector_counts_a_callback_once(arun):
    """The call and the stream it gave share the callback."""
    class Callback:
        def __call__(self, p):
            self.n = getattr(self, "n", 0) + p.rows

    async def main(c):
        cb = Callback()
        call = _native._start_rows(c._client, "SELECT number FROM numbers(100)", None, None, None, None, cb,
                                   False, True)
        while not call.done():
            await asyncio.sleep(0.01)
        stream = call.result()
        assert [o for o in gc.get_referents(call, stream) if o is cb] == [cb]
        stream.close()

    arun(main)
