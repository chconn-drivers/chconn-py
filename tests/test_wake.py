"""How the runtime wakes an event loop: `chconn._async._Waker`."""

import asyncio
import contextvars
import gc
import os
import subprocess
import sys
import threading
import time
import weakref

import pytest

import chconn
from chconn import _async, _native
from test_lifecycle import fork_warning, wait_child

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="its loops are woken by call_soon_threadsafe")


@pytest.fixture(params=["asyncio", "uvloop"])
def new_loop(request):
    if request.param == "uvloop":
        return pytest.importorskip("uvloop").new_event_loop
    return asyncio.new_event_loop


@pytest.fixture
def run(new_loop):
    def go(coro):
        with asyncio.Runner(loop_factory=new_loop) as r:
            return r.run(coro)
    return go


@pytest.fixture
def closed(url):
    """A closed client: closing it again is a wait that is done at once."""
    c = chconn.Client(url)
    c.close()
    return c


def soon(client):
    return _async._wait(lambda done: _native._close(client, done))


def fds():
    return len(os.listdir("/dev/fd"))


def test_a_loop_that_is_never_idle(run, url):
    async def main():
        stop = False

        async def busy():
            while not stop:
                end = time.perf_counter() + 0.0003
                while time.perf_counter() < end:
                    pass
                await asyncio.sleep(0)

        async with chconn.AsyncClient(url) as c:
            await c.ping()
            t = asyncio.create_task(busy())
            try:
                for _ in range(200):
                    assert await asyncio.wait_for(c.command("SELECT 7"), 2) == 7
            finally:
                stop = True
                await t

    run(main())


def test_no_wake_is_lost(run, closed):
    async def main():
        async def many():
            for _ in range(2000):
                await soon(closed)
        await asyncio.wait_for(asyncio.gather(*(many() for _ in range(10))), 60)
        waker = _async._waker(asyncio.get_running_loop())
        assert waker.waits == {}

    run(main())


def test_more_wakes_than_the_socket_holds(run, closed):
    async def main():
        waits = [asyncio.create_task(soon(closed)) for _ in range(5000)]
        await asyncio.sleep(0)
        time.sleep(0.5)    # all are done while the loop reads nothing
        await asyncio.wait_for(asyncio.gather(*waits), 10)
        await asyncio.wait_for(soon(closed), 10)

    run(main())


def test_a_cancelled_wait_leaves_nothing(run, url):
    async def main():
        async with chconn.AsyncClient(url) as c:
            for _ in range(20):
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(c.command("SELECT sleep(0.1)"), 0.01)
            assert _async._waker(asyncio.get_running_loop()).waits == {}
            assert await c.command("SELECT 7") == 7

    run(main())


def test_cancelled_reads_are_not_told(run, url):
    """The runtime keeps the numbers of the waits, which no collector sees."""
    async def main():
        sql = "SELECT number + sleepEachRow(1) n FROM numbers(2)"
        async with chconn.AsyncClient(url) as c, c.query_rows_stream(sql, settings={"max_block_size": 1}) as s:
            it = aiter(s)
            for _ in range(100):
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(anext(it), 0.002)
            read = asyncio.create_task(anext(it))
            await asyncio.sleep(0)
            waker = _async._waker(asyncio.get_running_loop())
            n, = waker.waits
            time.sleep(1.5)    # the block comes while the loop reads nothing
            assert waker.native.take() == [n]
            waker.waits.pop(n).set_result(None)    # as `wake` does
            assert await read == (0,)
            assert [r async for r in it] == [(1,)]
            assert waker.waits == {} and waker.native.take() == []

    run(main())


def test_short_loops_leave_no_file_open(run, closed):
    run(soon(closed))
    before = fds()
    gc.disable()    # it is not the collector that closes them
    try:
        for _ in range(2000):
            run(soon(closed))
        assert fds() <= before + 2
    finally:
        gc.enable()
    gc.collect()
    assert len(_async._wakers) <= 1


def test_loops_closed_with_waits_open(run, new_loop, url):
    """Their waits end while other loops run, which may have the same id() or
    the same file number."""
    async def seven(c):
        assert await asyncio.wait_for(c.command("SELECT 7"), 10) == 7

    c = chconn.AsyncClient(url, pool_size=30)
    run(seven(c))
    before = fds()
    for _ in range(20):
        loop = new_loop()
        loop.set_exception_handler(lambda *_: None)    # "Task was destroyed but it is pending"
        t = loop.create_task(c.command("SELECT sleep(0.3)"))
        loop.run_until_complete(asyncio.sleep(0.02))
        loop.close()
        del loop, t
        run(seven(c))
    end = time.monotonic() + 1
    while time.monotonic() < end:
        run(seven(c))
    gc.collect()
    run(seven(c))
    run(c.close())
    # The connections of the queries left behind are closed on their own.
    end = time.monotonic() + 5
    while fds() > before - 1 and time.monotonic() < end:    # the first one's is closed too
        time.sleep(0.05)
    assert fds() < before


def test_a_loop_in_each_of_many_threads(run, url):
    c = chconn.AsyncClient(url, pool_size=8)
    got = []

    async def main():
        for _ in range(20):
            got.extend(await asyncio.wait_for(asyncio.gather(*(c.command("SELECT 7") for _ in range(5))), 30))

    threads = [threading.Thread(target=lambda: run(main())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert got == [7] * 800
    run(c.close())


@fork_warning
def test_a_forked_child_leaves_the_wakes_to_its_parent(run, url, closed):
    async def main():
        async with chconn.AsyncClient(url) as c:
            waker = _async._waker(asyncio.get_running_loop())
            waits = [asyncio.create_task(soon(closed)) for _ in range(10)]
            await asyncio.sleep(0)
            time.sleep(0.1)    # their bytes are in the socket
            pid = os.fork()
            if pid == 0:
                ok = False
                try:
                    ok = waker.native.take() == [] and not list(_async._wakers)
                finally:
                    os._exit(0 if ok else 1)
            assert wait_child(pid) == 0
            await asyncio.wait_for(asyncio.gather(*waits), 5)
            assert await c.command("SELECT 7") == 7

    run(main())


@pytest.mark.parametrize("error", [NotImplementedError, RuntimeError])
def test_a_loop_without_add_reader(url, error):
    asked = []

    class Loop(asyncio.SelectorEventLoop):
        def add_reader(self, *args):
            asked.append(1)
            raise error

    async def main():
        async with chconn.AsyncClient(url) as c:
            assert await asyncio.gather(*(c.command("SELECT 7") for _ in range(20))) == [7] * 20

    before = fds()
    with asyncio.Runner(loop_factory=Loop) as r:
        r.run(main())
    assert asked == [1] and fds() <= before


def test_the_context_of_the_first_call_is_not_kept(run, closed):
    var = contextvars.ContextVar("var")

    class Big:
        pass

    async def call():
        var.set(big := Big())
        await soon(closed)
        return weakref.ref(big)

    async def main():
        ref = await asyncio.create_task(call())
        await asyncio.sleep(0)
        gc.collect()
        assert ref() is None

    run(main())


EXIT = """
import asyncio, sys, threading, time
import chconn

async def main():
    c = chconn.AsyncClient(sys.argv[1])
    waits = [asyncio.ensure_future(c.command("SELECT sleep(0.2)")) for _ in range(5)]
    await asyncio.sleep(0.1)
    print("ok", flush=True)
    await asyncio.gather(*waits)

threading.Thread(target=lambda: asyncio.run(main()), daemon=True).start()
time.sleep(float(sys.argv[2]))
"""


@pytest.mark.parametrize("after", ["0.25", "0.3", "0.35", "0.4"])
def test_python_exits_while_waits_end(url, after):
    r = subprocess.run([sys.executable, "-c", EXIT, url, after], capture_output=True, text=True, timeout=30)
    assert (r.returncode, r.stdout, r.stderr) == (0, "ok\n", "")
