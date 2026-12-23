import gc
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from uuid import uuid4

import pytest

import chconn

fork_warning = pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)


def running(url, qid):
    """Whether `qid` is in system.processes, asked on a client of its own: the
    one under test may have no free connection."""
    with chconn.Client(url) as c:
        sql = "SELECT count() FROM system.processes WHERE query_id = {q:String}"
        return c.command(sql, parameters={"q": qid}) > 0


def assert_leaves_processes(url, qid, within):
    deadline = time.monotonic() + within
    while running(url, qid):
        assert time.monotonic() < deadline, f"query {qid} still running after {within} s"
        time.sleep(0.1)


def wait_child(pid, within=30):
    """The child's exit code; it is killed if it has not exited `within`."""
    deadline = time.monotonic() + within
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status)
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail(f"child {pid} still running after {within} s")
        time.sleep(0.05)


def wait_running(url, qid, within=5):
    deadline = time.monotonic() + within
    while not running(url, qid):
        assert time.monotonic() < deadline, f"query {qid} never started"
        time.sleep(0.05)


def test_session_temp_table(client):
    with client.connection() as conn:
        conn.command("CREATE TEMPORARY TABLE tmp_chpy (a UInt8)")
        conn.insert("tmp_chpy", [(1,), (2,)], column_names=["a"])
        assert conn.command("SELECT count() FROM tmp_chpy") == 2


def test_connection_has_every_method(client):
    pa = pytest.importorskip("pyarrow")
    pd = pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    with client.connection() as conn:
        conn.command("SET max_threads = 3")
        assert conn.command("SELECT getSetting('max_threads')") == 3
        conn.command("CREATE TEMPORARY TABLE tmp_chpy (a UInt8)")
        assert conn.insert("tmp_chpy", {"a": [1]}) == 1
        assert conn.insert_arrow("tmp_chpy", pa.table({"a": pa.array([2], pa.uint8())})) == 1
        assert conn.insert_df("tmp_chpy", pd.DataFrame({"a": [3]})) == 1
        assert conn.insert_df("tmp_chpy", pl.DataFrame({"a": [4]})) == 1
        sql = "SELECT a FROM tmp_chpy ORDER BY a"
        assert conn.query(sql).result_rows == [(1,), (2,), (3,), (4,)]
        with conn.query_rows_stream(sql) as rows:
            assert list(rows) == [(1,), (2,), (3,), (4,)]
        assert conn.query_arrow(sql).column("a").to_pylist() == [1, 2, 3, 4]
        with conn.query_arrow_stream(sql) as s:
            assert sum(b.num_rows for b in s) == 4
        assert conn.query_df(sql)["a"].tolist() == [1, 2, 3, 4]
        assert conn.query_polars(sql)["a"].to_list() == [1, 2, 3, 4]
        conn.ping()
        assert conn.server_timezone == client.server_timezone


def test_connection_takes_a_pool_slot(url):
    # The connection comes from the pool: with one slot, another call waits
    # until the connection is closed, then gets a slot of its own.
    with chconn.Client(url, pool_size=1) as c:
        got = []
        with c.connection() as conn:
            conn.command("CREATE TEMPORARY TABLE tmp_chpy (a UInt8)")
            t = threading.Thread(target=lambda: got.append(c.command("SELECT 1", timeout=5)))
            t.start()
            t.join(0.5)
            assert t.is_alive() and got == []
        t.join(5)
        assert got == [1]
        assert c.command("EXISTS TEMPORARY TABLE tmp_chpy") == 0


def test_connection_session_state_does_not_leak(url):
    # The connection is closed on exit, never pooled: its SET and temporary
    # tables cannot reach a later call. With one pooled connection, a reuse
    # would be certain.
    with chconn.Client(url, pool_size=1) as c:
        c.command("SELECT 1")
        with c.connection() as conn:
            conn.command("SET max_threads = 1")
            conn.command("CREATE TEMPORARY TABLE tmp_chpy (a UInt8)")
        for _ in range(3):
            assert c.command("SELECT getSetting('max_threads')") != 1
            assert c.command("EXISTS TEMPORARY TABLE tmp_chpy") == 0


def test_connection_exit_settles_an_open_stream(url):
    qid = f"chpy-{uuid4()}"
    with chconn.Client(url, pool_size=1) as c:
        with c.connection() as conn:
            s = conn.query_arrow_stream("SELECT number FROM system.numbers", query_id=qid)
            batches = iter(s)
            next(batches)
        assert_leaves_processes(url, qid, within=5)
        assert c.command("SELECT 1", timeout=5) == 1
        with pytest.raises(chconn.Error, match="closed"):
            list(batches)


def test_connection_after_exit_is_usage_error(client):
    with client.connection() as conn:
        conn.command("SELECT 1")
    with pytest.raises(chconn.UsageError):
        conn.command("SELECT 1")
    with pytest.raises(chconn.UsageError):
        conn.query_arrow("SELECT 1")
    with pytest.raises(chconn.UsageError):
        conn.insert("t", [(1,)], column_names=["a"])
    assert client.command("SELECT 1") == 1  # the client is not closed


def test_connection_busy_with_an_open_stream(client):
    with client.connection() as conn:
        s = conn.query_rows_stream("SELECT number FROM system.numbers")
        next(iter(s))
        with pytest.raises(chconn.UsageError, match="open"):
            conn.command("SELECT 1")
        s.close()
        assert conn.command("SELECT 2") == 2  # free again once closed


def test_connection_after_a_finished_stream(client):
    with client.connection() as conn:
        for _ in range(20):
            s = conn.query_rows_stream("SELECT 1")
            assert list(s) == [(1,)]
            assert conn.command("SELECT 2") == 2


def test_ctrl_c_cancels_server_query(client, url):
    qid = f"chpy-{uuid4()}"
    timer = threading.Timer(0.5, lambda: signal.raise_signal(signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            client.query_arrow(
                "SELECT sleepEachRow(0.01) FROM numbers(100000)",
                query_id=qid,
                settings={"max_block_size": 1},
            )
    finally:
        timer.cancel()
    assert_leaves_processes(url, qid, within=5)
    assert client.command("SELECT 1") == 1


def test_dropped_stream_cancels(client, url):
    qid = f"chpy-{uuid4()}"
    s = client.query_arrow_stream("SELECT number FROM system.numbers", query_id=qid)
    next(iter(s))
    del s
    gc.collect()
    assert_leaves_processes(url, qid, within=5)


def test_close_cancels_while_another_thread_waits(client, url):
    # The reader waits on a query that sends no block for a long time; a
    # close from another thread must cancel it at once, not wait for it.
    qid = f"chpy-{uuid4()}"
    s = client.query_rows_stream(
        "SELECT count() FROM system.numbers",
        query_id=qid,
        settings={"max_execution_time": 30},
    )
    got = []

    def read():
        try:
            got.append(list(s))
        except BaseException as e:  # noqa: BLE001
            got.append(e)

    t = threading.Thread(target=read)
    t.start()
    wait_running(url, qid)
    time.sleep(0.3)  # the reader is now waiting on the channel
    start = time.monotonic()
    s.close()
    assert time.monotonic() - start < 5
    t.join(5)
    assert not t.is_alive()
    assert isinstance(got[0], chconn.UsageError), got
    assert_leaves_processes(url, qid, within=5)
    assert client.command("SELECT 1") == 1


@fork_warning
def test_fork_child_and_parent_work(client):
    client.command("SELECT 1")  # parent has live connections
    pid = os.fork()
    if pid == 0:
        os._exit(0 if client.command("SELECT 2") == 2 else 1)
    assert wait_child(pid) == 0
    assert client.command("SELECT 3") == 3


def test_fork_child_exits_normally_without_using_client(url):
    # Normal interpreter shutdown in the child (not os._exit) must not touch
    # the parent's connections either.
    script = textwrap.dedent(
        """
        import gc, os, sys, time, warnings
        import chconn
        warnings.simplefilter("ignore", DeprecationWarning)
        client = chconn.Client(sys.argv[1])
        assert client.command("SELECT 1") == 1
        pid = os.fork()
        if pid == 0:
            del client
            gc.collect()
            sys.exit(0)
        deadline = time.monotonic() + 30
        while not (r := os.waitpid(pid, os.WNOHANG))[0]:
            if time.monotonic() > deadline:
                os.kill(pid, 9)
                sys.exit("child hung")
            time.sleep(0.05)
        assert os.waitstatus_to_exitcode(r[1]) == 0, r
        assert client.command("SELECT 2", timeout=5) == 2
        print("ok")
        """
    )
    r = subprocess.run(
        [sys.executable, "-c", script, url], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "ok"


@fork_warning
def test_connection_in_fork_child(client):
    with client.connection() as conn:
        conn.command("CREATE TEMPORARY TABLE tmp_chpy (a UInt8)")
        pid = os.fork()
        if pid == 0:
            # The pinned connection's socket is the parent's: the child must
            # not use it, and dropping it must not touch it.
            try:
                conn.command("SELECT 1")
                code = 1
            except chconn.UsageError:
                code = 0
            del conn
            gc.collect()
            os._exit(code)
        assert wait_child(pid) == 0
        assert conn.command("SELECT count() FROM tmp_chpy", timeout=5) == 0


def test_gil_released_during_query(client):
    ticks = []
    t = threading.Thread(target=lambda: [ticks.append(1) or time.sleep(0.01) for _ in range(50)])
    t.start()
    client.query_arrow("SELECT sleep(1)")
    during = len(ticks)
    t.join()
    assert during >= 40


SLOW_INSERT = "INSERT INTO {t} SELECT sleepEachRow(0.05) + number FROM numbers(400)"


def interrupt_after(seconds):
    timer = threading.Timer(seconds, lambda: signal.raise_signal(signal.SIGINT))
    timer.start()
    return timer


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("how", ["ctrl_c", "timeout"])
def test_command_insert_cancelled(url, table_name, pinned, how):
    with chconn.Client(url, pool_size=1) as c:
        c.command(f"CREATE TABLE {table_name} (x UInt64) ENGINE = Null")
        target = c.connection() if pinned else c
        qid = f"chpy-{uuid4()}"
        kw = {"query_id": qid, "settings": {"max_block_size": 1}}
        start = time.monotonic()
        if how == "ctrl_c":
            timer = interrupt_after(0.5)
            try:
                with pytest.raises(KeyboardInterrupt):
                    target.command(SLOW_INSERT.format(t=table_name), **kw)
            finally:
                timer.cancel()
        else:
            with pytest.raises(TimeoutError):
                target.command(SLOW_INSERT.format(t=table_name), timeout=0.5, **kw)
        assert time.monotonic() - start < 2
        assert_leaves_processes(url, qid, within=3)
        assert target.command("SELECT 1", timeout=5) == 1
        if pinned:
            target.close()


def test_ctrl_c_cancels_create_as_select(client, url, table_name):
    qid = f"chpy-{uuid4()}"
    timer = interrupt_after(0.5)
    start = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            client.command(f"CREATE TABLE {table_name} ENGINE = Memory AS "
                           "SELECT sleepEachRow(0.05) + number x FROM numbers(400)",
                           query_id=qid, settings={"max_block_size": 1})
    finally:
        timer.cancel()
    assert time.monotonic() - start < 2
    assert_leaves_processes(url, qid, within=3)
    # Older servers (25.8, 26.3) keep the partly filled table; newer ones remove it.
    if client.command(f"EXISTS TABLE {table_name}"):
        assert client.command(f"SELECT count() FROM {table_name}") < 400
    assert client.command("SELECT 1") == 1


@pytest.mark.parametrize("method", ["query", "command", "query_arrow", "query_polars"])
@pytest.mark.parametrize("pinned", [False, True])
def test_ctrl_c_raises_without_waiting_for_the_server(url, method, pinned):
    if method == "query_arrow":
        pytest.importorskip("pyarrow")
    if method == "query_polars":
        pytest.importorskip("polars")
    with chconn.Client(url, pool_size=1) as c:
        target = c.connection() if pinned else c
        qid = f"chpy-{uuid4()}"
        timer = interrupt_after(0.5)
        start = time.monotonic()
        try:
            with pytest.raises(KeyboardInterrupt):
                # The server sees the cancel only after a 3 s sleep ends.
                getattr(target, method)("SELECT sleepEachRow(3) FROM numbers(4)", query_id=qid,
                                        settings={"max_block_size": 1})
        finally:
            timer.cancel()
        assert time.monotonic() - start < 1.5
        # The connection is settled in the background; the next call waits for it.
        assert target.command("SELECT 1", timeout=10) == 1
        assert_leaves_processes(url, qid, within=5)
        if pinned:
            target.close()


@fork_warning
@pytest.mark.parametrize("method", ["query_rows_stream", "query_arrow_stream"])
def test_a_stream_of_the_parent_raises_in_a_fork_child(client, method):
    if method == "query_arrow_stream":
        pytest.importorskip("pyarrow")
    with getattr(client, method)("SELECT number FROM numbers(300000)") as s:
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                list(s)
            except chconn.UsageError as e:
                s.close()
                code = 0 if "parent process" in str(e) else 2
            finally:
                os._exit(code)
        assert wait_child(pid, within=15) == 0
        assert len(list(s)) > 0
