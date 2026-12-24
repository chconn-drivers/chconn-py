import gc
import threading
import time
import weakref
from uuid import uuid4

import pytest

import chconn
from test_lifecycle import assert_leaves_processes

SLOW = "SELECT number, sleepEachRow(0.02) z FROM numbers(60)"
SMALL = {"max_block_size": 5}
METHODS = ["command", "query", "query_arrow", "query_df", "query_polars", "query_np"]


def needs(method):
    for lib in {"query_arrow": ["pyarrow"], "query_df": ["pyarrow", "pandas"], "query_polars": ["polars"],
                "query_np": ["numpy"], "query_arrow_stream": ["pyarrow"]}.get(method, []):
        pytest.importorskip(lib)


@pytest.mark.parametrize("method", METHODS)
def test_reports_come_while_the_query_runs(client, method):
    needs(method)
    got = []
    start = time.monotonic()
    getattr(client, method)(SLOW, settings=SMALL,
                            on_progress=lambda p: got.append((time.monotonic(), p, threading.get_ident())))
    end = time.monotonic()
    assert sum(p.rows for _, p, _ in got) == 60 and sum(p.total_rows for _, p, _ in got) == 60
    assert sum(p.bytes for _, p, _ in got) == 480 \
        and 0.5e9 < sum(p.elapsed_ns for _, p, _ in got) < (end - start) * 1e9
    assert {t for *_, t in got} == {threading.get_ident()}
    # Spread over the query, not given at its end.
    assert got[0][0] - start < (end - start) / 2


@pytest.mark.parametrize("method", ["query_rows_stream", "query_arrow_stream"])
def test_streams_report(client, method):
    needs(method)
    got = []
    with getattr(client, method)(SLOW, settings=SMALL, on_progress=got.append) as s:
        assert len(list(s)) > 0
    assert sum(p.rows for p in got) == 60


def test_insert_select_reports_what_it_wrote(client, table_name):
    client.command(f"CREATE TABLE {table_name} (n UInt64) ENGINE = Memory")
    got = []
    client.command(f"INSERT INTO {table_name} SELECT number FROM numbers(1000)", on_progress=got.append)
    assert sum(p.written_rows for p in got) == 1000 and sum(p.written_bytes for p in got) == 8000
    assert repr(got[0]).startswith("Progress(rows=")


class Stop(Exception):
    pass


def stop(p):
    raise Stop


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_an_exception_cancels_the_query(url, method, pinned):
    needs(method)
    with chconn.Client(url, pool_size=1) as c:
        target = c.connection() if pinned else c
        qid = f"chpy-{uuid4()}"
        start = time.monotonic()
        with pytest.raises(Stop):
            getattr(target, method)("SELECT number, sleepEachRow(0.05) z FROM numbers(1000)", query_id=qid,
                                    settings=SMALL, on_progress=stop)
        assert time.monotonic() - start < 3
        assert_leaves_processes(url, qid, within=5)
        assert target.command("SELECT 1", timeout=5) == 1
        target.close()


def test_an_exception_cancels_an_insert_select(client, url, table_name):
    client.command(f"CREATE TABLE {table_name} (n UInt64) ENGINE = Null")
    qid = f"chpy-{uuid4()}"
    with pytest.raises(Stop):
        client.command(f"INSERT INTO {table_name} SELECT number + sleepEachRow(0.05) FROM numbers(1000)",
                       query_id=qid, settings=SMALL, on_progress=stop)
    assert_leaves_processes(url, qid, within=5)


@pytest.mark.parametrize("insert", [False, True])
def test_the_callback_cannot_use_the_connection_of_its_query(client, table_name, insert):
    client.command(f"CREATE TABLE {table_name} (n UInt64) ENGINE = Null")
    sql = "SELECT number + sleepEachRow(0.02) FROM numbers(100)"
    if insert:
        sql = f"INSERT INTO {table_name} {sql}"
    with client.connection() as c:
        with pytest.raises(chconn.UsageError, match="calls on_progress" if insert else "still open"):
            c.command(sql, settings=SMALL, on_progress=lambda p: c.command("SELECT 1"))
        assert c.command("SELECT 7") == 7


def test_the_callback_may_close_its_stream_and_use_the_client(client):
    got, streams = [], []

    def close(p):
        if streams:
            got.append(client.command("SELECT 5"))
            streams[0].close()

    streams.append(client.query_rows_stream(SLOW, settings=SMALL, on_progress=close))
    start = time.monotonic()
    with pytest.raises(chconn.UsageError, match="closed"):
        list(streams[0])
    assert time.monotonic() - start < 3 and got[0] == 5


@pytest.mark.parametrize("how", ["read", "closed", "failed", "open"])
@pytest.mark.parametrize("method", ["query_rows_stream", "query_arrow_stream"])
def test_a_callback_that_holds_its_stream_does_not_keep_it(client, url, method, how):
    needs(method)

    class Callback:
        def __call__(self, p):
            pass

    def use():
        call = Callback()
        sql = {"failed": "SELECT number, throwIf(number = 50) FROM numbers(100)", "open": SLOW}.get(
            how, "SELECT number FROM numbers(100000)")
        call.stream = s = getattr(client, method)(sql, on_progress=call, settings=SMALL, query_id=qid)
        if how == "read":
            list(s)
        elif how == "closed":
            s.close()
        elif how == "failed":
            with pytest.raises(chconn.ServerError):
                list(s)
        return weakref.ref(call)

    qid = f"chpy-{uuid4()}"
    ref = use()
    gc.collect()
    assert ref() is None
    assert_leaves_processes(url, qid, within=5)


def test_not_callable(client):
    with pytest.raises(TypeError, match="on_progress must be callable"):
        client.query("SELECT 1", on_progress=1)


def test_an_exception_that_holds_its_arrow_stream_does_not_keep_it(client):
    pa = pytest.importorskip("pyarrow")

    class Failed(Exception):
        pass

    def use():
        def report(p):
            raise error

        error = Failed("no")
        error.stream = client.query_arrow_stream(SLOW, on_progress=report, settings=SMALL)
        with pytest.raises(pa.ArrowException, match="no"):
            pa.RecordBatchReader.from_stream(error.stream).read_all()
        return weakref.ref(error)

    ref = use()
    # pyarrow read it, so one reference is let go of by the next call only.
    client.command("SELECT 1")
    gc.collect()
    assert ref() is None
