"""The client over HTTP: what is the same as over the native protocol, and what is not."""

import asyncio
import http.server
import os
import threading
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from urllib.parse import urlsplit

import pytest

import chconn
from chconn import dbapi


@pytest.fixture
def url():
    url = os.environ.get("CHCONN_TEST_HTTP_URL")
    return url or pytest.skip("CHCONN_TEST_HTTP_URL is not set")


@pytest.fixture
def keywords(url):
    u = urlsplit(url)
    return {"host": u.hostname, "port": u.port, "username": u.username or "default", "password": u.password or "",
            "http": True, "secure": u.scheme == "https"}


@pytest.fixture
def table(client):
    name = f"chpy_{uuid.uuid4().hex[:12]}"
    yield name
    client.command(f"DROP TABLE IF EXISTS {name}")


@pytest.mark.parametrize("compression", [None, "lz4", "zstd"])
def test_rows(keywords, table, compression):
    with chconn.Client(**keywords, compression=compression) as c:
        c.ping()
        assert c.server_timezone == c.command("SELECT serverTimezone()")
        c.command(f"CREATE TABLE {table} (n UInt64, s Nullable(String), d Decimal(9, 2), a Array(UInt8), "
                  "t DateTime('UTC'), l LowCardinality(String)) ENGINE = Memory")
        rows = [(i, None if i % 3 == 0 else str(i), Decimal(i) / 4, [1] * (i % 4),
                 datetime(2024, 1, 2, tzinfo=timezone.utc), "xy"[i % 2]) for i in range(100_000)]
        assert c.insert(table, rows, column_names=["n", "s", "d", "a", "t", "l"]) == len(rows)
        res = c.query(f"SELECT * FROM {table} WHERE n >= {{from:UInt64}} ORDER BY n", parameters={"from": 10},
                      settings={"max_block_size": 1000}, query_id=f"chpy-{uuid.uuid4()}")
        assert res.result_rows == rows[10:] and res.column_types[1] == "Nullable(String)"
        with c.query_rows_stream(f"SELECT n FROM {table} ORDER BY n") as s:
            assert [n for n, in s] == list(range(len(rows)))


def test_arrow(url, table):
    pa = pytest.importorskip("pyarrow")
    with chconn.Client(url) as c:
        c.command(f"CREATE TABLE {table} (a UInt32, s String) ENGINE = Memory")
        data = pa.table({"a": pa.array(range(1000), pa.uint32()), "s": [str(i) for i in range(1000)]})
        assert c.insert_arrow(table, data) == 1000
        got = c.query_arrow(f"SELECT * FROM {table} ORDER BY a")
        assert got.to_pylist() == data.to_pylist()


def test_async(url):
    async def main():
        async with chconn.AsyncClient(url) as c:
            assert await asyncio.gather(*(c.command(f"SELECT {i}") for i in range(20))) == list(range(20))
            async with c.query_rows_stream("SELECT number FROM numbers(200000)") as rows:
                assert sum([n async for n, in rows]) == 19999900000
    asyncio.run(main())


def test_errors(url, keywords):
    with chconn.Client(url, pool_size=1) as c:
        with pytest.raises(chconn.ServerError) as e:
            c.query("SELECT * FROM no_such_table")
        assert e.value.code == 60
        with pytest.raises(chconn.ServerError, match="stop"):
            c.query("SELECT throwIf(number = 900000, 'stop') FROM numbers(1000000)", settings={"max_block_size": 1000})
        with pytest.raises(chconn.TimeoutError):
            c.command("SELECT sleep(3)", timeout=0.2)
        for sql in "SET max_threads = 1", "CREATE TEMPORARY TABLE t (a UInt8)":
            with pytest.raises(chconn.UnsupportedError, match="session"):
                c.command(sql)
        assert c.command("SELECT 1") == 1
    with pytest.raises(chconn.ServerError), chconn.Client(**keywords | {"password": "wrong"}) as c:
        c.ping()
    with pytest.raises(chconn.UsageError, match="http_path"):
        chconn.Client(http_path="/x")
    chconn.Client(http_path="").close()


def test_an_answer_that_is_not_from_clickhouse():
    class Page(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            paths.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", "5")
            self.end_headers()
            self.wfile.write(b"hello")

        def log_message(self, *_):
            pass

    paths = []
    with http.server.HTTPServer(("127.0.0.1", 0), Page) as server:
        threading.Thread(target=server.serve_forever).start()
        try:
            for c in (chconn.Client(f"http://127.0.0.1:{server.server_port}/db?http_path=/click"),
                      chconn.Client(host="127.0.0.1", port=server.server_port, http=True, http_path="/click")):
                with c, pytest.raises(chconn.NetworkError, match="not from ClickHouse.*hello"):
                    c.ping()
        finally:
            server.shutdown()
    assert len(paths) == 2 and all(p.startswith("/click?") for p in paths)


def test_a_column_with_a_backtick(url, table):
    with chconn.Client(url) as c:
        c.command(f"CREATE TABLE {table} (`a``b` UInt8, `c d` UInt8) ENGINE = Memory")
        assert c.insert(table, {"a`b": [1], "c d": [2]}) == 1
        assert c.query(f"SELECT * FROM {table}").result_rows == [(1, 2)]


def test_an_insert_with_limits_of_results(url, table):
    limits = {"max_result_rows": 1, "max_result_bytes": 1, "limit": 1, "offset": 1}
    with chconn.Client(url) as c:
        c.command(f"CREATE TABLE {table} (a UInt8, b UInt8, c UInt8) ENGINE = Memory")
        assert c.insert(table, {"a": [1, 4], "b": [2, 5], "c": [3, 6]}, settings=limits) == 2
        assert c.query(f"SELECT * FROM {table} ORDER BY a").result_rows == [(1, 2, 3), (4, 5, 6)]


def test_tables_without_rows(url):
    pytest.importorskip("pyarrow")
    pytest.importorskip("pandas")
    pytest.importorskip("polars")
    with chconn.Client(url) as c:
        for method in "query_arrow", "query_df", "query_polars":
            assert getattr(c, method)("SELECT 1 a WHERE 0").shape == (0, 0)
        assert c.query_np("SELECT 1 a WHERE 0") == {}


def test_no_rows(url):
    with chconn.Client(url) as c:
        r = c.query("SELECT 1 a WHERE 0")
        assert r.result_rows == [] and r.column_names == () and r.first_row is None
        assert c.command("SELECT 1 WHERE 0") is None


def test_dbapi(url, table):
    with dbapi.connect(url) as con, con.cursor() as cur:
        cur.execute(f"CREATE TABLE {table} (a UInt8, b String) ENGINE = Memory")
        assert cur.description is None
        with pytest.raises(dbapi.ProgrammingError):
            cur.fetchall()
        cur.executemany(f"INSERT INTO {table} VALUES (%s, %s)", [(1, "x"), (2, "y")])
        assert cur.rowcount == 2
        cur.execute(f"SELECT * FROM {table} WHERE a > %s", (1,))
        assert cur.description[1][0] == "b" and cur.fetchall() == [(2, "y")]
        for sql in "SELECT a FROM {} WHERE a > 5", "/* a /* b */ */ -- c\n (select 1 FROM {} WHERE 0)":
            cur.execute(sql.format(table))
            assert cur.description == [] and cur.fetchone() is None and cur.fetchall() == []
        cur.execute("KILL QUERY WHERE 0 TEST")
        assert cur.fetchall() == []
