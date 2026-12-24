import datetime as dt
import gc
import itertools
import signal
import threading
import time
from decimal import Decimal
from ipaddress import ip_address
from urllib.parse import urlsplit
from uuid import UUID

import pytest

import chconn
from chconn import dbapi
from test_insert import kilobytes
from test_lifecycle import assert_leaves_processes

UTC = dt.timezone.utc


@pytest.fixture
def con(url):
    with dbapi.connect(url) as c:
        yield c


@pytest.fixture
def cur(con):
    with con.cursor() as c:
        yield c


def options(url):
    u = urlsplit(url)
    return {"host": u.hostname, "port": u.port, "username": u.username, "password": u.password or "",
            "database": u.path[1:]}


def one(cur, sql, parameters=None):
    cur.execute(sql, parameters)
    (row,) = cur.fetchall()
    return row[0] if len(row) == 1 else row


def test_module_globals():
    assert (dbapi.apilevel, dbapi.threadsafety, dbapi.paramstyle) == ("2.0", 1, "pyformat")
    assert issubclass(dbapi.Warning, Exception) and issubclass(dbapi.Error, Exception)
    assert issubclass(dbapi.InterfaceError, dbapi.Error) and issubclass(dbapi.DatabaseError, dbapi.Error)
    for name in ["DataError", "OperationalError", "IntegrityError", "InternalError", "ProgrammingError",
                 "NotSupportedError"]:
        assert issubclass(getattr(dbapi, name), dbapi.DatabaseError)
        assert getattr(dbapi.Connection, name) is getattr(dbapi, name)
    assert dbapi.Date(2020, 1, 2) == dt.date(2020, 1, 2) and dbapi.Binary(b"a") == b"a"
    assert dbapi.TimestampFromTicks(1.5) == dt.datetime(1970, 1, 1, 0, 0, 1, 500000, tzinfo=UTC)
    at = time.localtime(86400 * 9)
    assert dbapi.DateFromTicks(86400 * 9) == dt.date(*at[:3])
    assert dbapi.TimeFromTicks(86400 * 9) == dbapi.Time(*at[3:6])


# Connections


def test_the_session_lasts(con, cur):
    cur.execute("SET max_threads = 3")
    assert cur.description is None and cur.rowcount == -1
    cur.execute("CREATE TEMPORARY TABLE tmp_chpy (a UInt8)")
    cur.executemany("INSERT INTO tmp_chpy (a) VALUES (%s)", [(1,), (2,)])
    with con.cursor() as other:
        assert one(other, "SELECT sum(a) FROM tmp_chpy") == 3
        assert one(other, "SELECT getSetting('max_threads')") == 3


def test_options_are_those_of_the_client(url):
    with dbapi.connect(**options(url), settings={"max_threads": 3}) as c, c.cursor() as cur:
        assert one(cur, "SELECT getSetting('max_threads')") == 3


def test_commit_and_rollback(url, client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8) ENGINE = Memory")
    with dbapi.connect(url) as c:
        c.cursor().execute(f"INSERT INTO {table_name} (a) VALUES (%s)", [1])
        c.commit()
        with pytest.raises(dbapi.NotSupportedError, match="already made are saved"):
            c.rollback()
    with pytest.raises(KeyError):
        with dbapi.connect(url) as c:
            c.cursor().execute(f"INSERT INTO {table_name} (a) VALUES (%s)", [2])
            raise KeyError
    assert client.query(f"SELECT a FROM {table_name} ORDER BY a").result_rows == [(1,), (2,)]


def test_after_close(url):
    c = dbapi.connect(url)
    cur, closed = c.cursor(), c.cursor()
    closed.close()
    closed.close()
    for f in (lambda: closed.execute("SELECT 1"), closed.fetchone, closed.fetchall, closed.fetchmany):
        with pytest.raises(dbapi.InterfaceError, match="the cursor is closed"):
            f()
    cur.execute("SELECT 1")
    c.close()
    c.close()
    for f in (c.cursor, c.commit, c.rollback, cur.fetchone, lambda: cur.execute("SELECT 1"), c.__enter__):
        with pytest.raises(dbapi.InterfaceError, match="the connection is closed"):
            f()
    cur.close()


def test_errors_of_connect():
    with pytest.raises(dbapi.OperationalError) as e:
        dbapi.connect("clickhouse://default@127.0.0.1:1/default")
    assert isinstance(e.value.__cause__, chconn.NetworkError)
    with pytest.raises(dbapi.ProgrammingError):
        dbapi.connect("http://x")


# Rows


def test_fetch(cur):
    cur.execute("SELECT number FROM numbers(10) SETTINGS max_block_size = 3")
    assert cur.rowcount == -1 and cur.arraysize == 1
    assert cur.fetchone() == (0,) and cur.fetchmany() == [(1,)]
    assert cur.fetchmany(4) == [(2,), (3,), (4,), (5,)]
    cur.arraysize = 2
    assert cur.fetchmany() == [(6,), (7,)] and next(cur) == (8,)
    assert cur.fetchall() == [(9,)]
    assert cur.fetchone() is None and cur.fetchmany() == [] and cur.fetchall() == [] and list(cur) == []
    cur.execute("SELECT number FROM numbers(5)")
    assert [n for n, in cur] == [0, 1, 2, 3, 4]
    cur.execute("SELECT 1 AS a WHERE 0")
    assert cur.description[0][0] == "a" and cur.fetchall() == []


def test_nothing_to_fetch(cur):
    for run in (lambda: None, lambda: cur.execute("SET max_threads = 1"),
                lambda: cur.executemany("SELECT %s", [(1,)])):
        run()
        for f in cur.fetchone, cur.fetchmany, cur.fetchall:
            with pytest.raises(dbapi.ProgrammingError, match="no statement with a result"):
                f()


def test_one_block_is_held(cur):
    cur.execute("SELECT number FROM numbers(1000) SETTINGS max_block_size = 10")
    for i in range(1000):
        assert cur.fetchone() == (i,) and len(cur._rows) == 10


@pytest.mark.parametrize("how", ["close", "execute", "connection", "gc"])
def test_leaving_rows_cancels(url, how):
    with dbapi.connect(url) as c:
        cur = c.cursor()
        cur.execute("SELECT queryID(), sleepEachRow(0.05) FROM numbers(1000) SETTINGS max_block_size = 5")
        qid = cur.fetchone()[0]
        if how == "close":
            cur.close()
        elif how == "execute":
            assert one(cur, "SELECT 7") == 7
        elif how == "connection":
            c.close()
        else:
            del cur
            gc.collect()
        assert_leaves_processes(url, qid, within=5)
        if how != "connection":
            assert one(c.cursor(), "SELECT 7") == 7


def test_a_second_cursor(con):
    a, b = con.cursor(), con.cursor()
    a.execute("SELECT number FROM numbers(3)")
    for _ in range(2):
        with pytest.raises(dbapi.ProgrammingError, match="another cursor of this connection has rows left"):
            b.execute("SELECT 1")
        with pytest.raises(dbapi.ProgrammingError, match="another cursor"):
            b.executemany("INSERT INTO t (a) VALUES (%s)", [(1,)])
    assert a.fetchone() == (0,)
    # All rows read, but not the end.
    assert a.fetchmany(2) == [(1,), (2,)]
    assert one(b, "SELECT 7") == 7
    assert a.fetchone() is None
    # A block read to find that rows are left is not lost.
    a.execute("SELECT number FROM numbers(4) SETTINGS max_block_size = 2")
    assert a.fetchmany(2) == [(0,), (1,)]
    with pytest.raises(dbapi.ProgrammingError, match="another cursor"):
        b.execute("SELECT 1")
    assert a.fetchall() == [(2,), (3,)]
    # Nor is the error at the end of the other's rows.
    # The server may drop rows it has not sent when an error follows at once.
    a.execute("SELECT throwIf(number + sleepEachRow(0.1) = 2) FROM numbers(4) "
              "SETTINGS max_block_size = 1, max_threads = 1")
    assert a.fetchmany(2) == [(0,), (0,)]
    assert one(b, "SELECT 7") == 7
    for _ in range(2):
        with pytest.raises(dbapi.DatabaseError, match="throwIf"):
            a.fetchone()


def test_a_value_that_cannot_be_read_ends_the_rows(con):
    a, b = con.cursor(), con.cursor()
    a.execute("SELECT if(number = 2, unhex('ff'), 'a') FROM numbers(100000) SETTINGS max_block_size = 1, "
              "max_threads = 1")
    assert a.fetchmany(2) == [("a",), ("a",)]
    for _ in range(3):
        with pytest.raises(dbapi.NotSupportedError, match="UTF-8"):
            a.fetchone()
        assert one(b, "SELECT 7") == 7


@pytest.mark.parametrize("when", ["fetch", "another execute"])
def test_an_interrupt_does_not_reach_another_cursor(con, when):
    a, b = con.cursor(), con.cursor()
    a.execute("SELECT sleepEachRow(0.2) FROM numbers(20) SETTINGS max_block_size = 1")
    a.fetchone()
    timer = threading.Timer(0.3, signal.raise_signal, (signal.SIGINT,))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            if when == "fetch":
                a.fetchall()
            else:
                while True:
                    with pytest.raises(dbapi.ProgrammingError, match="another cursor"):
                        b.execute("SELECT 1")
                    a.fetchone()
    finally:
        timer.cancel()
    for c in b, con.cursor(), b:
        assert one(c, "SELECT 7") == 7
    with pytest.raises(dbapi.OperationalError, match="interrupted"):
        a.fetchall()
    assert one(a, "SELECT 8") == 8


def test_an_interrupt_after_a_block_was_read(con):
    """The rows of that block are lost: the fetch after does not go on without them."""
    a = con.cursor()
    a.execute("SELECT number FROM numbers(4) SETTINGS max_block_size = 1")
    assert a.fetchone() == (0,)
    stream = a._stream

    class Interrupted:
        close = stream.close

        def _next_block(self):
            stream._next_block()
            raise KeyboardInterrupt

    a._stream = Interrupted()
    with pytest.raises(KeyboardInterrupt):
        a.fetchone()
    a._stream = stream
    with pytest.raises(dbapi.OperationalError, match="interrupted"):
        a.fetchone()
    assert one(con.cursor(), "SELECT 7") == 7


# Description


def test_description(cur):
    cur.execute("SELECT 1::UInt8 a, NULL::Nullable(Decimal(10, 2)) b, 'x'::LowCardinality(Nullable(String)) c, "
                "'x'::FixedString(1) d, now() e, [1::Decimal(5, 1)] f")
    assert cur.description == [
        ("a", "UInt8", None, None, None, None, False),
        ("b", "Nullable(Decimal(10, 2))", None, None, 10, 2, True),
        ("c", "LowCardinality(Nullable(String))", None, None, None, None, True),
        ("d", "FixedString(1)", None, None, None, None, False),
        ("e", "DateTime", None, None, None, None, False),
        ("f", "Array(Decimal(5, 1))", None, None, None, None, False)]


@pytest.mark.parametrize("obj, names", [
    (dbapi.STRING, ["String", "Enum8('a(' = 1)", "Nullable(String)", "LowCardinality(Nullable(String))"]),
    (dbapi.BINARY, ["FixedString(3)", "Nullable(FixedString(3))"]),
    (dbapi.NUMBER, ["Int8", "UInt256", "Float32", "BFloat16", "Bool", "Nullable(Decimal(10, 2))", "IntervalDay",
                    "SimpleAggregateFunction(sum, UInt64)", "LowCardinality(UInt8)",
                    "SimpleAggregateFunction(quantiles(0.5, 0.9), Nullable(Float64))"]),
    (dbapi.DATETIME, ["Date", "Date32", "DateTime('UTC')", "Nullable(DateTime64(3, 'Asia/Tokyo'))", "Time64(3)"]),
    (dbapi.ROWID, []),
])
def test_type_objects(obj, names):
    everything = {"String", "FixedString(3)", "Int8", "Date"}
    for n in names:
        assert obj == n and n == obj and not obj != n
    others = everything - {n for n in everything if n in names}
    assert all(obj != n for n in others | {"Array(String)", "Map(String, UInt8)", "UUID", "", None, 1})
    assert obj == obj
    # Equal to several strings, it can have no hash that is theirs.
    with pytest.raises(TypeError, match="unhashable"):
        hash(obj)


# Parameters


VALUES = [
    (None, "Nullable(Nothing)"), (True, "Bool"), (5, "Int64"), (-5, "Int64"), (2**63, "UInt64"),
    (-2**63 - 1, "Int128"), (2**127, "UInt128"), (-2**255, "Int256"), (2**256 - 1, "UInt256"),
    (0.1, "Float64"), (float("inf"), "Float64"),
    ("it's \\ %s %(a)s {x:Int8}\n\0 é", "String"), ("", "String"),
    (Decimal("1.50"), "Decimal(3, 2)"), (Decimal("1E+3"), "Decimal(4, 0)"), (Decimal("-0.001"), "Decimal(3, 3)"),
    (Decimal(0), "Decimal(1, 0)"), (Decimal("1E-76"), "Decimal(76, 76)"),
    (dt.date(1900, 1, 1), "Date32"), (dt.date(2299, 12, 31), "Date32"),
    (dt.datetime(2020, 1, 2, 3, 4, 5, 6, tzinfo=UTC), "DateTime64(6, 'UTC')"),
    (dt.datetime(1, 1, 1, tzinfo=UTC), "DateTime64(6, 'UTC')"),
    (UUID(int=5), "UUID"), (ip_address("1.2.3.4"), "IPv4"), (ip_address("::1"), "IPv6"),
    ([], "Array(Nothing)"), ([1, None], "Array(Nullable(Int64))"), ([None], "Array(Nullable(Nothing))"),
    ([-1, 2**63], "Array(Int128)"), ([1, 0.5], "Array(Float64)"), ([[], [1]], "Array(Array(Int64))"),
    ([Decimal("1.5"), Decimal("20")], "Array(Decimal(3, 1))"), (["a'b\\", "%s"], "Array(String)"),
    ([ip_address("1.2.3.4"), None], "Array(Nullable(IPv4))"), ([UUID(int=5)], "Array(UUID)"),
    ([dt.datetime(2020, 1, 2, tzinfo=UTC)], "Array(DateTime('UTC'))"),
    ([dt.datetime(2020, 1, 2, tzinfo=UTC), dt.datetime(1950, 1, 2, tzinfo=UTC)], "Array(DateTime64(6, 'UTC'))"),
    ([dt.datetime(2020, 1, 2, tzinfo=UTC), dt.datetime(2020, 1, 2, 0, 0, 0, 5, UTC)], "Array(DateTime64(6, 'UTC'))"),
    ([dt.datetime(2020, 1, 2, tzinfo=UTC), None], "Array(Nullable(DateTime64(6, 'UTC')))"),
    (dt.datetime(2020, 1, 2, tzinfo=UTC), "DateTime64(6, 'UTC')"),
    ((1, "a", None), "Tuple(Int64, String, Nullable(Nothing))"),
    ([(1, None), (2, "x")], "Array(Tuple(Int64, Nullable(String)))"), (([True], (1.5,)), "Tuple(Array(Bool), Tuple(Float64))"),
]


@pytest.mark.parametrize("v, ty", VALUES, ids=lambda x: repr(x)[:30])
def test_a_value_arrives_exactly(cur, v, ty):
    for sql, p in ("SELECT %s, toTypeName(%s)", [v, v]), ("SELECT %(v)s, toTypeName(%(v)s)", {"v": v}):
        got, name = one(cur, sql, p)
        assert (got, type(got), name) == (v, type(v), ty)


def test_other_values(cur):
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    naive = dt.datetime(2020, 1, 2, 3)
    for v, want, ty in [
        (naive, naive.replace(tzinfo=UTC), "DateTime64(6, 'UTC')"),
        (np.int64(5), 5, "Int64"), (np.float32(0.5), 0.5, "Float64"), (np.bool_(True), True, "Bool"),
        (bytearray(b"ab"), "ab", "String"),
        (dt.datetime(2020, 1, 2, 3, tzinfo=dt.timezone(dt.timedelta(hours=3))), naive.replace(hour=0, tzinfo=UTC),
         "DateTime64(6, 'UTC')")]:
        assert one(cur, "SELECT %s, toTypeName(%s)", [v, v]) == (want, ty)
    for tz in None, "Asia/Tokyo":
        t = pd.Timestamp("2020-01-02 03:04:05.123456789", tz=tz)
        assert one(cur, "SELECT toString(%s)", [t]) == str(t.tz_convert("UTC") if tz else t)[:29]
    assert one(cur, "SELECT hex(%s) AS h", [b"\xff\0'"]) == "FF0027"


@pytest.mark.parametrize("s", [0, 5, 999, 1000, 2020, 9999, 10000, 20200101, 2**32, 16725225600, 253402300799, -1, -2,
                               -2020, -20200101, -62135596800])
def test_datetimes_near_1970_and_far_from_it(cur, s):
    pd = pytest.importorskip("pandas")
    epoch = dt.datetime(1970, 1, 1, tzinfo=UTC)
    for us in 0, 1, 500000, 999999:
        v = epoch + dt.timedelta(seconds=s, microseconds=us)
        tokyo = v.astimezone(dt.timezone(dt.timedelta(hours=9))) if v.year < 9999 else v
        for x in v, v.replace(tzinfo=None), tokyo:
            assert one(cur, "SELECT %s, %s, %s", [x, [x, None], (x, 1)]) == (v, [v, None], (v, 1))
    if abs(s) < 2**33:
        for ns in 1, 999999999:
            t = pd.Timestamp(s * 10**9 + ns, tz="UTC")
            assert one(cur, "SELECT toUnixTimestamp64Nano(%s)", [t]) == t.value


def test_a_masked_value_is_null(cur):
    np = pytest.importorskip("numpy")
    a = np.ma.MaskedArray([1, 2], mask=[False, True])
    for m in np.ma.masked, a[1], np.ma.array(7, mask=True):
        assert one(cur, "SELECT %s", [m]) is None
        assert one(cur, "SELECT %s, toTypeName(%s)", [[1, m], [1, m]]) == ([1, None], "Array(Nullable(Int64))")
    assert one(cur, "SELECT %s", [np.ma.array(7, mask=False)]) == 7


@pytest.mark.parametrize("v, err, msg", [
    ({}, dbapi.ProgrammingError, "type dict: no ClickHouse type"), (object(), dbapi.ProgrammingError, "object"),
    (dt.timedelta(1), dbapi.ProgrammingError, "timedelta"), ((), dbapi.ProgrammingError, "empty tuple"),
    (Decimal("NaN"), dbapi.ProgrammingError, "not a finite"), (Decimal("1E+77"), dbapi.DataError, "76 digits"),
    (2**256, dbapi.DataError, "256 bits"), (dt.date(1899, 12, 31), dbapi.DataError, "1899-12-31"),
    ([1, "a"], dbapi.ProgrammingError, "no common type"), ([2**53 + 1, 0.5], dbapi.ProgrammingError, "no common"),
    ([1, True], dbapi.ProgrammingError, "no common"), ([[1], None], dbapi.ProgrammingError, "no common"),
])
def test_values_without_a_type_are_refused(cur, v, err, msg):
    with pytest.raises(err, match=msg):
        cur.execute("SELECT %s", [v])


@pytest.mark.parametrize("ty", ["DateTime", "DateTime('Asia/Tokyo')", "Nullable(DateTime)", "DateTime64(3)", "DateTime64(6, 'Asia/Tokyo')",
                                "DateTime64(9)", "Date", "Date32"])
def test_datetimes_after_in(client, cur, table_name, ty):
    client.command(f"CREATE TABLE {table_name} (t {ty}) ENGINE = MergeTree ORDER BY t SETTINGS allow_nullable_key = 1")
    at, other = dt.datetime(2020, 1, 2), dt.datetime(2020, 1, 3, 5, 6, 7)
    cur.execute(f"INSERT INTO {table_name} (t) VALUES (%s)", [at.date() if ty.startswith("Date3") or ty == "Date" else at])
    for op, p, n in [("t IN %s", [at, other], 1), ("t IN %s", (at,), 1), ("t IN %s", (at, None), 1), ("t IN %s", [other], 0),
                     ("t NOT IN %s", [other], 1), ("(t, 1) IN %s", [(at, 1)], 1), ("t = %s", at, 1), ("t >= %s", at, 1),
                     ("t < %s", at, 0), ("t = %s", other, 0)]:
        assert one(cur, f"SELECT count() FROM {table_name} WHERE {op}", [p]) == n, op


def test_datetimes_after_in_that_a_server_may_refuse(cur):
    """As the README says: a newer server takes some, and answers right."""
    at, other = dt.datetime(2020, 1, 2), dt.datetime(2020, 1, 3)
    part = at.replace(microsecond=5)
    for f in "toDateTime", "toDate":
        for sql, p, n in [("IN (%s, %s)", [at, other], 1), ("IN (%s, %s)", [other, other], 0), ("IN %s", [[at, None]], 1),
                          ("IN %s", [[other, None]], 0), ("IN %s", [[part]], int(f == "toDate"))]:
            try:
                cur.execute(f"SELECT {f}('2020-01-02') {sql}", p)
            except dbapi.ProgrammingError as e:
                assert "Type mismatch in IN" in str(e)
            else:
                assert cur.fetchall() == [(n,)], (f, sql, p)


@pytest.mark.parametrize("ty", ["DateTime64(0)", "DateTime64(3, \\'Asia/Tokyo\\')"])
def test_a_date_that_python_cannot_hold(cur, ty):
    cur.execute(f"SELECT reinterpret(9000000000000000, '{ty}')")
    for _ in range(2):
        with pytest.raises(dbapi.DataError, match="outside the years"):
            cur.fetchall()
    assert one(cur, "SELECT 1") == 1


def test_parameters_in_a_statement(cur):
    sql = "SELECT number FROM numbers(10) WHERE number IN %s ORDER BY number LIMIT %s OFFSET %s"
    cur.execute(sql, ((1, 3, 5, 7), 2, 1))
    assert cur.fetchall() == [(3,), (5,)]
    cur.execute("SELECT number FROM numbers(10) WHERE number IN %s", [[2]])
    assert cur.fetchall() == [(2,)]
    # Server parameters, alone and beside others; a name that is generated too.
    assert one(cur, "SELECT {a:UInt8}", {"a": 5}) == 5
    assert one(cur, "SELECT { p0 : UInt8 }, %(x)s, {_p0:String}, %(x)s, %(p0)s",
               {"p0": 1, "_p0": "b", "x": 7, "unused": object()}) == (1, 7, "b", 7, 1)
    assert one(cur, "SELECT %(a b-c)s", {"a b-c": 5}) == 5


@pytest.mark.parametrize("sql, want", [
    ("SELECT 7 % 4, %s", (3, 1)),
    ("SELECT 7 %% 4, %s", (3, 1)),
    ("SELECT 'a%sale%', %s", ("a%sale%", 1)),
    ("SELECT '100%', '50%%', '%%s', 'it''s %d \\' %s', %s", ("100%", "50%", "%s", "it's %d ' %s", 1)),
    ("SELECT `a%b`, \"a%%b\", %s FROM (SELECT 5 AS `a%b`)", (5, 5, 1)),
    ("SELECT /* %s ' */ %s -- %s '\n", 1),
    ("SELECT 5 # %s\n, %s", (5, 1)),
    ("SELECT $a$%s '$a$, %s", ("%s '", 1)),
    ("SELECT /* a /* %s ' */ %s ' */ %s", 1), ("SELECT /*/ %s */ %s /* /*/ %s */ %s */", 1),
    ("SELECT ‘%s it's %%’, “b%%s”, %s FROM (SELECT 5 AS `b%%s`)", ("%s it's %", 5, 1)),
    ("SELECT 'a''%s', '%s''b', '''%s''', %s", ("a'%s", "%s'b", "'%s'", 1)),
    ("SELECT `a``%s`, \"b\"\"%s\", %s FROM (SELECT 5 AS `a\\`%s`, 6 AS `b\"%s`)", (5, 6, 1)),
    ("SELECT formatDateTime(toDateTime(0, 'UTC'), '%Y-%%m'), %s", ("1970-01", 1)),
])
def test_percent_signs(cur, sql, want):
    assert one(cur, sql, [1]) == want


def test_without_parameters_the_statement_is_sent_as_it_is(cur):
    assert one(cur, "SELECT '%s', '%%', 7 % 4, '%(a)s'") == ("%s", "%%", 3, "%(a)s")
    # Given, even if there are none.
    assert one(cur, "SELECT '%%'", ()) == one(cur, "SELECT '%%'", {}) == "%"


@pytest.mark.parametrize("sql, p, msg", [
    ("SELECT %s, %s", [1], "more placeholders than the 1"), ("SELECT %s", [1, 2], "only 1 placeholders"),
    ("SELECT 1 -- %s", [1], "only 0"), ("SELECT %(a)s", {"b": 1}, "lack 'a'"),
    ("SELECT %s", {"a": 1}, "takes a dict"), ("SELECT %(a)s", [1], "takes a dict"),
    ("SELECT %s", "a", "not str"), ("SELECT %s", 5, "not int"),
    ("SELECT ‘%s’", [1], "inside quotes"), ("SELECT 'a''%(a)s'", {"a": 1}, "inside quotes"),
    ("SELECT %s /* %s", [1, 2], "only 1 placeholders"),
    ("SELECT '%s'", [1], "inside quotes"), ("SELECT 'a %(a)s'", {"a": 1}, "inside quotes"),
])
def test_parameters_that_do_not_match(cur, sql, p, msg):
    with pytest.raises(dbapi.ProgrammingError, match=msg):
        cur.execute(sql, p)


# Inserts


@pytest.mark.parametrize("sql", [
    "INSERT INTO {t} (a, `b c`) VALUES (%s, %s)",
    " insert into table default.{t}(a,\"b c\")\nvalues(%s,%s) ; ",
    "INSERT INTO `default`.`{t}` (`a`, `b c`) VALUES (%(x)s, %(y y)s)",
])
def test_executemany_is_one_insert(client, cur, table_name, monkeypatch, sql):
    client.command(f"CREATE TABLE {table_name} (a UInt64, `b c` Nullable(Date), d UInt8 DEFAULT 9) ENGINE = Memory")
    monkeypatch.setattr(cur, "execute", None)
    rows = [(1, dt.date(2020, 1, 2)), (2**64 - 1, None)]
    named = "%(" in sql
    cur.executemany(sql.format(t=table_name), [{"x": a, "y y": b, "z": 0} for a, b in rows] if named else rows)
    assert cur.rowcount == 2 and cur.description is None
    assert client.query(f"SELECT * FROM {table_name} ORDER BY a").result_rows == [(*r, 9) for r in rows]
    cur.executemany(sql.format(t=table_name), [])
    assert cur.rowcount == 0


def test_execute_an_insert(client, cur, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt64, s String) ENGINE = Memory")
    cur.execute(f"INSERT INTO {table_name} (a, s) VALUES (%s, %s)", [1, "it's"])
    assert cur.rowcount == 1
    cur.execute(f"INSERT INTO {table_name} VALUES (%s, %s)", (3, "c"))
    assert cur.rowcount == 1
    # What only the server can read: no number of rows is known.
    for sql, p in [("(a, s) VALUES (%s, upper(%s))", (2, "b")),
                   ("(a, s) VALUES (4, 'd')", None), ("(a, s) SELECT %s, %s", [5, "e"])]:
        cur.execute(f"INSERT INTO {table_name} {sql}", p)
        assert cur.rowcount == -1
    cur.executemany(f"INSERT INTO {table_name} VALUES (%s, %s)", [(6, "f"), (7, "g")])
    assert client.query(f"SELECT * FROM {table_name} ORDER BY a").result_rows == \
        [(1, "it's"), (2, "B"), (3, "c"), (4, "d"), (5, "e"), (6, "f"), (7, "g")]


INSERTS = ["INSERT INTO {t} VALUES (%s, %s, %s)", "insert into table default.{t}\nvalues(%s,%s,%s);", "INSERT INTO `{t}`VALUES(%s, %s, %s)",
           "\n -- %s '\n/* a /* b */ \\ */# c\n INSERT INTO {t} VALUES (%s, %s, %s)", "/**/INSERT INTO {t} (a, `n.x`, z) VALUES (%s, %s, %s)",
           "INSERT INTO {t} VALUES (%(a)s, %(b)s, %(c)s)"]


@pytest.mark.parametrize("sql", INSERTS)
def test_an_insert_without_columns_is_native(con, cur, client, table_name, sql):
    client.command(f"CREATE TABLE {table_name} (m UInt8 MATERIALIZED 1, a UInt8 DEFAULT 3, al UInt8 ALIAS 2, e UInt8 EPHEMERAL, "
                   "`n.x` Array(UInt8), z String) ENGINE = Memory")
    sql = sql.format(t=table_name)
    rows = [(1, [2], "x"), (4, [], "y")]
    if "%(" in sql:
        rows = [dict(zip("abc", r)) for r in rows]
    cur.execute("SET describe_compact_output = 1")
    cur.executemany(sql, iter(rows))
    assert cur.rowcount == 2
    assert client.query(f"SELECT m, * FROM {table_name} ORDER BY a").result_rows == [(1, 1, [2], "x"), (1, 4, [], "y")]
    bad = [300, [2], "x"]
    with pytest.raises(dbapi.DataError, match="300 is out of range for UInt8"):
        cur.execute(sql, dict(zip("abc", bad)) if "%(" in sql else bad)
    cur.executemany(sql, [])
    assert cur.rowcount == 0


def test_an_insert_without_columns_asks_for_them_once(con, cur):
    cur.execute("CREATE TEMPORARY TABLE tmp_chpy (a UInt8, b String)")
    native, asked = con._conn, []

    class Counted:
        insert, query_rows_stream, close = native.insert, native.query_rows_stream, native.close

        def query(self, sql, **options):
            asked.append(sql)
            return native.query(sql, **options)

    con._conn = Counted()
    cur.executemany("INSERT INTO tmp_chpy VALUES (%s, %s)", ((i, "x") for i in range(100)))
    assert cur.rowcount == 100 and asked == ["DESCRIBE TABLE `tmp_chpy`"]
    assert one(cur, "SELECT count(), sum(a) FROM tmp_chpy") == (100, 4950)


def test_an_insert_without_columns_of_another_number(cur, client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8, b UInt8) ENGINE = Memory")
    for sql, n in ("VALUES (%s)", 1), ("VALUES (%s, %s, %s)", 3):
        with pytest.raises(dbapi.ProgrammingError, match=f"{n} placeholders for the 2 columns of .*{table_name}"):
            cur.execute(f"INSERT INTO {table_name} {sql}", [1] * n)
    with pytest.raises(dbapi.ProgrammingError) as e:
        cur.execute("INSERT INTO nope_chpy VALUES (%s)", [1])
    assert e.value.code == 60


def test_names_with_odd_characters(client, cur, table_name):
    client.command(f"CREATE TABLE {table_name} (`a%b` UInt8, `c\\`\\nd` UInt8, `e.f` Array(UInt8)) ENGINE = Memory")
    cur.executemany(f"INSERT INTO {table_name} (`a%b`, `c\\`\\nd`) VALUES (%s, %s)", [(1, 2), (3, 4)])
    cur.executemany(f"INSERT INTO {table_name} (`a%%b`, e.f) VALUES (%s, %s)", [(5, [6])])
    assert cur.rowcount == 1
    assert client.query(f"SELECT * FROM {table_name} ORDER BY 1").result_rows == [(1, 2, []), (3, 4, []), (5, 0, [6])]


def test_executemany_runs_each_to_its_end(cur):
    with pytest.raises(dbapi.DatabaseError, match="throwIf"):
        cur.executemany("SELECT throwIf(number = %s) FROM numbers(5) SETTINGS max_block_size = 1", [(9,), (4,)])


def test_executemany_reads_a_generator_in_parts(client, cur, table_name):
    client.command(f"CREATE TABLE {table_name} (k UInt32, s String) ENGINE = Null")
    seen, n = [], itertools.count()

    def rows():
        for r in kilobytes(100_000):
            if next(n) % 20_000 == 0:
                seen.append(threading.get_ident())
            yield r

    cur.executemany(f"INSERT INTO {table_name} (k, s) VALUES (%s, %s)", rows())
    assert cur.rowcount == 100_000 and len(seen) == 5


def test_errors_of_an_insert(client, cur, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8, CONSTRAINT c CHECK a < 100) ENGINE = Memory")
    sql = f"INSERT INTO {table_name} (a) VALUES (%s)"
    with pytest.raises(dbapi.DataError, match="column `a`, row 1: 300 is out of range") as e:
        cur.executemany(sql, [(1,), (300,)])
    assert isinstance(e.value.__cause__, chconn.UsageError) and e.value.code is None
    with pytest.raises(dbapi.IntegrityError) as e:
        cur.execute(sql, [200])
    assert e.value.code == 469
    for p, msg in ((1, 2), "2 parameters for 1"), ({"a": 1}, "takes a dict"), ("1", "not str"):
        with pytest.raises(dbapi.ProgrammingError, match=msg):
            cur.executemany(sql, [(1,), p])
    with pytest.raises(dbapi.ProgrammingError, match="lack 'x'"):
        cur.execute(sql.replace("%s", "%(x)s"), {"y": 1})
    assert client.command(f"SELECT count() FROM {table_name}") == 0


# Errors


@pytest.mark.parametrize("sql, cls, code", [
    ("SELECT nope", dbapi.ProgrammingError, 47), ("SELEC 1", dbapi.ProgrammingError, 62),
    ("SELECT * FROM nope_chpy", dbapi.ProgrammingError, 60), ("SELECT toUInt8('x')", dbapi.DataError, 6),
    ("DROP TABLE nope_chpy", dbapi.ProgrammingError, 60),
    ("INSERT INTO nope_chpy SELECT 1", dbapi.ProgrammingError, 60),
    ("SELECT sleep(1) SETTINGS max_execution_time = 0.1, timeout_overflow_mode = 'throw'", dbapi.OperationalError,
     159),
    ("SELECT throwIf(1)", dbapi.DatabaseError, 395),
])
def test_server_errors(cur, sql, cls, code):
    with pytest.raises(dbapi.Error) as e:
        cur.execute(sql)
        cur.fetchall()
    assert type(e.value) is cls and e.value.code == code
    assert isinstance(e.value.__cause__, chconn.ServerError) and str(e.value) == str(e.value.__cause__)
    assert one(cur, "SELECT 7") == 7


def test_errors_of_python_are_errors_of_the_module(cur, client, table_name):
    client.command(f"CREATE TABLE {table_name} (s String) ENGINE = Memory")
    lone = "\ud800"
    for sql, p in [("SELECT %s", [lone]), ("SELECT %s", [["a", lone]]), ("SELECT {s:String}", {"s": lone}), (f"SELECT '{lone}'", None),
                   (f"INSERT INTO {table_name} VALUES (upper(%s))", [lone]), (f"INSERT INTO {table_name} VALUES (%s)", [lone])]:
        with pytest.raises(dbapi.DataError):
            cur.execute(sql, p)
    for run in cur.execute, lambda s: cur.executemany(s, []):
        for sql in b"SELECT 1", None:
            with pytest.raises(dbapi.ProgrammingError, match="must be a str, not"):
                run(sql)
    for sql in "SELECT %s", f"INSERT INTO {table_name} VALUES (%s)":
        for p in None, 5:
            with pytest.raises(dbapi.ProgrammingError, match="must be an iterable, not"):
                cur.executemany(sql, p)

    def rows():
        raise UnicodeEncodeError("utf-8", "a", 0, 1, "mine")
        yield

    # Not so one of the program's own.
    with pytest.raises(UnicodeEncodeError, match="mine"):
        cur.executemany(f"INSERT INTO {table_name} VALUES (%s)", rows())
    assert one(cur, "SELECT 7") == 7


def test_the_connection_used_by_the_rows_of_an_insert(con, cur):
    cur.execute("CREATE TEMPORARY TABLE tmp_chpy (a UInt32)")
    other = con.cursor()

    def rows(start):
        for i in range(70_000):
            if i == start:
                other.execute("SELECT number FROM numbers(10000000)")
            yield (i,)

    for start in 0, 69_000:
        with pytest.raises(dbapi.ProgrammingError, match="on this connection"):
            cur.executemany("INSERT INTO tmp_chpy (a) VALUES (%s)", rows(start))
        other.close()
        other = con.cursor()
    assert one(cur, "SELECT 7") == 7


def test_transaction_statements_go_to_the_server(cur):
    cur.execute("SET max_threads = 3")
    # Transactions are off by default.
    for sql, code in ("BEGIN TRANSACTION", 48), ("COMMIT", 649), ("ROLLBACK", 649):
        with pytest.raises(dbapi.DatabaseError) as e:
            cur.execute(sql)
        assert e.value.code == code and isinstance(e.value.__cause__, chconn.ServerError)
        assert one(cur, "SELECT getSetting('max_threads')") == 3


def test_a_column_named_after_bytes_needs_an_alias(url):
    with dbapi.connect(url) as c, pytest.raises(dbapi.OperationalError, match="column name is not valid UTF-8"):
        c.cursor().execute("SELECT hex(%s)", [b"\xff"])
    with dbapi.connect(url) as c:
        assert one(c.cursor(), "SELECT hex(%s) AS h", [b"\xff"]) == "FF"


@pytest.mark.parametrize("lose", ["bytes", "timeout"])
def test_a_lost_connection_is_an_operational_error(url, lose):
    """Programs connect again on that one; InterfaceError is for a closed one."""
    with dbapi.connect(**options(url), query_timeout=0.3) as c:
        cur = c.cursor()
        with pytest.raises(dbapi.OperationalError):
            if lose == "bytes":
                cur.execute("SELECT hex(%s)", [b"\xff"])
            else:
                one(cur, "SELECT sleep(3)")
        if lose == "timeout" and c._conn is not None:
            c._conn.close()    # as after a timeout that the server does not answer
        for run in (lambda: cur.execute("SELECT 1"), lambda: c.cursor().execute("SELECT 1"),
                    lambda: cur.execute("INSERT INTO t SELECT 1"),
                    lambda: cur.execute("INSERT INTO t (a) VALUES (%s)", [1]),
                    lambda: cur.executemany("INSERT INTO t (a) VALUES (%s)", [(1,)])):
            with pytest.raises(dbapi.OperationalError, match="the connection is closed") as e:
                run()
            assert isinstance(e.value.__cause__, chconn.UsageError)
        c.close()
        with pytest.raises(dbapi.InterfaceError, match="the connection is closed"):
            cur.execute("SELECT 1")


def test_other_errors(url, cur):
    with pytest.raises(dbapi.NotSupportedError):
        cur.execute("SELECT sumState(1)")
    with dbapi.connect(**options(url), query_timeout=0.2) as c, pytest.raises(dbapi.OperationalError) as e:
        one(c.cursor(), "SELECT sleep(2)")
    assert isinstance(e.value.__cause__, chconn.TimeoutError)


def test_pandas_read_sql(con):
    pd = pytest.importorskip("pandas")
    with pytest.warns(UserWarning, match="SQLAlchemy"):
        df = pd.read_sql("SELECT number AS n, toString(number) AS s FROM numbers(5) WHERE number >= %(m)s", con,
                         params={"m": 3})
    assert df.to_dict("list") == {"n": [3, 4], "s": ["3", "4"]}
    with pytest.warns(UserWarning, match="SQLAlchemy"):
        parts = list(pd.read_sql("SELECT number AS n FROM numbers(5) WHERE number < %s", con, params=(4,),
                                 chunksize=3))
    assert [len(p) for p in parts] == [3, 1]
    with pytest.warns(UserWarning, match="SQLAlchemy"), pytest.raises(dbapi.ProgrammingError, match="nope"):
        pd.read_sql("SELECT nope", con)
