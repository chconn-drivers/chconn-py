import _thread
import array
import asyncio
import itertools
import math
import threading
import time
import tracemalloc
from collections import UserList
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from ipaddress import IPv4Address, IPv6Address
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import pytest

import chconn


def test_insert_tuples_round_trip(client, table_name):
    client.command(f"CREATE TABLE {table_name} (id UInt64, s String, t DateTime('UTC'), "
                   "d Nullable(Decimal(10, 2)), tags Array(String), m Map(String, UInt8), "
                   "lc LowCardinality(String), e Enum8('a'=1, 'b'=2)) ENGINE = Memory")
    rows = [(1, "x", datetime(2024, 1, 1, tzinfo=timezone.utc), Decimal("1.25"), ["a"], {"k": 1}, "l", "b"),
            (2, "y", datetime(2024, 1, 2), None, [], {}, "l", "a")]
    assert client.insert(table_name, rows, column_names=["id", "s", "t", "d", "tags", "m", "lc", "e"]) == 2
    assert client.query(f"SELECT * FROM {table_name} ORDER BY id").result_rows == [
        rows[0], (2, "y", datetime(2024, 1, 2, tzinfo=timezone.utc), None, [], {}, "l", "a")]


def test_insert_dicts_and_columns(client, table_name):
    numpy = pytest.importorskip("numpy")
    client.command(f"CREATE TABLE {table_name} (a UInt32, b String DEFAULT 'def') ENGINE = Memory")
    client.insert(table_name, [{"a": 1, "b": "x"}])
    client.insert(table_name, {"a": numpy.arange(2, 4, dtype="u4")})      # subset → default for b
    assert client.query(f"SELECT a, b FROM {table_name} ORDER BY a").result_rows == [
        (1, "x"), (2, "def"), (3, "def")]


def test_unknown_column_named(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8) ENGINE = Memory")
    with pytest.raises(chconn.SchemaError, match="nope"):
        client.insert(table_name, [(1,)], column_names=["nope"])


def test_out_of_range_named(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8, f Float32) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="a"):
        client.insert(table_name, [(256, 0.0)], column_names=["a", "f"])
    with pytest.raises(chconn.UsageError, match="f"):
        client.insert(table_name, [(1, 1e300)], column_names=["a", "f"])


def test_insert_many_blocks(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt64) ENGINE = Memory")
    assert client.insert(table_name, {"a": range(200000)}) == 200000
    assert client.command(f"SELECT sum(a) FROM {table_name}") == sum(range(200000))


INTS = ["Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"]


def test_numpy_scalars_into_every_integer_type(client, table_name):
    numpy = pytest.importorskip("numpy")
    cols = ", ".join(f"c{i} {t}" for i, t in enumerate(INTS))
    client.command(f"CREATE TABLE {table_name} ({cols}) ENGINE = Memory")
    names = [f"c{i}" for i in range(len(INTS))]
    row = tuple(numpy.dtype(t.lower()).type(7) for t in INTS)
    client.insert(table_name, [row, tuple([True] * len(INTS))], column_names=names)
    assert client.query(f"SELECT * FROM {table_name} ORDER BY c0").result_rows == [
        tuple([1] * len(INTS)), tuple([7] * len(INTS))]


@pytest.mark.parametrize("ty,bad", [("Int8", -129), ("Int64", 2**63), ("UInt64", -1),
                                    ("UInt16", 65536), ("UInt32", 1.5)])
def test_integer_errors_name_column_and_row(client, table_name, ty, bad):
    client.command(f"CREATE TABLE {table_name} (x {ty}) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=r"`x`.*row 1"):
        client.insert(table_name, [(1,), (bad,)], column_names=["x"])


def test_float32_keeps_inf_and_nan(client, table_name):
    client.command(f"CREATE TABLE {table_name} (i UInt8, f Float32, d Float64) ENGINE = Memory")
    client.insert(table_name, [(1, float("inf"), 1), (2, 1.5, 2.5), (3, float("nan"), float("nan"))],
                  column_names=["i", "f", "d"])
    got = client.query(f"SELECT f, d FROM {table_name} ORDER BY i").result_rows
    assert got[:2] == [(float("inf"), 1.0), (1.5, 2.5)]
    assert math.isnan(got[2][0]) and math.isnan(got[2][1])


def test_numpy_bools(client, table_name):
    numpy = pytest.importorskip("numpy")
    client.command(f"CREATE TABLE {table_name} (b Bool, i UInt8) ENGINE = Memory")
    client.insert(table_name, {"b": numpy.array([True, False]), "i": numpy.array([True, False])})
    client.insert(table_name, [(numpy.bool_(True), numpy.bool_(False))], column_names=["b", "i"])
    assert client.query(f"SELECT b, i FROM {table_name} ORDER BY i, b").result_rows == [
        (False, 0), (True, 0), (True, 1)]


NP_INTS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]


def test_numpy_arrays_of_every_number_type(client, table_name):
    # Each array is read from its buffer, into its own type and into wider ones.
    numpy = pytest.importorskip("numpy")
    cols = ", ".join(f"{t} {t.capitalize().replace('Uint', 'UInt')}" for t in NP_INTS)
    client.command(f"CREATE TABLE {table_name} ({cols}, i64 Int64, f32 Float32, f64 Float64, "
                   "f32w Float64, b Bool, bi UInt8, n Nullable(Int16), "
                   "t DateTime('UTC'), t3 DateTime64(3, 'UTC')) ENGINE = Memory")
    data = {t: numpy.array([0, 7, numpy.iinfo(t).max], dtype=t) for t in NP_INTS}
    data |= {
        "i64": numpy.array([-1, 0, 2**40], dtype="int64"),
        "f32": numpy.array([0.5, -1.5, numpy.inf], dtype="float32"),
        "f64": numpy.array([0.25, 1e300, numpy.nan]),
        "f32w": numpy.array([0.5, 1, 2], dtype="float32"),
        "b": numpy.array([True, False, True]),
        "bi": numpy.array([True, False, True]),
        "n": numpy.array([-3, 0, 3], dtype="int8"),
        "t": numpy.array([0, 1, 1704067200], dtype="int64"),
        "t3": numpy.array([0, 1500, -1], dtype="int64"),
    }
    assert client.insert(table_name, data) == 3
    got = client.query(f"SELECT * FROM {table_name} ORDER BY uint8").result_rows
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    for (name, a), col in zip(data.items(), zip(*got)):
        want = a.tolist()
        if name == "t":
            want = [epoch + timedelta(seconds=x) for x in want]
        elif name == "t3":
            want = [epoch + timedelta(milliseconds=x) for x in want]
        elif name == "f64":
            assert math.isnan(col[2])
            col, want = col[:2], want[:2]
        assert list(col) == want, name


def test_numpy_strided_and_big_endian_arrays_fall_back(client, table_name):
    numpy = pytest.importorskip("numpy")
    client.command(f"CREATE TABLE {table_name} (a UInt64, b Int32, c Float64) ENGINE = Memory")
    a = numpy.arange(10, dtype="uint64")[::2]
    assert not a.flags.c_contiguous
    data = {"a": a, "b": numpy.array([1, -2, 3, -4, 5], dtype=">i4"),
            "c": array.array("d", [0.5] * 5)}
    assert client.insert(table_name, data) == 5
    assert client.query(f"SELECT * FROM {table_name} ORDER BY a").result_rows == [
        (0, 1, 0.5), (2, -2, 0.5), (4, 3, 0.5), (6, -4, 0.5), (8, 5, 0.5)]


@pytest.mark.parametrize("ty,values,bad", [
    ("UInt8", [1, 2, 256], 256), ("Int8", [0, -129, 0], -129), ("UInt32", [0, -1, 0], -1),
    ("Bool", [0, 1, 2], 2), ("Int64", [0, 0, 2**63], 2**63), ("Float32", [0, 1e300, 0], 1e300),
    ("DateTime('UTC')", [0, 2**32, 0], 2**32),
])
def test_numpy_out_of_range_named_by_row(client, table_name, ty, values, bad):
    numpy = pytest.importorskip("numpy")
    client.command(f"CREATE TABLE {table_name} (x {ty}) ENGINE = Memory")
    dtype = "uint64" if bad == 2**63 else ("float64" if isinstance(bad, float) else "int64")
    with pytest.raises(chconn.UsageError, match=rf"`x`, row {values.index(bad)}") as e:
        client.insert(table_name, {"x": numpy.array(values, dtype=dtype)})
    assert f"is out of range for {ty}" in str(e.value)
    assert client.command(f"SELECT count() FROM {table_name}") == 0


def test_numpy_integer_scalars_as_epoch(client, table_name):
    numpy = pytest.importorskip("numpy")
    client.command(f"CREATE TABLE {table_name} (t DateTime('UTC'), t3 DateTime64(3, 'UTC')) "
                   "ENGINE = Memory")
    client.insert(table_name, [(numpy.int64(1), numpy.uint32(1500))], column_names=["t", "t3"])
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    assert client.query(f"SELECT * FROM {table_name}").result_rows == [
        (epoch + timedelta(seconds=1), epoch + timedelta(seconds=1.5))]


def test_bad_type_names_its_module(client, table_name):
    numpy = pytest.importorskip("numpy")
    client.command(f"CREATE TABLE {table_name} (x UInt8) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="numpy.float64"):
        client.insert(table_name, {"x": numpy.array([1.5])})


def test_decimal_too_long_to_scale_exactly(client, table_name):
    client.command(f"CREATE TABLE {table_name} (d Decimal(10, 2)) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="`d`"):
        client.insert(table_name, [(Decimal("1." + "0" * 250 + "1"),)], column_names=["d"])
    assert client.command(f"SELECT count() FROM {table_name}") == 0


def test_a_datetime_of_any_zone_into_date_uses_its_utc_day(client, table_name):
    pd = pytest.importorskip("pandas")
    zones = [ZoneInfo("America/New_York"), ZoneInfo("Asia/Kathmandu"), timezone(timedelta(hours=-14)), timezone.utc]
    # Both sides of the UTC midnight, and the hour New York has twice.
    vs = [datetime(2024, m, d, h, 30, tzinfo=z, fold=f) for z in zones
          for m, d in ((11, 3), (7, 1)) for h in (0, 1, 5, 13, 19, 20, 23) for f in (0, 1)]
    vs += [pd.Timestamp(v) for v in vs]
    client.command(f"CREATE TABLE {table_name} (k UInt32, a Date, b Date32) ENGINE = Memory")
    client.insert(table_name, [(i, v, v) for i, v in enumerate(vs)], column_names=["k", "a", "b"])
    rows = client.query(f"SELECT a, b FROM {table_name} ORDER BY k").result_rows
    assert rows == [(v.astimezone(timezone.utc).date(),) * 2 for v in vs]


def test_aware_datetime_into_date_uses_its_utc_day(client, table_name):
    client.command(f"CREATE TABLE {table_name} (d Date, d32 Date32) ENGINE = Memory")
    t = datetime(2024, 1, 2, 0, 30, tzinfo=timezone(timedelta(hours=2)))   # 2024-01-01 22:30 UTC
    client.insert(table_name, [(t, t)], column_names=["d", "d32"])
    assert client.query(f"SELECT * FROM {table_name}").result_rows == [
        (date(2024, 1, 1), date(2024, 1, 1))]


# 50,000 values of 200 bytes are 10 MB per column as plain strings, ~50 KB as a dictionary.
@pytest.mark.parametrize("setting,encoded", [(None, True), (1, True), (0, False)])
def test_lowcardinality_goes_dictionary_encoded(client, table_name, received_bytes, setting,
                                                encoded):
    client.command(f"CREATE TABLE {table_name} (i UInt32, lc LowCardinality(String), "
                   "lcn LowCardinality(Nullable(String))) ENGINE = Memory")
    v = "x" * 200
    rows = [(i, v if i % 2 else "y", None if i % 3 == 0 else v) for i in range(50_000)]
    settings = None if setting is None else {"low_cardinality_allow_in_native_format": setting}
    qid = str(uuid4())
    client.insert(table_name, rows, column_names=["i", "lc", "lcn"], settings=settings,
                  query_id=qid)
    assert client.query(f"SELECT * FROM {table_name} ORDER BY i").result_rows == rows
    assert (received_bytes(qid) < 1_000_000) == encoded


def test_lowcardinality_fixed_string_goes_plain(client, table_name):
    # push_bytes takes String dictionaries only: the insert asks again for
    # plain values, whatever the caller's setting, with the same query id.
    client.command(f"CREATE TABLE {table_name} (i UInt8, lcf LowCardinality(FixedString(2)), "
                   "lc LowCardinality(String)) ENGINE = Memory")
    rows = [(1, b"ab", "p"), (2, b"c", "q")]
    client.insert(table_name, rows, column_names=["i", "lcf", "lc"], query_id=str(uuid4()),
                  settings={"low_cardinality_allow_in_native_format": 1})
    assert client.query(f"SELECT * FROM {table_name} ORDER BY i").result_rows == [
        (1, b"ab", "p"), (2, b"c\x00", "q")]


def test_null_into_lowcardinality_string_named(client, table_name):
    client.command(f"CREATE TABLE {table_name} (lc LowCardinality(String)) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=r"`lc`, row 1.*NoneType"):
        client.insert(table_name, [("a",), (None,)], column_names=["lc"])


def test_failure_at_end_says_not_atomic(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8, CONSTRAINT small CHECK a < 10) "
                   "ENGINE = Memory")
    with pytest.raises(chconn.ServerError) as e:
        client.insert(table_name, [(20,)], column_names=["a"])
    assert any("not atomic" in n for n in e.value.__notes__)


def test_scalar_types_round_trip(client, table_name):
    client.command(
        f"CREATE TABLE {table_name} (i UInt8, b Bool, fs FixedString(3), d Date, d32 Date32, "
        "t64 DateTime64(3, 'UTC'), dec Decimal(38, 10), u UUID, ip4 IPv4, ip6 IPv6, "
        "e16 Enum16('z' = -1000, 'y' = 7), lcn LowCardinality(Nullable(String)), "
        "lcf LowCardinality(FixedString(2)), tup Tuple(a UInt8, b String), "
        "al Array(LowCardinality(String)), n Nullable(Int32), raw String) ENGINE = Memory")
    u = UUID("61f0c404-5cb3-11e7-907b-a6006ad3dba0")
    t = datetime(2024, 1, 1, 0, 0, 0, 123000, tzinfo=timezone.utc)
    rows = [
        (1, True, b"ab", date(2024, 2, 29), date(1900, 1, 1), t,
         Decimal("-1234567890123456789012345678.0123456789"), u, IPv4Address("1.2.3.4"),
         IPv6Address("::1"), "z", None, "xy", (1, "v"), ["p", "q", "p"], None, b"\xff"),
        (2, 0, "c", date(1970, 1, 1), date(2299, 12, 31), 1704067200123,
         7, str(u), "5.6.7.8", "2001:db8::1", 7, "s", b"x", [2, "w"], [], -5, "é"),
    ]
    names = ["i", "b", "fs", "d", "d32", "t64", "dec", "u", "ip4", "ip6", "e16", "lcn", "lcf",
             "tup", "al", "n", "raw"]
    client.insert(table_name, rows, column_names=names)
    got = client.query(f"SELECT * EXCEPT raw, hex(raw) FROM {table_name} ORDER BY i").result_rows
    assert got == [
        (1, True, b"ab\x00", date(2024, 2, 29), date(1900, 1, 1), t,
         Decimal("-1234567890123456789012345678.0123456789"), u, IPv4Address("1.2.3.4"),
         IPv6Address("::1"), "z", None, b"xy", (1, "v"), ["p", "q", "p"], None, "FF"),
        (2, False, b"c\x00\x00", date(1970, 1, 1), date(2299, 12, 31), t,
         Decimal(7), u, IPv4Address("5.6.7.8"), IPv6Address("2001:db8::1"), "y", "s", b"x\x00",
         (2, "w"), [], -5, "C3A9"),
    ]


@pytest.mark.parametrize("ty,bad,msg", [
    ("Decimal(10, 2)", Decimal("1.234"), "1.234"),
    ("Decimal(4, 2)", Decimal("100"), "100"),
    ("FixedString(2)", "abc", "too long"),
    ("Enum8('a' = 1)", "b", "'b'"),
    ("Enum8('a' = 1)", 2, "2"),
    ("Date", date(2200, 1, 1), "2200"),
    ("DateTime('UTC')", datetime(1960, 1, 1), "1960"),
    ("Bool", 2, "2"),
    ("String", 5, "int"),
    ("Array(UInt8)", "ab", "str"),
    ("UUID", "nope", "nope"),
])
def test_value_errors(client, table_name, ty, bad, msg):
    client.command(f"CREATE TABLE {table_name} (x {ty}) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=r"`x`") as e:
        client.insert(table_name, [(bad,)], column_names=["x"])
    assert msg in str(e.value)


def test_columns_from_any_sequence(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a Int32, b Float64, c String) ENGINE = Memory")
    n = client.insert(table_name, {"a": array.array("i", [1, 2]), "b": (0.5, 1.5), "c": iter("xy")})
    assert n == 2
    assert client.query(f"SELECT * FROM {table_name} ORDER BY a").result_rows == [
        (1, 0.5, "x"), (2, 1.5, "y")]


def test_usage_errors(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8, b UInt8) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="column_names"):
        client.insert(table_name, [(1, 2)])
    with pytest.raises(chconn.UsageError, match=r"row 1.*'b'"):
        client.insert(table_name, [{"a": 1, "b": 2}, {"a": 1}])
    with pytest.raises(chconn.UsageError, match="row 0"):
        client.insert(table_name, [(1,)], column_names=["a", "b"])
    with pytest.raises(chconn.UsageError, match="length"):
        client.insert(table_name, {"a": [1, 2], "b": [1]})
    assert client.insert(table_name, []) == 0
    assert client.command(f"SELECT count() FROM {table_name}") == 0


def test_unsupported_column_type_named(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8, big AggregateFunction(sum, UInt64)) "
                   "ENGINE = Memory")
    with pytest.raises(chconn.UnsupportedError, match=r"AggregateFunction\(sum, UInt64\)"):
        client.insert(table_name, [(1, 2)], column_names=["a", "big"])


def test_quoted_names_and_database(client, table_name):
    client.command(f"CREATE TABLE {table_name} (`we``ird` UInt8, `a b` String) ENGINE = Memory")
    db = client.command("SELECT currentDatabase()")
    client.insert(f"{db}.{table_name}", [(1, "x")], column_names=["we`ird", "a b"])
    assert client.query(f"SELECT * FROM {table_name}").result_rows == [(1, "x")]


def test_settings_and_query_id(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8) ENGINE = Memory")
    with pytest.raises(chconn.ServerError):
        client.insert(table_name, [(1,)], column_names=["a"], settings={"readonly": 1})
    qid = f"chpy-{table_name}"
    client.insert(table_name, [(1,)], column_names=["a"], query_id=qid)
    client.command("SYSTEM FLUSH LOGS")
    assert client.command("SELECT count() FROM system.query_log "
                          f"WHERE query_id = '{qid}' AND type = 'QueryFinish'") == 1


def test_failed_block_named_and_connection_reused(url, table_name):
    with chconn.Client(url, pool_size=1) as c:
        c.command(f"CREATE TABLE {table_name} (a UInt8) ENGINE = Memory")
        data = {"a": [1] * 70000 + [300]}
        with pytest.raises(chconn.UsageError, match=r"row 70000.*block 2") as e:
            c.insert(table_name, data)
        assert "may" in str(e.value)  # earlier blocks may be stored
        assert c.insert(table_name, [(5,)], column_names=["a"]) == 1
        assert c.command(f"SELECT countIf(a = 5) FROM {table_name}") == 1
        c.command(f"DROP TABLE {table_name}")


def test_large_strings(client, table_name):
    client.command(f"CREATE TABLE {table_name} (s String) ENGINE = Memory")
    big = "x" * 1_000_000
    assert client.insert(table_name, {"s": [big] * 40}) == 40
    assert client.command(f"SELECT sum(length(s)) FROM {table_name}") == 40_000_000


def _insert_gone(client, table, within):
    probe = ("SELECT count() FROM system.processes "
             f"WHERE query LIKE 'INSERT INTO `{table}`%' AND query NOT LIKE '%processes%'")
    deadline = time.monotonic() + within
    while (n := client.command(probe)) != 0 and time.monotonic() < deadline:
        time.sleep(0.1)
    return n == 0


@pytest.fixture
def slow_table(client, table_name):
    # Each materialized view sleeps 3 s per block, so the server reads an
    # insert's blocks slowly. Yields a function making the table with `views`.
    out = f"{table_name}_out"
    views = []

    def make(n):
        client.command(f"CREATE TABLE {table_name} (x UInt64, s String) ENGINE = Null")
        client.command(f"CREATE TABLE {out} (x UInt64, z UInt8) ENGINE = Null")
        for i in range(n):
            views.append(f"{table_name}_mv{i}")
            client.command(f"CREATE MATERIALIZED VIEW {views[-1]} TO {out} "
                           f"AS SELECT x, sleep(3) AS z FROM {table_name}")
        return table_name

    yield make
    for v in views:
        client.command(f"DROP VIEW IF EXISTS {v}")
    client.command(f"DROP TABLE IF EXISTS {out}")


def test_insert_ctrl_c_in_write_cancels(client, slow_table):
    # 40 blocks of ~7 MB against a server taking 12 s a block (four views of
    # 3 s): the writes stall on backpressure. Ctrl-C drops the insert before
    # its end and settles the connection at once with a Cancel, which the
    # server may read only after the blocks already in its socket. The limit
    # leaves a slow machine 7 s and is less than one stalled write takes, so
    # a wait that Ctrl-C does not end fails it.
    table = slow_table(4)
    rows = [(i, "x" * 100) for i in range(40 * 65536)]
    threading.Timer(1.0, _thread.interrupt_main).start()
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        client.insert(table, rows, column_names=["x", "s"])
    assert time.monotonic() - t0 < 8
    assert _insert_gone(client, table, 60)


def test_insert_ctrl_c_in_finish(client, slow_table):
    # One block, four views of 3 s each: the end waits ~12 s. Ctrl-C
    # returns at once; the server already has all the data, so the insert
    # runs to its end there (its outcome is unknown to the caller).
    table = slow_table(4)
    threading.Timer(1.0, _thread.interrupt_main).start()
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        client.insert(table, [(i, "") for i in range(10)], column_names=["x", "s"])
    assert time.monotonic() - t0 < 2.5
    assert _insert_gone(client, table, 20)


def test_no_connection_for_empty_or_malformed_data():
    # Nothing to send, or data that cannot be sent: no connection is opened,
    # so a server that refuses connections makes no difference.
    c = chconn.Client(host="127.0.0.1", port=1)
    assert c.insert("t", []) == 0
    assert c.insert("t", {"a": []}) == 0
    with pytest.raises(chconn.UsageError):
        c.insert("t", [(1,)])  # tuples need column_names


def test_float32_out_of_range_message_is_short(client, table_name):
    numpy = pytest.importorskip("numpy")
    pa = pytest.importorskip("pyarrow")
    client.command(f"CREATE TABLE {table_name} (f Float32) ENGINE = Memory")
    for insert in (lambda: client.insert(table_name, [(1e300,)], column_names=["f"]),
                   lambda: client.insert(table_name, {"f": numpy.array([1e300])}),
                   lambda: client.insert_arrow(table_name, pa.table({"f": [1e300]}))):
        with pytest.raises(chconn.UsageError, match=r"1e300 is out of range for Float32") as e:
            insert()
        assert len(str(e.value)) < 200


def kilobytes(n):
    """`n` rows of 1 KB, made one at a time."""
    return ((i, f"{i:01000}") for i in range(n))


def test_a_generator_is_read_in_parts(client, table_name):
    client.command(f"CREATE TABLE {table_name} (k UInt32, s String) ENGINE = Null")
    tracemalloc.start()
    try:
        assert client.insert(table_name, kilobytes(300_000), column_names=["k", "s"]) == 300_000
        assert tracemalloc.get_traced_memory()[1] < 50 << 20
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("kind", ["tuples", "dicts", "iterable", "tuple"])
def test_iterables_of_rows(client, table_name, kind):
    client.command(f"CREATE TABLE {table_name} (a UInt32, b UInt32) ENGINE = Memory")

    class Rows:
        def __init__(self, n):
            self.n = n

        def __iter__(self):
            return ((i, i + 1) for i in range(self.n))

    def insert(n):
        rows = {"tuples": iter(Rows(n)), "dicts": ({"b": b, "a": a} for a, b in Rows(n)),
                "iterable": Rows(n), "tuple": tuple(Rows(n))}[kind]
        return client.insert(table_name, rows, column_names=None if kind == "dicts" else ["a", "b"])

    # None, one, and as many as end with a block.
    counts = [0, 1, 65_536, 65_537]
    assert [insert(n) for n in counts] == counts
    assert client.query(f"SELECT count(), sum(a), sum(b - a) FROM {table_name}").first_row == \
        (sum(counts), sum(n * (n - 1) // 2 for n in counts), sum(counts))


def test_errors_of_a_generator_name_the_row(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt32) ENGINE = Memory")

    def rows(bad):
        for i in range(70_005):
            if i == 70_000:
                yield bad
            yield {"a": i}

    for bad, msg in [({"a": -1}, "column `a`, row 70000: -1 is out of range"),
                     ({"b": 1}, "row 70000 lacks key 'a'"), ((1,), "row 70000: expected a dict")]:
        with pytest.raises(chconn.UsageError, match=f"{msg}.*block 2.*65536 rows"):
            client.insert(table_name, rows(bad))

    def fails(at):
        yield from ((i,) for i in range(at))
        raise KeyError("mine")

    for at in 0, 10, 70_000:
        with pytest.raises(KeyError, match="mine") as e:
            client.insert(table_name, fails(at), column_names=["a"])
        assert ("65536 rows" in "".join(getattr(e.value, "__notes__", []))) == (at > 65_536)
    with pytest.raises(TypeError, match="not iterable"):
        client.insert(table_name, 5, column_names=["a"])


def test_the_rows_of_a_stream_go_into_another_insert(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt32) ENGINE = Memory")
    with client.query_rows_stream("SELECT toUInt32(number) FROM numbers(100000)") as rows:
        assert client.insert(table_name, rows, column_names=["a"]) == 100_000
    # On one connection the stream must end first, as one of a single block has.
    with client.connection() as c:
        with c.query_rows_stream("SELECT 1::UInt32") as rows:
            assert c.insert(table_name, rows, column_names=["a"]) == 1
        with c.query_rows_stream("SELECT toUInt32(number) FROM numbers(1000000)") as rows:
            with pytest.raises(chconn.UsageError, match="still open"):
                c.insert(table_name, rows, column_names=["a"])


@pytest.mark.parametrize("pinned", [False, True])
def test_a_generator_that_uses_the_only_connection(url, client, table_name, pinned):
    client.command(f"CREATE TABLE {table_name} (a UInt32) ENGINE = Memory")

    def looked_up(c, n, at):
        for i in range(n):
            yield (c.command("SELECT {i:UInt32}", parameters={"i": i}) if i in at else i,)

    with chconn.Client(url, pool_size=1) as one:
        c = one.connection() if pinned else one
        with c.query_rows_stream("SELECT toUInt32(number) FROM numbers(1000)") as rows:
            assert c.insert(table_name, rows, column_names=["a"]) == 1000
        assert c.insert(table_name, looked_up(c, 100, range(100)), column_names=["a"]) == 100
        if pinned:
            # The insert holds it after the first block.
            with pytest.raises(chconn.UsageError, match="an insert on this connection is reading") as e:
                c.insert(table_name, looked_up(c, 70_000, [69_000]), column_names=["a"])
            assert "65536 rows" in e.value.__notes__[0]
            c.close()
    assert client.command(f"SELECT uniqExact(a) FROM {table_name} WHERE a < 1000") == 1000


def test_a_generator_that_closes_the_connection_of_its_insert(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt32) ENGINE = Memory")

    def rows(c):
        for i in range(70_000):
            if i == 69_000:
                c.close()
            yield (i,)

    c = client.connection()
    start = time.monotonic()
    # It is closed once the insert has ended.
    assert c.insert(table_name, rows(c), column_names=["a"]) == 70_000
    assert time.monotonic() - start < 5
    with pytest.raises(chconn.UsageError, match="the connection is closed"):
        c.command("SELECT 1")
    assert client.command(f"SELECT uniqExact(a) FROM {table_name}") == 70_000


@pytest.mark.parametrize("kind", ["2-D", "object array", "UserList", "nested UserList", "dates", "keys"])
def test_the_first_block_counts_what_its_values_hold(client, table_name, kind):
    np = pytest.importorskip("numpy")
    text = "x" * 1_000_000
    made = {"2-D": lambda: np.full((1, 125_000), 1.0), "object array": lambda: np.array([text], dtype=object),
            "UserList": lambda: UserList([text]), "nested UserList": lambda: UserList([UserList([text])]),
            "dates": lambda: np.zeros((1, 125_000), dtype="M8[s]"), "keys": lambda: {text: 1}}[kind]
    read = []

    def rows():
        for i in range(60):
            read.append(i)
            yield (made(),)

    # The first block is read before the table is asked for.
    with pytest.raises(chconn.ServerError):
        client.insert(f"{table_name}_missing", rows(), column_names=["a"])
    if "UserList" in kind:    # not copied, so nothing is read after it
        assert len(read) == 1
    else:
        assert 14 <= len(read) <= 18


def test_an_insert_right_after_a_failed_one_on_a_connection(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8) ENGINE = Memory")
    with client.connection() as c:
        for _ in range(20):
            with pytest.raises(chconn.UsageError, match="300 is out of range"):
                c.insert(table_name, [(300,)], column_names=["a"])
            assert c.insert(table_name, ((i,) for i in range(3)), column_names=["a"]) == 3


def test_a_full_pool_is_waited_for_30_seconds(url, client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt32) ENGINE = Memory")

    def looked_up(command):
        for i in range(70_000):
            yield (command("SELECT 1::UInt32") if i == 69_000 else i,)

    def of_a_stream():
        with chconn.Client(url, pool_size=1) as c:
            with c.query_rows_stream("SELECT toUInt32(number) FROM numbers(1000000)") as rows:
                c.insert(table_name, rows, column_names=["a"])

    def of_queries():
        with chconn.Client(url, pool_size=1) as c:
            c.insert(table_name, looked_up(c.command), column_names=["a"])

    async def of_coroutines():
        loop = asyncio.get_running_loop()
        async with chconn.AsyncClient(url, pool_size=1) as c:
            def command(sql):
                return asyncio.run_coroutine_threadsafe(c.command(sql), loop).result()
            await c.insert(table_name, looked_up(command), column_names=["a"])

    async def of_an_async_stream():
        with chconn.Client(url, pool_size=1) as s, s.query_rows_stream("SELECT 1::UInt32") as rows:
            async with chconn.AsyncClient(url, pool_size=1) as c, c.connection():
                more = itertools.chain(rows, ((i,) for i in range(70_000)))
                await c.insert(table_name, more, column_names=["a"])

    def as_many_as_connections():
        both = threading.Barrier(2)

        def insert(c):
            def command(sql):
                both.wait(20)    # each insert holds a connection
                return c.command(sql)
            return c.insert(table_name, looked_up(command), column_names=["a"])

        with chconn.Client(url, pool_size=2) as c, ThreadPoolExecutor(2) as two:
            ends = [f.exception() for f in [two.submit(insert, c) for _ in range(2)]]
        # One may get the connection of the other, which failed.
        raise next(e for e in ends if e)

    with ThreadPoolExecutor(5) as threads:
        start = time.monotonic()
        calls = [threads.submit(f) for f in (
            of_a_stream, of_queries, lambda: asyncio.run(of_coroutines()), lambda: asyncio.run(of_an_async_stream()),
            as_many_as_connections)]
        errors = [c.exception(timeout=60) for c in calls]
    assert 29 < time.monotonic() - start < 45
    assert [type(e) for e in errors] == [chconn.TimeoutError] * 5
    notes = ["pool_size", "65536 rows", "65536 rows", "pool_size", "65536 rows"]
    assert all(n in "".join(e.__notes__) for e, n in zip(errors, notes))


def test_as_many_generators_as_connections(url, client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt32) ENGINE = Memory")
    with chconn.Client(url, pool_size=2) as c, ThreadPoolExecutor(4) as threads:
        both = threading.Barrier(4)

        def rows():
            both.wait(20)
            for i in range(100):
                yield (c.command("SELECT {i:UInt32}", parameters={"i": i}),)

        calls = [threads.submit(c.insert, table_name, rows(), column_names=["a"]) for _ in range(4)]
        assert [f.result(60) for f in calls] == [100] * 4


@pytest.mark.parametrize("kind", ["list", "dict", "array", "sequence"])
def test_a_generator_may_give_the_same_row_again(client, table_name, kind):
    client.command(f"CREATE TABLE {table_name} (a UInt32, b UInt32) ENGINE = Memory")

    class Sequence:    # without __iter__
        def __init__(self):
            self.values = [0, 0]

        def __len__(self):
            return 2

        def __getitem__(self, i):
            return self.values[i]

        def __setitem__(self, i, v):
            self.values[i] = v

    def rows():
        row = {"list": [0, 0], "dict": {"a": 0, "b": 0}, "array": array.array("I", [0, 0]),
               "sequence": Sequence()}[kind]
        a, b = ("a", "b") if kind == "dict" else (0, 1)
        for i in range(70_000):
            row[a], row[b] = i, i + 1
            yield row

    assert client.insert(table_name, rows(), column_names=None if kind == "dict" else ["a", "b"]) == 70_000
    assert client.query(f"SELECT uniqExact(a), sum(b - a) FROM {table_name}").first_row == (70_000, 70_000)


class Items:
    """A sequence of a class that is not known."""

    def __init__(self):
        self.values = [0, 0]

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return self.values[i]

    def __setitem__(self, i, v):
        self.values[i] = v


class MyList(list):
    pass


def changing(kind):
    """A column type, a value for it, and a function that puts a number into
    that value; the number is read back with the expression."""
    np = pytest.importorskip("numpy") if kind.startswith("numpy") else None
    first = lambda v: lambda i: v.__setitem__(0, i)
    if kind == "list":
        return "Array(UInt32)", (v := [0, 7]), first(v), "v[1]"
    if kind == "list in tuple":
        return "Tuple(UInt8, Array(UInt32))", (1, v := [0]), first(v), "v.2[1]"
    if kind == "list in list":
        return "Array(Array(UInt32))", [[5], v := [0]], first(v), "v[2][1]"
    if kind == "dict":
        return "Map(String, UInt32)", (v := {}), lambda i: v.update(k=i), "v['k']"
    if kind == "list in dict":
        return "Map(String, Array(UInt32))", {"k": (v := [0])}, first(v), "v['k'][1]"
    if kind == "dict for a Tuple":
        return "Tuple(a UInt32, b UInt8)", (v := {"b": 1}), lambda i: v.update(a=i), "v.a"
    if kind == "Dynamic":
        return "Dynamic", (v := [0]), first(v), "v.`Array(Int64)`[1]"
    if kind == "bytearray":
        v = bytearray(4)
        return "Array(UInt8)", v, lambda i: v.__setitem__(slice(None), i.to_bytes(4, "little")), \
            "reinterpretAsUInt32(arrayStringConcat(arrayMap(x -> char(x), v)))"
    if kind == "array":
        return "Array(UInt32)", (v := array.array("I", [0])), first(v), "v[1]"
    if kind == "memoryview":
        return "Array(UInt32)", (v := memoryview(array.array("I", [0]))), first(v), "v[1]"
    if kind == "numpy":
        return "Array(UInt32)", (v := np.zeros(2, np.uint32)), first(v), "v[1]"
    if kind == "numpy view":
        v = np.zeros((2, 3), np.uint32)
        return "Array(UInt32)", v[:, 1], lambda i: v.__setitem__((0, 1), i), "v[1]"
    if kind == "numpy of objects":
        v = np.empty(1, object)
        v[0] = [0]
        return "Array(Array(UInt32))", v, first(v[0]), "v[1][1]"
    if kind == "numpy masked":
        return "Array(UInt32)", (v := np.ma.zeros(2, np.uint32)), first(v), "v[1]"
    if kind == "list subclass":
        return "Array(UInt32)", (v := MyList([0])), first(v), "v[1]"
    assert kind == "other class"
    return "Array(UInt32)", (v := Items()), first(v), "v[1]"


CHANGING = ["list", "list in tuple", "list in list", "dict", "list in dict", "dict for a Tuple", "Dynamic",
            "bytearray", "array", "memoryview", "numpy", "numpy view", "numpy of objects", "numpy masked",
            "list subclass", "other class"]
CHANGING_SETTINGS = {"allow_experimental_dynamic_type": 1}


@pytest.mark.parametrize("rows", ["tuples", "lists", "dicts", "column"])
@pytest.mark.parametrize("kind", CHANGING)
def test_a_generator_may_change_a_value_it_gave(client, table_name, kind, rows):
    ty, v, change, read = changing(kind)
    client.command(f"CREATE TABLE {table_name} (i UInt32, v {ty}) ENGINE = Memory", settings=CHANGING_SETTINGS)
    n = 1000

    def given():
        for i in range(n):
            change(i)
            yield {"tuples": (i, v), "lists": [i, v], "dicts": {"i": i, "v": v}, "column": v}[rows]
        change(n)

    if rows == "column" and kind == "memoryview":
        with pytest.raises(chconn.UsageError, match="column `v`, row 0: .*memoryview.* cannot be copied"):
            client.insert(table_name, {"i": range(n), "v": given()})
        return
    data = {"i": range(n), "v": given()} if rows == "column" else given()
    names = ["i", "v"] if rows in ("tuples", "lists") else None
    assert client.insert(table_name, data, column_names=names) == n
    assert client.query(f"SELECT count(), countIf({read} = i) FROM {table_name}").first_row == (n, n)


def test_a_value_that_holds_itself_is_not_copied_for_ever(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a Array(Array(UInt32))) ENGINE = Memory")
    v = []
    v += [v, v]
    with pytest.raises(chconn.UsageError, match="column `a`, row 0"):
        client.insert(table_name, iter([(v,)]), column_names=["a"])


def test_copied_values_leave_a_generator_the_only_connection(url, client, table_name):
    np = pytest.importorskip("numpy")
    client.command(f"CREATE TABLE {table_name} (a Array(UInt32), d DateTime, n UInt32, m Map(String, UInt32), "
                   "x Nullable(UInt8)) "
                   "ENGINE = Memory")

    def rows(c):
        for i in range(100):
            c.command("SELECT 1")
            yield (np.array([i]) if i % 2 else [i], datetime(2026, 1, 1), np.uint32(i), {"a": i}, np.ma.masked)

    with chconn.Client(url, pool_size=1) as c:
        assert c.insert(table_name, rows(c), column_names=["a", "d", "n", "m", "x"]) == 100
    assert client.query(f"SELECT countIf(a[1] = n AND m['a'] = n AND x IS NULL) FROM {table_name}").first_row == (100,)


@pytest.mark.parametrize("kind", ["array", "nested", "dict"])
def test_the_first_block_of_a_generator_is_bounded(client, table_name, kind):
    np = pytest.importorskip("numpy")
    client.command(f"CREATE TABLE {table_name} (a Array({'String' if kind == 'nested' else 'Float64'})) ENGINE = Null")

    def rows():
        for i in range(40):
            if kind == "nested":
                yield ([f"{i:0100000}" for _ in range(10)],)
            else:
                a = np.full(125_000, float(i))
                yield {"a": a} if kind == "dict" else (a,)

    tracemalloc.start()
    try:
        assert client.insert(table_name, rows(), column_names=None if kind == "dict" else ["a"]) == 40
        assert tracemalloc.get_traced_memory()[1] < 30 << 20
    finally:
        tracemalloc.stop()
