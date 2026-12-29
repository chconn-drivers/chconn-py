"""The wide integers, Decimal256, BFloat16, Time, Time64, Interval, Nothing,
the geo types and SimpleAggregateFunction: read as rows and as Arrow, and
inserted from rows and from Arrow, checked on the server."""

import math
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from ipaddress import IPv4Address
from uuid import UUID

import pytest

import chconn

I128 = (-(2**127), 2**127 - 1)
U128 = (0, 2**128 - 1)
I256 = (-(2**255), 2**255 - 1)
U256 = (0, 2**256 - 1)
WIDE = """SELECT toInt128('-170141183460469231731687303715884105728') i128a,
  toInt128('170141183460469231731687303715884105727') i128b,
  toUInt128('340282366920938463463374607431768211455') u128,
  toInt256('-57896044618658097711785492504343953926634992332820282019728792003956564819968') i256a,
  toInt256('57896044618658097711785492504343953926634992332820282019728792003956564819967') i256b,
  toUInt256('115792089237316195423570985008687907853269984665640564039457584007913129639935') u256,
  toInt128(-5) small, CAST(NULL AS Nullable(Int256)) n, [toUInt128(1), toUInt128(2)] arr"""


def test_wide_integers_as_rows(client):
    r = client.query(WIDE)
    assert r.first_row == (I128[0], I128[1], U128[1], I256[0], I256[1], U256[1], -5, None, [1, 2])
    assert all(type(v) is int for v in r.first_row[:7])


def test_wide_integers_as_decimal_text_in_arrow(client):
    t = client.query_arrow(WIDE)
    assert str(t.schema.field("i128a").type) == "large_string"
    assert t.schema.field("i256a").metadata[b"chconn:type"] == b"Int256"
    assert t.to_pylist() == [{"i128a": str(I128[0]), "i128b": str(I128[1]), "u128": str(U128[1]),
                              "i256a": str(I256[0]), "i256b": str(I256[1]), "u256": str(U256[1]),
                              "small": "-5", "n": None, "arr": ["1", "2"]}]
    assert str(client.query_arrow(WIDE, strings="view").schema.field("u128").type) == "string_view"
    df = client.query_df(WIDE)
    assert int(df["u128"][0]) == U128[1] and list(df["arr"][0]) == ["1", "2"]
    pl = pytest.importorskip("polars")
    p = client.query_polars(WIDE)
    assert p["i128a"].cast(pl.Int128)[0] == I128[0]


DECIMALS = """SELECT toDecimal256('-9999999999999999999999999999999999999999999999999999999999999999999999999999', 0) d0,
  toDecimal256('0.0000000000000000000000000000000000000000000000000000000000000000000000000001', 76) d76,
  CAST('-123456789012345678901234567890.0123456789' AS Decimal(40, 10)) d40,
  CAST(NULL AS Nullable(Decimal(50, 2))) n, [CAST('1.5' AS Decimal(39, 1))] arr"""


def test_decimal256_as_rows_and_arrow(client):
    r = client.query(DECIMALS).first_row
    assert r == (Decimal("-" + "9" * 76), Decimal("0." + "0" * 75 + "1"),
                 Decimal("-123456789012345678901234567890.0123456789"), None, [Decimal("1.5")])
    t = client.query_arrow(DECIMALS)
    assert str(t.schema.field("d40").type) == "decimal256(40, 10)"
    assert t.to_pylist()[0] == dict(zip(["d0", "d76", "d40", "n", "arr"], r))
    assert client.query_df(DECIMALS)["d76"][0] == r[1]


def test_decimal256_is_unsupported_by_polars(client):
    pytest.importorskip("polars")
    with pytest.raises(chconn.UnsupportedError, match="`arr` of type Array\\(Decimal\\(39, 1\\)\\)"):
        client.query_polars("SELECT [CAST('1.5' AS Decimal(39, 1))] arr")
    assert client.command("SELECT 1") == 1


def test_bfloat16(tclient, need):
    need(24, 11, "BFloat16")
    q = ("SELECT toBFloat16(1.5) a, toBFloat16(-0.0078125) b, toBFloat16(1e38) c, "
         "CAST(NULL AS Nullable(BFloat16)) n, [toBFloat16(2)] arr, toBFloat16(nan) nan")
    a, b, c, n, arr, nan = tclient.query(q).first_row
    assert (a, b, n, arr) == (1.5, -0.0078125, None, [2.0]) and math.isnan(nan)
    # The upper 16 bits of the float32, which the server cuts to.
    assert c == tclient.command("SELECT toFloat64(toBFloat16(1e38))")
    t = tclient.query_arrow(q)
    assert str(t.schema.field("a").type) == "float"
    assert t.column("b").to_pylist() == [-0.0078125]
    assert tclient.query_polars(q)["a"][0] == 1.5


def test_time_and_time64_as_timedelta_and_duration(tclient, need):
    need(25, 6, "Time and Time64")
    q = ("SELECT CAST(-90061 AS Time) neg, CAST('999:59:59' AS Time) max, "
         "CAST('-12:00:00.123456789' AS Time64(9)) t9, CAST('25:00:00.5' AS Time64(1)) t1, "
         "CAST(NULL AS Nullable(Time64(3))) n, [CAST(1 AS Time)] arr")
    neg, mx, t9, t1, n, arr = tclient.query(q).first_row
    assert neg == timedelta(days=-1, hours=-1, minutes=-1, seconds=-1)
    assert mx == timedelta(hours=999, minutes=59, seconds=59)
    # Cut to microseconds towards the past, as a DateTime64(9) is in rows.
    assert t9 == -timedelta(hours=12, microseconds=123457)
    assert t1 == timedelta(hours=25, milliseconds=500) and n is None
    assert arr == [timedelta(seconds=1)]
    t = tclient.query_arrow(q)
    assert str(t.schema.field("neg").type) == "duration[s]"
    assert str(t.schema.field("t9").type) == "duration[ns]"
    assert str(t.schema.field("t1").type) == "duration[ms]"
    assert t.column("t9").cast("int64").to_pylist() == [-43_200_123_456_789]
    df = tclient.query_df(q)
    assert df["t9"][0].value == -43_200_123_456_789
    p = tclient.query_polars(q)
    assert p["max"][0] == mx


def test_interval_as_its_count(client):
    q = ("SELECT toIntervalDay(-3) d, toIntervalNanosecond(5) ns, toIntervalYear(2) y, "
         "[toIntervalMonth(1)] arr")
    assert client.query(q).first_row == (-3, 5, 2, [1])
    t = client.query_arrow(q)
    assert str(t.schema.field("d").type) == "int64"
    assert t.schema.field("ns").metadata[b"chconn:type"] == b"IntervalNanosecond"
    assert client.query_polars(q)["y"][0] == 2


def test_nothing(client):
    q = "SELECT NULL n, [] e, [NULL] en, CAST([] AS Array(Array(Nothing))) ee"
    assert client.query(q).first_row == (None, [], [None], [])
    t = client.query_arrow(q)
    assert str(t.schema.field("n").type) == "null"
    assert str(t.schema.field("e").type) == "large_list<item: null>"
    assert t.to_pylist() == [{"n": None, "e": [], "en": [None], "ee": []}]
    assert client.query_df(q)["n"][0] is None
    assert client.query_polars(q)["en"].to_list() == [[None]]


GEO = """SELECT CAST((1.5, -2) AS Point) p, CAST([(0, 0), (1, 0)] AS Ring) r,
  CAST([(0, 0), (1, 1)] AS LineString) l, CAST([[(0, 0)], [(2, 2)]] AS MultiLineString) ml,
  CAST([[(0, 0), (1, 0), (0, 1)]] AS Polygon) pg, CAST([[[(0, 0)]], []] AS MultiPolygon) mp"""


def test_geo_types_as_tuples_and_lists(client):
    p, r, ln, ml, pg, mp = client.query(GEO).first_row
    assert p == (1.5, -2.0) and r == [(0.0, 0.0), (1.0, 0.0)] and ln == [(0.0, 0.0), (1.0, 1.0)]
    assert ml == [[(0.0, 0.0)], [(2.0, 2.0)]] and pg == [[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]]
    assert mp == [[[(0.0, 0.0)]], []]
    t = client.query_arrow(GEO)
    assert t.schema.field("p").metadata[b"chconn:type"] == b"Point"
    assert str(t.schema.field("p").type) == "struct<1: double not null, 2: double not null>"
    assert t.column("mp").to_pylist() == [[[[{"1": 0.0, "2": 0.0}]], []]]
    assert client.query_polars(GEO)["r"][0][1] == {"1": 1.0, "2": 0.0}


def test_simple_aggregate_function_as_its_value_type(client):
    q = ("SELECT CAST(5 AS SimpleAggregateFunction(sum, UInt64)) s, "
         "CAST(NULL AS SimpleAggregateFunction(anyLast, Nullable(String))) n, "
         "CAST([1, 2] AS SimpleAggregateFunction(groupArrayArray, Array(UInt8))) a")
    assert client.query(q).first_row == (5, None, [1, 2])
    t = client.query_arrow(q)
    assert str(t.schema.field("s").type) == "uint64"
    assert t.schema.field("s").metadata[b"chconn:type"] == b"SimpleAggregateFunction(sum, UInt64)"
    assert t.to_pylist() == [{"s": 5, "n": None, "a": [1, 2]}]


def test_empty_results_keep_the_types(tclient):
    q = ("SELECT toInt256(number) a, toDecimal256(number, 3) b, toIntervalDay(number) c, "
         "CAST((number, 1) AS Point) d, NULL e FROM numbers(0)")
    assert tclient.query(q).result_rows == []
    t = tclient.query_arrow(q)
    assert t.num_rows == 0 and [str(f.type) for f in t.schema][:3] == [
        "large_string", "decimal256(76, 3)", "int64"]


LOW_CARDINALITY = {
    "Int64": ([-5, 7], "int64"),
    "UInt8": ([0, 255], "uint8"),
    "Int128": ([I128[0], 1], "large_string"),
    "Float64": ([1.5, 0.0], "double"),
    "Date": ([date(2024, 1, 2), date(1970, 1, 1)], "date32[day]"),
    "DateTime('UTC')": ([datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
                         datetime(1970, 1, 1, tzinfo=timezone.utc)], "timestamp[s, tz=UTC]"),
    "UUID": ([UUID(int=5), UUID(int=0)], "fixed_size_binary[16]"),
    "IPv4": ([IPv4Address("1.2.3.4"), IPv4Address("0.0.0.0")], "uint32"),
    "FixedString(2)": ([b"ab", b"\0\0"], "dictionary<values=fixed_size_binary[2], indices=int32, ordered=0>"),
}


@pytest.mark.parametrize("ty", LOW_CARDINALITY)
def test_lowcardinality_of_other_types(tclient, table_name, ty):
    (a, b), arrow = LOW_CARDINALITY[ty]
    tclient.command(f"CREATE TABLE {table_name} (i UInt8, v LowCardinality({ty}), "
                    f"n LowCardinality(Nullable({ty})), l Array(LowCardinality({ty}))) ENGINE = Memory",
                    settings={"allow_suspicious_low_cardinality_types": 1})
    rows = [(0, a, None, [a, b]), (1, b, b, []), (2, a, a, [b]), (3, b, None, [b, b])]
    tclient.insert(table_name, rows, column_names=["i", "v", "n", "l"])
    q = f"SELECT * FROM {table_name} ORDER BY i"
    assert tclient.query(q).result_rows == rows
    plain = "toString(v), toString(n), arrayMap(x -> toString(x), l)"
    want = tclient.query(f"SELECT {plain} FROM {table_name} ORDER BY i").result_rows
    t = tclient.query_arrow(q)
    assert [str(t.schema.field(c).type) for c in "vn"] == [arrow] * 2
    assert t.column("n").null_count == 2 and t.schema.field("n").nullable
    assert t.schema.field("v").metadata[b"chconn:type"] == f"LowCardinality({ty})".encode()
    # Back from Arrow, the server has the same values again.
    tclient.command(f"TRUNCATE TABLE {table_name}")
    tclient.insert_arrow(table_name, t)
    assert tclient.query(f"SELECT {plain} FROM {table_name} ORDER BY i").result_rows == want
    assert tclient.query_arrow(q + " LIMIT 0").schema == t.schema


def test_lowcardinality_of_a_number_in_a_dataframe(tclient):
    pytest.importorskip("pandas")
    df = tclient.query_df("SELECT toLowCardinality(toInt64(number % 3)) v FROM numbers(9)")
    assert str(df["v"].dtype) == "int64" and df["v"].sum() == 9


# Inserts.


def count(client, table):
    return client.command(f"SELECT count() FROM {table}")


def test_insert_wide_integers_from_rows(client, table_name):
    client.command(f"CREATE TABLE {table_name} (k UInt8, a Int128, b UInt128, c Int256, d UInt256, "
                   "n Nullable(Int256), arr Array(UInt128)) ENGINE = Memory")
    rows = [(0, I128[0], U128[1], I256[0], U256[1], None, [1, U128[1]]),
            (1, str(I128[1]), "0", str(I256[1]), "0", "-1", [])]
    client.insert(table_name, rows, column_names=["k", "a", "b", "c", "d", "n", "arr"])
    got = client.query(f"SELECT toString(a), toString(b), toString(c), toString(d), toString(n), "
                       f"toString(arr) FROM {table_name} ORDER BY k").result_rows
    assert got == [(str(I128[0]), str(U128[1]), str(I256[0]), str(U256[1]), None,
                    f"[1,{U128[1]}]"),
                   (str(I128[1]), "0", str(I256[1]), "0", "-1", "[]")]


@pytest.mark.parametrize("col, bad", [("a", 2**127), ("b", -1), ("c", 2**255), ("d", 2**256),
                                      ("d", -1), ("a", 1.0), ("b", "x1"), ("c", str(2**255)),
                                      ("d", b"1")])
def test_wide_integer_errors_insert_nothing(client, table_name, col, bad):
    client.command(f"CREATE TABLE {table_name} (a Int128, b UInt128, c Int256, d UInt256) "
                   "ENGINE = Memory")
    row = {"a": 0, "b": 0, "c": 0, "d": 0}
    with pytest.raises(chconn.UsageError, match=f"column `{col}`, row 1"):
        client.insert(table_name, [row, {**row, col: bad}])
    assert count(client, table_name) == 0


def test_insert_wide_integers_from_arrow(client, table_name):
    pa = pytest.importorskip("pyarrow")
    client.command(f"CREATE TABLE {table_name} (k UInt8, a Int128, b UInt256) ENGINE = Memory")
    src = pa.table({"k": [0, 1], "a": pa.array([-5, 7], pa.int64()),
                    "b": pa.array([1, 2], pa.uint64())})
    client.insert_arrow(table_name, src)
    # What query_arrow gives (decimal text) goes back as it came.
    client.insert_arrow(table_name, client.query_arrow(
        f"SELECT k + 10 k, a, b FROM {table_name} UNION ALL "
        f"SELECT 20, toInt128('{I128[0]}'), toUInt256('{U256[1]}')", strings="view"))
    src = pa.table({"k": [30], "a": pa.array([Decimal(-12)], pa.decimal128(38, 0)),
                    "b": pa.array([Decimal("15.000")], pa.decimal256(40, 3))})
    client.insert_arrow(table_name, src)
    # ClickHouse's own Arrow output: little-endian bytes.
    src = pa.table({"k": [31], "a": pa.array([(-2).to_bytes(16, "little", signed=True)], pa.binary(16)),
                    "b": pa.array([(2**255).to_bytes(32, "little")], pa.binary(32))})
    client.insert_arrow(table_name, src)
    got = client.query(f"SELECT k, toString(a), toString(b) FROM {table_name} ORDER BY k").result_rows
    assert got == [(0, "-5", "1"), (1, "7", "2"), (10, "-5", "1"), (11, "7", "2"),
                   (20, str(I128[0]), str(U256[1])), (30, "-12", "15"), (31, "-2", str(2**255))]
    for b, msg in [([0, -1], "row 1: -1 is out of range for UInt256"),
                   (["0", "1e3"], "row 1: '1e3' is not an integer"),
                   (["0", str(2**256)], f"row 1: {2**256} is out of range for UInt256"),
                   (pa.array([Decimal("1.5")] * 2, pa.decimal128(5, 1)),
                    "row 0: 1.5 has more than 0 decimal places")]:
        with pytest.raises(chconn.UsageError, match=f"column `b`, {msg}"):
            client.insert_arrow(table_name, pa.table({"k": [40, 41], "a": [0, 0], "b": b}))
    assert count(client, table_name) == 7


def test_insert_decimal256(client, table_name):
    client.command(f"CREATE TABLE {table_name} (k UInt8, d Decimal(76, 10), s Decimal(10, 2), "
                   "n Nullable(Decimal(40, 0))) ENGINE = Memory")
    big = Decimal("9" * 66 + "." + "9" * 10)
    client.insert(table_name, [(0, big, Decimal("1.5"), None), (1, -(10**65), 3, 10**39)],
                  column_names=["k", "d", "s", "n"])
    got = client.query(f"SELECT toString(d), toString(n) FROM {table_name} ORDER BY k").result_rows
    assert got == [(str(big), None), (f"-{10**65}", str(10**39))]
    for bad, msg in [(Decimal("1.00000000001"), "more than 10 decimal places"),
                     (10**66, "out of range"), (1.5, "expected Decimal or int")]:
        with pytest.raises(chconn.UsageError, match=f"column `d`, row 0: .*{msg}"):
            client.insert(table_name, [(5, bad, 0, None)], column_names=["k", "d", "s", "n"])
    pa = pytest.importorskip("pyarrow")
    client.insert_arrow(table_name, pa.table({
        "k": [2], "d": pa.array([Decimal("-1.25")], pa.decimal256(50, 2)),
        "s": pa.array([Decimal("2.50")], pa.decimal256(60, 30)),
        "n": pa.array([Decimal(7)], pa.decimal128(5, 0))}))
    client.insert_arrow(table_name, client.query_arrow(
        f"SELECT k + 10 k, d, s, n FROM (SELECT * FROM {table_name} WHERE k < 3)"))
    got = client.query(f"SELECT k, toString(d), toString(s), toString(n) FROM {table_name} "
                       "ORDER BY k").result_rows
    assert got[2] == (2, "-1.25", "2.5", "7")
    assert [r[1:] for r in got[3:]] == [r[1:] for r in got[:3]]
    with pytest.raises(chconn.UsageError, match="column `s`, row 0: .*out of range"):
        client.insert_arrow(table_name, pa.table({
            "k": [9], "d": pa.array([Decimal(0)], pa.decimal128(1, 0)),
            "s": pa.array([Decimal(10**10)], pa.decimal256(70, 0)),
            "n": [None]}))
    assert count(client, table_name) == 6


def test_insert_bfloat16(tclient, table_name, need):
    need(24, 11, "BFloat16")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, b BFloat16, n Nullable(BFloat16)) "
                    "ENGINE = Memory")
    tclient.insert(table_name, [(0, 1.5, None), (1, -2.0, 0.0078125), (2, float("inf"), -0.0)],
                   column_names=["k", "b", "n"])
    got = tclient.query(f"SELECT toString(b), toString(n) FROM {table_name} ORDER BY k").result_rows
    assert got == [("1.5", None), ("-2", "0.0078125"), ("inf", "-0")]
    with pytest.raises(chconn.UsageError, match="column `b`, row 0: 1e300 is out of range"):
        tclient.insert(table_name, [(9, 1e300, None)], column_names=["k", "b", "n"])
    pa = pytest.importorskip("pyarrow")
    tclient.insert_arrow(table_name, pa.table({"k": [3, 4], "b": pa.array([0.25, 8], pa.float32()),
                                               "n": pa.array([None, 3.0], pa.float64())}))
    tclient.insert_arrow(table_name, tclient.query_arrow(f"SELECT k + 10 k, b, n FROM {table_name}"))
    assert tclient.command(f"SELECT count() FROM {table_name} WHERE k >= 10") == 5
    assert tclient.command(f"SELECT groupArray(toString(b)) FROM (SELECT b FROM {table_name} "
                           "WHERE k IN (3, 4) ORDER BY k)") == ["0.25", "8"]


def test_insert_time_and_time64(tclient, table_name, need):
    need(25, 6, "Time and Time64")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, t Time, t3 Time64(3), t9 Time64(9), "
                    "n Nullable(Time)) ENGINE = Memory")
    td = timedelta
    tclient.insert(table_name, [
        (0, td(hours=-25, seconds=-1), td(milliseconds=-1500), td(microseconds=1), None),
        (1, td(hours=999, minutes=59, seconds=59), 5, -7, 61),
    ], column_names=["k", "t", "t3", "t9", "n"])
    got = tclient.query(f"SELECT toString(t), toString(t3), toString(t9), toString(n) "
                        f"FROM {table_name} ORDER BY k").result_rows
    assert got == [("-25:00:01", "-00:00:01.500", "00:00:00.000001000", None),
                   ("999:59:59", "00:00:00.005", "-00:00:00.000000007", "00:01:01")]
    for col, bad in [("t", td(hours=1000)), ("t3", td(hours=-1000)), ("t9", "1"), ("n", 1.5)]:
        row = {"k": 9, "t": 0, "t3": 0, "t9": 0, "n": None, col: bad}
        with pytest.raises(chconn.UsageError, match=f"column `{col}`, row 0"):
            tclient.insert(table_name, [row])
    pa = pytest.importorskip("pyarrow")
    tclient.insert_arrow(table_name, pa.table({
        "k": [2], "t": pa.array([-3_600_000], pa.duration("ms")),
        "t3": pa.array([1_234_000], pa.duration("us")),
        "t9": pa.array([5], pa.time64("ns")), "n": pa.array([None], pa.duration("s"))}))
    tclient.insert_arrow(table_name, tclient.query_arrow(
        f"SELECT k + 10 k, t, t3, t9, n FROM {table_name}"))
    got = tclient.query(f"SELECT toString(t), toString(t3), toString(t9) FROM {table_name} "
                        "WHERE k IN (2, 12)").result_rows
    assert got == [("-01:00:00", "00:00:01.234", "00:00:00.000000005")] * 2
    with pytest.raises(chconn.UsageError, match="column `t`, row 0: .*out of range"):
        tclient.insert_arrow(table_name, pa.table({
            "k": [9], "t": pa.array([3600 * 1000], pa.duration("s")), "t3": pa.array([0], pa.duration("s")),
            "t9": pa.array([0], pa.duration("s")), "n": pa.array([None], pa.duration("s"))}))
    assert tclient.command(f"SELECT count() FROM {table_name}") == 6


def test_insert_interval(client, table_name):
    client.command(f"CREATE TABLE {table_name} (k UInt8, d IntervalDay, s IntervalSecond) "
                   "ENGINE = Memory")
    client.insert(table_name, [(0, -3, 2**62)], column_names=["k", "d", "s"])
    pa = pytest.importorskip("pyarrow")
    client.insert_arrow(table_name, pa.table({"k": [1], "d": pa.array([7], pa.int8()), "s": [0]}))
    got = client.query(f"SELECT toString(d), toString(s) FROM {table_name} ORDER BY k").result_rows
    assert got == [("-3", str(2**62)), ("7", "0")]
    with pytest.raises(chconn.UsageError, match="column `s`, row 0"):
        client.insert(table_name, [(2, 0, 2**63)], column_names=["k", "d", "s"])


def test_insert_geo_types(client, table_name):
    client.command(f"CREATE TABLE {table_name} (k UInt8, p Point, r Ring, pg Polygon, "
                   "mp MultiPolygon) ENGINE = Memory")
    client.insert(table_name, [(0, (1.5, -2), [(0, 0), (1, 1)], [[(0, 0), (1, 0), (0, 1)]], [])],
                  column_names=["k", "p", "r", "pg", "mp"])
    pa = pytest.importorskip("pyarrow")
    client.insert_arrow(table_name, client.query_arrow(
        f"SELECT k + 1 k, p, r, pg, [pg] mp FROM {table_name}"))
    got = client.query(f"SELECT toString(p), toString(r), toString(pg), toString(mp) "
                       f"FROM {table_name} ORDER BY k").result_rows
    assert got == [("(1.5,-2)", "[(0,0),(1,1)]", "[[(0,0),(1,0),(0,1)]]", "[]"),
                   ("(1.5,-2)", "[(0,0),(1,1)]", "[[(0,0),(1,0),(0,1)]]",
                    "[[[(0,0),(1,0),(0,1)]]]")]
    with pytest.raises(chconn.UsageError, match="column `p`, row 0: 3 values for Tuple"):
        client.insert(table_name, [(9, (1, 2, 3), [], [], [])], column_names=["k", "p", "r", "pg", "mp"])
    assert count(client, table_name) == 2
    assert pa is not None


def test_insert_simple_aggregate_function(client, table_name):
    client.command(f"CREATE TABLE {table_name} (k UInt8, s SimpleAggregateFunction(sum, UInt64), "
                   "n SimpleAggregateFunction(anyLast, Nullable(String))) "
                   "ENGINE = AggregatingMergeTree ORDER BY k")
    client.insert(table_name, [(1, 2, None), (1, 3, "x")], column_names=["k", "s", "n"])
    pa = pytest.importorskip("pyarrow")
    client.insert_arrow(table_name, pa.table({"k": [1], "s": pa.array([5], pa.uint64()),
                                              "n": ["y"]}))
    assert client.query(f"SELECT k, sum(s) FROM {table_name} GROUP BY k").result_rows == [(1, 10)]
    with pytest.raises(chconn.UsageError, match="column `s`, row 0: -1 is out of range for UInt64"):
        client.insert(table_name, [(1, -1, None)], column_names=["k", "s", "n"])


def test_dataframes_round_trip_the_new_scalars(tclient, table_name, need):
    pd = pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, a Int128, b UInt256, i IntervalDay, "
                    "p Point) ENGINE = Memory")
    tclient.insert(table_name, [(0, I128[0], U256[1], 3, (1, 2))],
                   column_names=["k", "a", "b", "i", "p"])
    df = tclient.query_df(f"SELECT k + 1 k, a, b, i, p FROM {table_name}")
    assert isinstance(df, pd.DataFrame)
    tclient.insert_df(table_name, df)
    tclient.insert_df(table_name, tclient.query_polars(f"SELECT k + 2 k, a, b, i, p FROM (SELECT * FROM {table_name} WHERE k = 0)"))
    assert isinstance(tclient.query_polars("SELECT 1"), pl.DataFrame)
    got = tclient.query(f"SELECT k, toString(a), toString(b), i, p FROM {table_name} ORDER BY k").result_rows
    assert got == [(k, str(I128[0]), str(U256[1]), 3, (1.0, 2.0)) for k in range(3)]
