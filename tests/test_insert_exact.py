"""Values are stored exactly as given, or refused with an error naming the
column and row: checked against the server's own view of what it holds."""

import ipaddress
from collections import UserDict
from datetime import UTC, date, datetime, timedelta, tzinfo
from decimal import Decimal
from types import MappingProxyType

import pytest

import chconn


def stored(c, table, expr="v"):
    return [r[0] for r in c.query(f"SELECT {expr} FROM {table} ORDER BY k").result_rows]


@pytest.mark.parametrize("v", [{"a": 1, "b": "x"}, {"b": "x", "a": 1}])
def test_a_named_tuple_takes_a_dict_by_name(client, table_name, v):
    client.command(f"CREATE TABLE {table_name} (k UInt8, v Tuple(a UInt8, b String)) "
                   "ENGINE = Memory")
    client.insert(table_name, [(0, v)], column_names=["k", "v"])
    assert stored(client, table_name, "toString(v)") == ["(1,'x')"]


@pytest.mark.parametrize("ty, v, msg", [
    ("Tuple(a UInt8, b String)", {"a": 1}, "lacks b"),
    ("Tuple(a UInt8, b String)", {"a": 1, "b": "x", "c": 2}, "has no element 'c'"),
    ("Tuple(UInt8, UInt8)", {3: 1, 4: 2}, "dict for a Tuple without names"),
    ("Tuple(UInt8, UInt8)", {3, 4}, "a set"),
    ("Tuple(UInt8, UInt8)", frozenset({3, 4}), "a set"),
    ("Array(UInt8)", {3, 4}, "a set"),
    ("Array(UInt8)", {3: 1}, "expected a sequence"),
    ("Tuple(a String, b String)", UserDict(a="x", b="y"), "expected tuple, got collections.UserDict"),
    ("Array(String)", MappingProxyType({"a": 1}), "expected a sequence, got mappingproxy"),
])
def test_unordered_values_are_refused_where_order_matters(client, table_name, ty, v, msg):
    client.command(f"CREATE TABLE {table_name} (k UInt8, v {ty}) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=f"column `v`, row 0: .*{msg}"):
        client.insert(table_name, [(0, v)], column_names=["k", "v"])



@pytest.mark.parametrize("ty, v, msg", [
    ("Time", timedelta(days=999_999_999), "out of range"),
    ("Time", -2**63, "out of range"),
    ("Time", 2**63 - 1, "out of range"),
    ("Time", timedelta(seconds=1, microseconds=500), "fraction"),
    ("Time64(9)", timedelta(days=999_999_999), "out of range"),
    ("Time64(9)", timedelta(days=-999_999_999), "out of range"),
    ("Time64(3)", -2**63, "out of range"),
    ("Time64(3)", 3_600_000_000, "out of range"),
    ("Time64(3)", timedelta(microseconds=1500), "fraction"),
    ("Time64(0)", timedelta(milliseconds=1), "fraction"),
])
def test_time_out_of_range_or_finer_is_refused(tclient, table_name, need, ty, v, msg):
    need(25, 6, "Time")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v {ty}) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=f"column `v`, row 0: .*{msg}"):
        tclient.insert(table_name, [(0, v)], column_names=["k", "v"])


@pytest.mark.parametrize("ty, v, text", [
    ("Time", timedelta(hours=999, minutes=59, seconds=59), "999:59:59"),
    ("Time", -3_599_999, "-999:59:59"),
    ("Time64(3)", 3_599_999_999, "999:59:59.999"),
    ("Time64(3)", -3_599_999_999, "-999:59:59.999"),
    ("Time64(3)", timedelta(hours=-1, milliseconds=1), "-00:59:59.999"),
    ("Time64(9)", timedelta(hours=999, minutes=59, seconds=59, microseconds=999_999),
     "999:59:59.999999000"),
])
def test_time_at_its_bounds_is_stored(tclient, table_name, need, ty, v, text):
    need(25, 6, "Time")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v {ty}) ENGINE = Memory")
    tclient.insert(table_name, [(0, v)], column_names=["k", "v"])
    assert stored(tclient, table_name, "toString(v)") == [text]


def test_arrow_time_finer_than_the_column_is_refused(tclient, table_name, need):
    need(25, 6, "Time")
    pa = pytest.importorskip("pyarrow")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v Time64(3), w Time) ENGINE = Memory")
    ok = pa.table({"k": [0], "v": pa.array([1_500_000], pa.duration("us")),
                   "w": pa.array([2000], pa.duration("ms"))})
    tclient.insert_arrow(table_name, ok)
    assert stored(tclient, table_name, "(toString(v), toString(w))") == [("00:00:01.500", "00:00:02")]
    for v, w in [([1_500_001], [0]), ([0], [2001])]:
        bad = pa.table({"k": [1], "v": pa.array(v, pa.duration("us")),
                        "w": pa.array(w, pa.duration("ms"))})
        with pytest.raises(chconn.UsageError, match="row 0: .*fraction"):
            tclient.insert_arrow(table_name, bad)


@pytest.mark.parametrize("ty, v, show, text", [
    ("JSON(a LowCardinality(FixedString(2)))", {"a": "ab"}, "toString(v.a)", "ab"),
    ("JSON(a LowCardinality(Nullable(FixedString(2))))", {"a": None}, "toString(v.a)", None),
    ("Variant(LowCardinality(FixedString(2)), UInt64)", b"ab", "toString(v)", "ab"),
])
def test_low_cardinality_of_other_types_in_json_and_variant(tclient, table_name, ty, v, show,
                                                            text):
    pa = pytest.importorskip("pyarrow")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v {ty}) ENGINE = Memory",
                    settings={"allow_suspicious_low_cardinality_types": 1,
                              "allow_suspicious_variant_types": 1})
    tclient.insert(table_name, [(0, v), (1, v)], column_names=["k", "v"])
    assert stored(tclient, table_name, show) == [text, text]
    if isinstance(v, bytes):
        arrow = pa.table({"k": [2, 3], "v": pa.array([v, v], pa.binary())})
    else:
        arrow = tclient.query_arrow(f"SELECT k + 2 k, v FROM {table_name}")
    tclient.insert_arrow(table_name, arrow)
    assert stored(tclient, table_name, show) == [text] * 4


@pytest.mark.parametrize("row, msg", [
    ({16, 1}, "a set"), (frozenset({16, 1}), "a set"),
    (UserDict(a="x", b="y"), "UserDict"), (MappingProxyType({"a": 1, "b": 2}), "mappingproxy"),
])
def test_unordered_rows_and_columns_are_refused(client, table_name, row, msg):
    client.command(f"CREATE TABLE {table_name} (a String, b String) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=f"row 0: expected a tuple, .*{msg}"):
        client.insert(table_name, [row], column_names=["b", "a"])
    with pytest.raises(chconn.UsageError, match=f"column `a`: expected a sequence, .*{msg}"):
        client.insert(table_name, {"a": row, "b": ["x", "y"]})
    with pytest.raises(chconn.UsageError, match="expected rows or a dict of columns"):
        client.insert(table_name, UserDict({(1, 2): 3}), column_names=["a", "b"])
    with pytest.raises(chconn.UsageError, match="column `a`: expected a sequence, got dict"):
        client.insert(table_name, {"a": {"k": 1}, "b": ["x"]})


@pytest.mark.parametrize("ty, ok, bad", [
    ("Float64", [2**53, -2**53, 2**53 + 2, 2**100, 2**63, 0, True], [2**53 + 1, -2**53 - 1, 2**63 - 1, 2**1100]),
    ("Float32", [2**24, -2**24, 2**24 + 2, 2**100], [2**24 + 1, 2**128]),
    ("Nullable(Float64)", [2**53], [2**53 + 1]),
])
def test_an_int_a_float_cannot_hold_is_refused(tclient, table_name, ty, ok, bad):
    np = pytest.importorskip("numpy")
    wraps = [(ty, lambda x: x), (f"Array({ty})", lambda x: [x]), (f"Map(String, {ty})", lambda x: {"a": x}),
             (f"JSON(a {ty})", lambda x: {"a": x})]
    for t, wrap in wraps:
        tclient.command(f"CREATE OR REPLACE TABLE {table_name} (k UInt8, v {t}) ENGINE = Memory")
        tclient.insert(table_name, [(i, wrap(x)) for i, x in enumerate(ok)], column_names=["k", "v"])
        assert stored(tclient, table_name) == [wrap(x) for x in ok]
        for x in bad:
            with pytest.raises(chconn.UsageError, match=f"row 0: .*cannot hold {x} exactly"):
                tclient.insert(table_name, [(0, wrap(x))], column_names=["k", "v"])
    client = tclient
    client.command(f"CREATE OR REPLACE TABLE {table_name} (k UInt8, v {ty}) ENGINE = Memory")
    for x in bad:
        if x < 2**63:
            with pytest.raises(chconn.UsageError, match=f"row 0: .*cannot hold {x} exactly"):
                client.insert(table_name, {"k": [0], "v": np.array([x], dtype=np.int64)})


def test_a_number_that_is_no_int_is_rounded_into_a_float(client, table_name):
    client.command(f"CREATE TABLE {table_name} (k UInt8, v Float64, w Float32) ENGINE = Memory")
    client.insert(table_name, [(0, Decimal("0.1"), 0.1)], column_names=["k", "v", "w"])
    assert stored(client, table_name, "(v, w = toFloat32(0.1))") == [(0.1, True)]


@pytest.mark.parametrize("ty, ns, text", [
    ("Time64(9)", 1500, "00:00:00.000001500"),
    ("Time64(9)", -1, "-00:00:00.000000001"),
    ("Time64(7)", 1500, "00:00:00.0000015"),
    ("Time64(7)", 1550, None),
    ("Time64(6)", 1500, None),
    ("Time64(6)", 2000, "00:00:00.000002"),
    ("Time", 1, None),
    ("Variant(Time64(9), String)", 1500, "00:00:00.000001500"),
    ("Variant(Time64(6), String)", 1500, None),
])
def test_a_pandas_timedelta_keeps_its_nanoseconds(tclient, table_name, need, ty, ns, text):
    need(25, 6, "Time")
    pd = pytest.importorskip("pandas")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v {ty}) ENGINE = Memory")
    row = [(0, pd.Timedelta(ns, unit="ns"))]
    if text is None:
        with pytest.raises(chconn.UsageError, match="column `v`, row 0"):
            tclient.insert(table_name, row, column_names=["k", "v"])
    else:
        tclient.insert(table_name, row, column_names=["k", "v"])
        assert stored(tclient, table_name, "toString(v)") == [text]


@pytest.mark.parametrize("ty, v", [
    ("IPv6", ipaddress.IPv6Address("fe80::1%eth0")),
    ("IPv6", "fe80::1%eth0"),
    ("Variant(IPv6, String)", ipaddress.IPv6Address("fe80::1%eth0")),
    ("Dynamic", ipaddress.IPv6Address("fe80::1%eth0")),
    ("JSON", {"a": ipaddress.IPv6Address("fe80::1%eth0")}),
])
def test_an_ipv6_scope_is_refused(tclient, table_name, ty, v):
    tclient.command(f"CREATE TABLE {table_name} (v {ty}) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="column `v`, row 0: .*fe80::1%eth0"):
        tclient.insert(table_name, [{"v": v}])


def test_a_zone_without_an_offset_is_naive(tclient, table_name, monkeypatch):
    import time

    class NoOffset(tzinfo):
        def utcoffset(self, dt):
            return None

    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    try:
        t = datetime(2020, 1, 2, 3, 4, 5, tzinfo=NoOffset())
        tclient.command(f"CREATE TABLE {table_name} (k UInt8, d Date, d32 Date32, t DateTime('UTC'), "
                        "t6 DateTime64(6, 'UTC'), y Dynamic) ENGINE = Memory")
        tclient.insert(table_name, [(0, t, t, t, t, t)], column_names=["k", "d", "d32", "t", "t6", "y"])
        naive = t.replace(tzinfo=None)
        assert stored(tclient, table_name, "(d, d32, toString(t), toString(t6), toString(y::DateTime64(6, 'UTC')))") \
            == [(date(2020, 1, 2), date(2020, 1, 2), str(naive), f"{naive}.000000", f"{naive}.000000")]
    finally:
        monkeypatch.undo()
        time.tzset()


def test_dates_outside_the_server_s_range_are_stored(tclient, table_name):
    """Before 26.7 SQL shows them as the nearest date it has; the stored days
    and ticks are right, and read back as the date given."""
    pa = pytest.importorskip("pyarrow")
    days = [date(1, 1, 1), date(1899, 12, 31), date(2300, 1, 1), date(9999, 12, 31)]
    rows = [(d, datetime(d.year, d.month, d.day, tzinfo=UTC)) for d in days]
    tclient.command(f"CREATE TABLE {table_name} (d Date32, t DateTime64(3, 'UTC')) "
                    "ENGINE = MergeTree ORDER BY d")
    tclient.insert(table_name, rows, column_names=["d", "t"])
    q = f"SELECT * FROM {table_name} ORDER BY d"
    assert tclient.query(q).result_rows == rows
    raw = tclient.query(f"SELECT toInt32(d), toUnixTimestamp64Milli(t) FROM {table_name} ORDER BY d")
    epoch = date(1970, 1, 1)
    assert raw.result_rows == [((d - epoch).days, (d - epoch).days * 86_400_000) for d in days]
    tclient.command(f"TRUNCATE TABLE {table_name}")
    tclient.insert_arrow(table_name, pa.table({"d": days, "t": [t for _, t in rows]}))
    assert tclient.query(q).result_rows == rows


@pytest.mark.parametrize("ty", ["Float64", "Float32", "BFloat16", "Nullable(Float64)"])
def test_a_finite_number_past_a_float_is_refused(tclient, table_name, ty):
    np = pytest.importorskip("numpy")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v {ty}, a Array({ty})) ENGINE = Memory")
    bad = [Decimal("1e400"), Decimal("-1e400")]
    if np.finfo(np.longdouble).max > np.finfo(np.float64).max:
        bad += [np.longdouble("1e400"), np.longdouble("-1e400")]
    for x in bad:
        for row in [(0, x, []), (0, 0.0, [x])]:
            with pytest.raises(chconn.UsageError, match="row 0: .*out of range"):
                tclient.insert(table_name, [row], column_names=["k", "v", "a"])
    inf = float("inf")
    ok = [Decimal("inf"), np.longdouble("inf"), inf, np.float32(inf)]
    tclient.insert(table_name, [(i, x, [-x]) for i, x in enumerate(ok)], column_names=["k", "v", "a"])
    assert stored(tclient, table_name, "(v, a)") == [(inf, [-inf])] * len(ok)


def test_a_float32_is_rounded_once(client, table_name):
    """A value next to the middle of two Float32, whose double is that middle."""
    np = pytest.importorskip("numpy")
    up = 1 + 2**-23
    cases = [(Decimal("1.00000005960464477539062500000001"), up),
             (Decimal("1.00000005960464477539062499999999"), 1.0),
             (Decimal("1.000000059604644775390625"), 1.0),
             (Decimal("-1.00000005960464477539062500000001"), -up),
             # Below the middle of the first two above 1, whose even one is the upper.
             (Decimal("1.00000017881393432617187499999999"), up),
             (Decimal("340282356779733661637539395458142568447.9"), float(np.finfo(np.float32).max))]
    if np.finfo(np.longdouble).nmant > 52:
        one = np.longdouble(1)
        cases.append((np.nextafter(one + np.longdouble(2)**-24, np.longdouble(2)), up))
    client.command(f"CREATE TABLE {table_name} (k UInt8, v Float32) ENGINE = Memory")
    client.insert(table_name, [(i, x) for i, (x, _) in enumerate(cases)], column_names=["k", "v"])
    assert stored(client, table_name) == [want for _, want in cases]
    with pytest.raises(chconn.UsageError, match="out of range"):
        client.insert(table_name, [(0, Decimal("340282356779733661637539395458142568448"))],
                      column_names=["k", "v"])


@pytest.mark.parametrize("ty, n", [("Int128", 16), ("UInt128", 16), ("Int256", 32), ("UInt256", 32)])
def test_a_dictionary_of_binary_is_read_as_the_plain_array(tclient, table_name, ty, n):
    pa = pytest.importorskip("pyarrow")
    a = pa.array([b"0" * (n - 2) + b"12", None, b"\xff" * n], pa.binary(n))
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v Nullable({ty}), w Variant({ty}, Bool)) "
                    "ENGINE = Memory")
    for k, x in [(0, a), (10, a.dictionary_encode())]:
        tclient.insert_arrow(table_name, pa.table({"k": [k, k + 1, k + 2], "v": x, "w": x}))
    got = stored(tclient, table_name, "(v, w)")
    first = int.from_bytes(b"0" * (n - 2) + b"12", "little")
    last = -1 if ty.startswith("I") else 2**(8 * n) - 1
    assert got == [(x, x) for x in (first, None, last)] * 2
    wrong = pa.array([b"12"], pa.binary(2)).dictionary_encode()
    with pytest.raises(chconn.UsageError, match="column `v`"):
        tclient.insert_arrow(table_name, pa.table({"k": [0], "v": wrong}))
