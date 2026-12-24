"""A value goes to the Variant member that holds it exactly, or is refused:
checked with the server's own view (variantType, toString)."""

import ipaddress
import math
import random
import re
import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

import chconn


def text(col):
    return f"if(isNull({col}), 'NULL', toString({col}))"


def one(c, table, ty, v):
    """The member and the server's text of `v` inserted into Variant `ty`."""
    c.command(f"DROP TABLE IF EXISTS {table}")
    c.command(f"CREATE TABLE {table} (v {ty}) ENGINE = Memory")
    c.insert(table, [(v,)], column_names=["v"])
    return c.query(f"SELECT variantType(v), {text('v')} FROM {table}").first_row


@pytest.mark.parametrize("ty, v, member", [
    ("Variant(Array(Bool), Array(UInt8))", [1, 0], "Array(UInt8)"),
    ("Variant(Array(Bool), Array(UInt8))", [True, False], "Array(Bool)"),
    ("Variant(Array(Float64), Array(Int64))", [2**53 + 1], "Array(Int64)"),
    ("Variant(Array(Date), Array(DateTime64(6, 'UTC')))", [datetime(2020, 1, 2, 3, 4, 5)],
     "Array(DateTime64(6, 'UTC'))"),
    ("Variant(Array(FixedString(5)), Array(String))", ["ab"], "Array(String)"),
    ("Variant(Array(FixedString(2)), Array(String))", ["ab"], "Array(String)"),
    ("Variant(Array(FixedString(2)), Array(UInt8))", ["ab"], "Array(FixedString(2))"),
    ("Variant(DateTime64(3, 'UTC'), DateTime64(6, 'UTC'))", datetime(2020, 1, 2, 3, 4, 5, 123456),
     "DateTime64(6, 'UTC')"),
    ("Variant(DateTime64(3, 'UTC'), DateTime64(6, 'UTC'))", datetime(2020, 1, 2, 3, 4, 5, 123000),
     "DateTime64(6, 'UTC')"),
    ("Variant(DateTime('UTC'), Date)", datetime(2020, 1, 2, 3, 4, 5), "DateTime('UTC')"),
    ("Variant(Float32, String)", 16777217, None),
    ("Variant(Float32, Int8)", 16777216, "Float32"),
    ("Variant(Float32, Float64)", 0.1, "Float64"),
    ("Variant(Float32, Float64)", 0.5, "Float64"),
    ("Variant(Float32, String)", 0.1, None),
    ("Variant(UInt8, Int8)", 200, "UInt8"),
    ("Variant(UInt8, Int8)", -1, "Int8"),
    ("Variant(UInt8, Int16)", 1, "UInt8"),
    ("Variant(Bool, UInt8)", True, "Bool"),
    ("Variant(Bool, UInt8)", 1, "UInt8"),
    ("Variant(Bool, String)", 1, "Bool"),
    ("Variant(Bool, String)", 2, None),
    ("Variant(UInt8, String)", True, "UInt8"),
    ("Variant(Enum8('a' = 1), String)", "a", "Enum8('a' = 1)"),
    ("Variant(Enum8('a' = 1), String)", "b", "String"),
    ("Variant(UUID, String)", str(uuid.UUID(int=1)), "String"),
    ("Variant(UUID, String)", uuid.UUID(int=1), "UUID"),
    ("Variant(IPv4, String)", "1.2.3.4", "String"),
    ("Variant(IPv4, IPv6)", ipaddress.IPv4Address("1.2.3.4"), "IPv4"),
    ("Variant(IPv6, UInt8)", "::1", None),
    ("Variant(FixedString(5), UUID)", "ab", None),
    ("Variant(IntervalDay, String)", 5, "IntervalDay"),
    ("Variant(BFloat16, String)", 5, "BFloat16"),
    ("Variant(BFloat16, String)", 257, None),
    ("Variant(BFloat16, String)", 1.5, "BFloat16"),
    ("Variant(BFloat16, String)", 1.1, None),
    ("Variant(Decimal(9, 2), String)", Decimal("1.25"), "Decimal(9, 2)"),
    ("Variant(Decimal(9, 2), String)", Decimal("1.255"), None),
    ("Variant(Decimal(9, 2), Decimal(18, 4))", Decimal("1.255"), "Decimal(18, 4)"),
    ("Variant(Decimal(76, 76), String)", Decimal("1e-76"), "Decimal(76, 76)"),
    ("Variant(Time, Time64(3))", timedelta(seconds=1), "Time64(3)"),
    ("Variant(Time, String)", timedelta(seconds=1, milliseconds=1), None),
    ("Variant(Tuple(a UInt8, b String), String)", {"b": "x", "a": 1}, "Tuple(a UInt8, b String)"),
    ("Variant(Tuple(UInt8, String), String)", (1, "x"), "Tuple(UInt8, String)"),
    ("Variant(Tuple(UInt8, UInt8), Tuple(UInt16, UInt8))", (300, 1), "Tuple(UInt16, UInt8)"),
    ("Variant(Map(String, UInt8), Map(String, UInt16))", {"a": 300}, "Map(String, UInt16)"),
    ("Variant(Array(UInt8), String)", (x for x in [1, 2]), "Array(UInt8)"),
    ("Variant(Array(Nullable(Int64)), String)", [None, 1], "Array(Nullable(Int64))"),
    ("Variant(Array(Nullable(Int64)), Array(Nullable(String)))", ["a", None],
     "Array(Nullable(String))"),
    ("Variant(Array(Nullable(Bool)), Array(UInt8))", [False], "Array(Nullable(Bool))"),
    ("Variant(Array(Nullable(Int8)), Array(Int64))", [300], "Array(Int64)"),
    ("Variant(Array(Int64), String)", [None, 1], None),
    ("Variant(Array(LowCardinality(Nullable(String))), Int64)", ["a", None],
     "Array(LowCardinality(Nullable(String)))"),
    ("Variant(Map(String, Nullable(Int64)), String)", {"a": None}, "Map(String, Nullable(Int64))"),
    ("Variant(Tuple(a Nullable(Int64), b Int64), String)", (None, 1),
     "Tuple(a Nullable(Int64), b Int64)"),
    ("Variant(Tuple(a Nothing), String)", {"a": 1}, None),
    ("Variant(Float64, String)", 2**200, "Float64"),
    ("Variant(Float64, String)", -(2**200), "Float64"),
    ("Variant(Float64, String)", 2**200 + 1, None),
    ("Variant(Float64, String)", 2**127 - 1, None),
    ("Variant(Float64, String)", 10**400, None),
    ("Variant(Float32, String)", 2**127, "Float32"),
    ("Variant(Float32, String)", 2**128, None),
    ("Variant(BFloat16, String)", 2**127, "BFloat16"),
    ("Variant(Float64, UInt256)", 2**200, "UInt256"),
])
def test_the_member_that_holds_the_value_exactly(tclient, table_name, need, ty, v, member):
    if "BFloat16" in ty:
        need(24, 11, "BFloat16")
    if re.search(r"\bTime", ty):
        need(25, 6, "Time")
    if member is None:
        with pytest.raises(chconn.UsageError, match="column `v`, row 0: no member"):
            one(tclient, table_name, ty, v)
    else:
        assert one(tclient, table_name, ty, v)[0] == member


@pytest.mark.parametrize("ty, v, member", [
    ("Variant(Tuple(a Nothing), String)", (None,), "Tuple(a Nothing)"),
    ("Variant(Array(Nothing), String)", [None, None], "Array(Nothing)"),
])
def test_none_fits_nothing_in_a_member(tclient, table_name, ty, v, member):
    tclient.command(f"CREATE TABLE {table_name} (v {ty}) ENGINE = Memory")
    tclient.insert(table_name, [(v,)], column_names=["v"])
    pa = pytest.importorskip("pyarrow")
    arrow = {"a": None} if isinstance(v, tuple) else v
    tclient.insert_arrow(table_name, pa.table({"v": pa.array([arrow])}))
    # The server has no text of a Nothing.
    rows = tclient.query(f"SELECT variantType(v), v FROM {table_name}").result_rows
    assert rows == [(member, v)] * 2


def test_pandas_nanoseconds_go_to_datetime64_9(tclient, table_name):
    pd = pytest.importorskip("pandas")
    ts = pd.Timestamp("2020-01-02 03:04:05.123456789", tz="UTC")
    ty = "Variant(DateTime64(6, 'UTC'), DateTime64(9, 'UTC'))"
    assert one(tclient, table_name, ty, ts) == ("DateTime64(9, 'UTC')",
                                               "2020-01-02 03:04:05.123456789")
    with pytest.raises(chconn.UsageError, match="no member"):
        one(tclient, table_name, "Variant(DateTime64(6, 'UTC'), String)", ts)


@pytest.mark.parametrize("name", ["min", "max"])
@pytest.mark.parametrize("ty", ["DateTime64(9, 'UTC')", "Variant(DateTime64(9, 'UTC'), String)"])
def test_the_bounds_of_a_pandas_timestamp(tclient, table_name, ty, name):
    pd = pytest.importorskip("pandas")
    ts = getattr(pd.Timestamp, name)
    tclient.command(f"CREATE TABLE {table_name} (v {ty}) ENGINE = Memory")
    tclient.insert(table_name, [(ts,)], column_names=["v"])
    q = f"SELECT reinterpretAsInt64(CAST(v, 'DateTime64(9, \\'UTC\\')')) FROM {table_name}"
    assert tclient.command(q) == ts.value


# Random members and values: the server holds the value given, or the
# insert is refused.

MEMBERS = ["UInt8", "Int8", "UInt16", "Int32", "Int64", "UInt64", "Int128", "Float32",
           "Float64", "Decimal(9, 2)", "Decimal(38, 10)", "String", "FixedString(3)", "Bool",
           "Date", "Date32", "DateTime('UTC')", "DateTime64(3, 'UTC')", "DateTime64(6, 'UTC')",
           "UUID", "IPv4", "Array(UInt8)", "Array(Int64)", "Array(String)", "Array(Float32)",
           "Tuple(UInt8, String)", "Map(String, Int64)", "Enum8('a' = 1, 'b' = 2)"]


def value(rnd):
    k = rnd.randrange(14)
    if k == 0:
        return rnd.choice([0, 1, -1, 127, 128, 255, 256, -129, 2**31, 2**53 + 1, 2**63, 2**64,
                           -2**63, 16777217, 2**100])
    if k == 1:
        return rnd.choice([0.5, 0.1, -2.0, 1e300, 3.4e38, float("inf"), 16777216.0])
    if k == 2:
        return rnd.choice(["", "a", "ab", "abc", "abcd", "é", "b"])
    if k == 3:
        return rnd.choice([True, False])
    if k == 4:
        return rnd.choice([Decimal("1.25"), Decimal("1.255"), Decimal(-3), Decimal("1e20"),
                           Decimal("0.0000000001")])
    if k == 5:
        return rnd.choice([date(2020, 1, 2), date(1900, 1, 1), date(2200, 1, 1)])
    if k == 6:
        return rnd.choice([datetime(2020, 1, 2, 3, 4, 5, tzinfo=UTC),
                           datetime(2020, 1, 2, 3, 4, 5, 123000, tzinfo=UTC),
                           datetime(2020, 1, 2, 3, 4, 5, 123456, tzinfo=UTC),
                           datetime(1960, 1, 1, tzinfo=UTC)])
    if k == 7:
        return uuid.UUID(int=rnd.randrange(2**128))
    if k == 8:
        return ipaddress.IPv4Address(rnd.randrange(2**32))
    if k == 9:
        return [rnd.choice([1, 300, -1, 2**40]) for _ in range(rnd.randrange(3))]
    if k == 10:
        return [rnd.choice(["a", "b"]) for _ in range(rnd.randrange(1, 3))]
    if k == 11:
        return (rnd.choice([1, 300]), rnd.choice(["x", 1]))
    if k == 12:
        return {"k": rnd.choice([1, -1, 2**63])}
    return [rnd.choice([0.5, 0.1, 1.0])]


def server_value(c, table, k):
    """What the server holds in row `k`, as Python sees it."""
    return c.query(f"SELECT v FROM {table} WHERE k = {k}").first_row[0]


def same(given, held):
    if isinstance(given, float) and isinstance(held, float):
        return given == held or (math.isnan(given) and math.isnan(held))
    if isinstance(given, bool) or isinstance(held, bool):
        # A bool into an integer member, or 0 or 1 into Bool: the same number.
        return given == held and isinstance(given, int) and isinstance(held, int)
    if isinstance(given, (list, tuple)) and isinstance(held, (list, tuple)):
        return len(given) == len(held) and all(same(a, b) for a, b in zip(given, held))
    if isinstance(given, dict) and isinstance(held, dict):
        return given.keys() == held.keys() and all(same(given[x], held[x]) for x in given)
    if isinstance(given, str) and isinstance(held, bytes):
        return given.encode() == held
    if isinstance(given, Decimal) and isinstance(held, (Decimal, int, float)):
        return given == held
    return given == held


@pytest.mark.parametrize("seed", range(4))
def test_random_variants_hold_the_value_or_refuse(tclient, table_name, seed):
    rnd = random.Random(seed)
    for n in range(25):
        members = rnd.sample(MEMBERS, rnd.randrange(1, 5))
        ty = f"Variant({', '.join(members)})"
        tclient.command(f"DROP TABLE IF EXISTS {table_name}")
        tclient.command(f"CREATE TABLE {table_name} (k UInt8, v {ty}) ENGINE = Memory")
        for k in range(8):
            v = value(rnd)
            try:
                tclient.insert(table_name, [(k, v)], column_names=["k", "v"])
            except chconn.UsageError as e:
                assert "column `v`, row 0" in str(e), (ty, v, e)
                continue
            held = server_value(tclient, table_name, k)
            member = tclient.command(f"SELECT variantType(v) FROM {table_name} WHERE k = {k}")
            if member.startswith("Enum") and type(v) is int:
                # An int into an Enum is its value: compare the number.
                name = member.replace("\\", "\\\\").replace("'", "\\'")
                held = tclient.command(f"SELECT CAST(variantElement(v, '{name}') AS Int16) "
                                       f"FROM {table_name} WHERE k = {k}")
            assert same(v, held), (ty, v, held, member)


@pytest.mark.parametrize("ty, v, member", [
    ("Variant(Enum8('a' = 1), String)", "a", "Enum8('a' = 1)"),
    ("Variant(Enum8('a' = 1), String)", "b", "String"),
    ("Variant(FixedString(1), String)", "a", "String"),
    ("Variant(DateTime64(3, 'UTC'), DateTime64(6, 'UTC'), DateTime('UTC'))", datetime(2020, 1, 2, tzinfo=UTC),
     "DateTime64(6, 'UTC')"),
    ("Variant(Array(Int16), Array(Int8))", [1], "Array(Int8)"),
    ("Variant(Array(Int16), Array(Int8))", [1, 300], "Array(Int16)"),
    ("Variant(Array(Enum8('a' = 1)), Array(String))", ["a"], "Array(Enum8('a' = 1))"),
    ("Variant(Map(String, Int16), Map(String, Int8))", {"k": 1}, "Map(String, Int8)"),
    ("Variant(Tuple(a Int16), Tuple(a Int8))", {"a": 1}, "Tuple(a Int8)"),
    ("Variant(Tuple(b String, a Int8), Tuple(a Int16, b String))", {"a": 1, "b": "x"}, None),
    ("Variant(FixedString(1), LowCardinality(FixedString(1)))", "a", "FixedString(1)"),
    ("Variant(Decimal(20, 2), Decimal(9, 2))", Decimal("1.10"), "Decimal(9, 2)"),
    ("Variant(Decimal(20, 2), Decimal(9, 2))", Decimal("12345678.10"), "Decimal(20, 2)"),
    ("Variant(LowCardinality(String), String)", "a", "String"),
    ("Variant(Array(Nullable(Bool)), Array(UInt8))", [False], "Array(Nullable(Bool))"),
    ("Variant(Array(Nullable(Int64)), String)", [None, 1], "Array(Nullable(Int64))"),
])
def test_arrow_goes_to_the_member_rows_go_to(tclient, table_name, ty, v, member):
    pa = pytest.importorskip("pyarrow")
    rows = one(tclient, table_name, ty, v)[0]
    assert member in (None, rows)
    kind = pa.map_(pa.string(), pa.int64()) if "Map" in ty else None
    tclient.command(f"TRUNCATE TABLE {table_name}")
    tclient.insert_arrow(table_name, pa.table({"v": pa.array([v], kind)}))
    assert tclient.query(f"SELECT variantType(v) FROM {table_name}").first_row == (rows,)


@pytest.mark.parametrize("ty, v, kind, member", [
    ("Variant(Array(IPv4), Array(Array(IPv4)))", [200], "int64", None),
    ("Variant(Array(IPv4), Array(Array(IPv4)))", [[200]], "int64", None),
    ("Variant(Array(IPv4), String)", [200], "uint32", "Array(IPv4)"),
])
def test_an_arrow_number_is_no_address(tclient, table_name, ty, v, kind, member):
    """Only a uint32, the Arrow form of an IPv4, is one, at any depth."""
    pa = pytest.importorskip("pyarrow")
    kind = pa.list_(getattr(pa, kind)())
    if isinstance(v[0], list):
        kind = pa.list_(kind)
    tclient.command(f"CREATE TABLE {table_name} (v {ty}) ENGINE = Memory")
    data = pa.table({"v": pa.array([v], kind)})
    if member is None:
        with pytest.raises(chconn.UsageError, match="column `v`, row 0: no member"):
            tclient.insert_arrow(table_name, data)
    else:
        tclient.insert_arrow(table_name, data)
        assert tclient.query(f"SELECT variantType(v) FROM {table_name}").first_row == (member,)


@pytest.mark.parametrize("ty, v, member", [
    ("Variant(Array(IPv4), Array(UInt32))", [200], "Array(UInt32)"),
    ("Variant(Array(IPv4), Array(UInt64))", [200], "Array(UInt64)"),
    ("Variant(Array(IPv4), Array(Int8))", [100], "Array(Int8)"),
    ("Variant(Array(IPv4), Array(Int8))", [200], "Array(IPv4)"),
    ("Variant(Array(IPv4), Array(IntervalDay))", [200], "Array(IPv4)"),
    ("Variant(Array(Array(IPv4)), Array(Array(UInt32)))", [[200]], "Array(Array(UInt32))"),
    ("Variant(Map(String, IPv4), Map(String, UInt32))", {"a": 200}, "Map(String, UInt32)"),
    ("Variant(Tuple(a IPv4), Tuple(a UInt32))", {"a": 200}, "Tuple(a UInt32)"),
    ("Variant(IPv4, UInt32)", 200, "UInt32"),
    ("Variant(IPv4, UInt64)", 200, "IPv4"),
    ("Variant(IPv4, Int32)", 3_000_000_000, "IPv4"),
])
def test_an_arrow_uint32_is_a_number_before_an_address(tclient, table_name, ty, v, member):
    pa = pytest.importorskip("pyarrow")
    kind = pa.uint32()
    if "Array" in ty:
        kind = pa.list_(pa.list_(kind) if isinstance(v[0], list) else kind)
    elif "Map" in ty:
        kind = pa.map_(pa.string(), kind)
    elif "Tuple" in ty:
        kind = pa.struct([("a", kind)])
    tclient.command(f"CREATE TABLE {table_name} (v {ty}) ENGINE = Memory")
    tclient.insert_arrow(table_name, pa.table({"v": pa.array([v], kind)}))
    assert tclient.query(f"SELECT variantType(v) FROM {table_name}").first_row == (member,)
