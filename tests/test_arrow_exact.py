"""Arrow data is stored exactly, or the insert is refused: checked with the
server's own view (toString, variantType, dynamicType, toJSONString)."""

import uuid
from array import array
from decimal import Decimal

import pytest

import chconn

pa = pytest.importorskip("pyarrow")

U = uuid.UUID("00112233-4455-6677-8899-aabbccddeeff")


def put(c, table, ty, arr, show="toString(v)"):
    """`arr` inserted into a column `v` of type `ty`; the server's `show`."""
    c.command(f"DROP TABLE IF EXISTS {table}")
    c.command(f"CREATE TABLE {table} (k UInt32, v {ty}) ENGINE = Memory")
    c.insert_arrow(table, pa.table({"k": pa.array(range(len(arr)), pa.uint32()), "v": arr}))
    return c.query(f"SELECT {show} FROM {table} ORDER BY k").result_rows


V = "toString(v), variantType(v)"
NS = 1577836800123456789


@pytest.mark.parametrize("ty, arr, want", [
    ("Variant(Int128, UUID)", pa.array([U.bytes], pa.binary(16)), (str(U), "UUID")),
    ("Variant(String, UUID)", pa.array([U.bytes], pa.binary(16)), (str(U), "UUID")),
    ("Variant(IPv6, UInt128)", pa.array([U.bytes], pa.binary(16)),
     ("11:2233:4455:6677:8899:aabb:ccdd:eeff", "IPv6")),
    ("Variant(IPv4, UInt64)", pa.array([16909060], pa.uint32()), ("1.2.3.4", "IPv4")),
    ("Variant(IPv4, UInt32)", pa.array([16909060], pa.uint32()), ("16909060", "UInt32")),
    ("Variant(Array(Float32), Array(Float64))", pa.array([[0.1]]), ("[0.1]", "Array(Float64)")),
    ("Variant(Array(Float32), Array(Float64))", pa.array([[0.5]]), ("[0.5]", "Array(Float64)")),
    ("Variant(Array(FixedString(4)), Array(String))", pa.array([["ab"]]), ("['ab']", "Array(String)")),
    ("Variant(Array(BFloat16), Array(Float64))", pa.array([[0.1]]), ("[0.1]", "Array(Float64)")),
    ("Variant(DateTime64(3, 'UTC'), DateTime64(9, 'UTC'))", pa.array([NS], pa.timestamp("ns", "UTC")),
     ("2020-01-01 00:00:00.123456789", "DateTime64(9, 'UTC')")),
    ("Variant(DateTime('UTC'), DateTime64(3, 'UTC'))", pa.array([NS // 10**6], pa.timestamp("ms", "UTC")),
     ("2020-01-01 00:00:00.123", "DateTime64(3, 'UTC')")),
    ("Variant(Date, String)", pa.array([NS // 10**6 // 86_400_000 * 86_400_000], pa.date64()),
     ("2020-01-01", "Date")),
    ("Variant(Tuple(a Int64, b Int64), String)", pa.array([{"b": 1, "a": 2}]),
     ("(2,1)", "Tuple(a Int64, b Int64)")),
    ("Variant(Float64, String)", pa.array([5]), ("5", "Float64")),
    ("Variant(Decimal(9, 2), Float64)", pa.array([5]), ("5", "Decimal(9, 2)")),
    ("Variant(Decimal(9, 2), Float64)", pa.array([2**40]), ("1099511627776", "Float64")),
    ("Variant(Float32, Float64)", pa.array([2**24 + 1]), ("16777217", "Float64")),
    ("Variant(Float64, Int8)", pa.array([5]), ("5", "Int8")),
    ("Variant(Float64, IntervalDay)", pa.array([5]), ("5", "Float64")),
    ("Variant(Float64, IntervalDay)", pa.array([2**53 + 1]), (str(2**53 + 1), "IntervalDay")),
    ("Variant(Array(Float64), String)", pa.array([[1, 2]]), ("[1,2]", "Array(Float64)")),
    ("Variant(Int128, String)", pa.array([Decimal(5)], pa.decimal128(38, 0)), ("5", "Int128")),
    ("Variant(String, UInt256)", pa.array([Decimal("5.00")], pa.decimal256(50, 2)), ("5", "UInt256")),
    ("Variant(Int128, UInt128)", pa.array([Decimal(2**127)], pa.decimal256(50, 0)),
     (str(2**127), "UInt128")),
    ("Variant(Decimal(38, 0), Int128)", pa.array([Decimal(5)], pa.decimal128(38, 0)),
     ("5", "Decimal(38, 0)")),
    ("Variant(Decimal(9, 0), Int128)", pa.array([Decimal(10**12)], pa.decimal128(38, 0)),
     (str(10**12), "Int128")),
])
def test_arrow_variant_member_holds_the_value(tclient, table_name, need, ty, arr, want):
    if "BFloat16" in ty:
        need(24, 11, "BFloat16")
    assert put(tclient, table_name, ty, arr, V) == [want]


@pytest.mark.parametrize("ty, arr", [
    ("Variant(Float32, String)", pa.array([0.1])),
    ("Variant(BFloat16, Int64)", pa.array([0.1])),
    ("Variant(Float64, String)", pa.array([2**53 + 1])),
    ("Variant(Decimal(4, 2), String)", pa.array([100])),
    ("Variant(FixedString(4), UInt8)", pa.array(["ab"])),
    ("Variant(DateTime64(3, 'UTC'), String)", pa.array([NS], pa.timestamp("ns", "UTC"))),
    ("Variant(Date, String)", pa.array([NS // 10**6], pa.date64())),
    ("Variant(Int128, String)", pa.array([Decimal("5.5")], pa.decimal128(38, 1))),
    ("Variant(UInt128, String)", pa.array([Decimal(-5)], pa.decimal128(38, 0))),
])
def test_arrow_variant_refuses_what_no_member_holds(tclient, table_name, need, ty, arr):
    if "BFloat16" in ty:
        need(24, 11, "BFloat16")
    with pytest.raises(chconn.UsageError, match="column `v`, row 0: no member"):
        put(tclient, table_name, ty, arr)


def test_arrow_struct_fills_a_named_tuple_by_name(tclient, table_name):
    s = pa.array([{"b": "x", "a": 1}], pa.struct([("b", pa.string()), ("a", pa.int64())]))
    assert put(tclient, table_name, "Tuple(a Int64, b String)", s) == [("(1,'x')",)]
    # The same struct into a JSON path typed as a Tuple.
    j = pa.array([{"t": {"b": "x", "a": 1}}],
                 pa.struct([("t", pa.struct([("b", pa.string()), ("a", pa.int64())]))]))
    assert put(tclient, table_name, "JSON(t Tuple(a Int64, b String))", j,
               "toString(v.t.a), toString(v.t.b)") == [("1", "x")]
    # By position: fields named "1", "2" or "", or a Tuple without names.
    for names in (["1", "2"], ["", ""]):
        s = pa.StructArray.from_arrays([pa.array([1]), pa.array(["x"])], names)
        assert put(tclient, table_name, "Tuple(a Int64, b String)", s) == [("(1,'x')",)]
    s = pa.StructArray.from_arrays([pa.array([1]), pa.array(["x"])], ["b", "a"])
    assert put(tclient, table_name, "Tuple(Int64, String)", s) == [("(1,'x')",)]


@pytest.mark.parametrize("names, msg", [
    (["a", "c"], "lacks field `b`"),
    (["a", "a"], "field `a` twice"),
])
def test_arrow_struct_unlike_the_tuple_is_refused(tclient, table_name, names, msg):
    s = pa.StructArray.from_arrays([pa.array([1]), pa.array([2])], names)
    with pytest.raises(chconn.UsageError, match=f"column `v`.*{msg}"):
        put(tclient, table_name, "Tuple(a Int64, b Int64)", s)


def test_arrow_text_into_nullable_json(tclient, table_name, need):
    need(25, 3, "Nullable(JSON)")
    arr = pa.array(['{"a":1}', None, '{"b":"x"}'])
    assert put(tclient, table_name, "Nullable(JSON)", arr, "toJSONString(v), isNull(v)") == \
        [('{"a":1}', 0), (None, 1), ('{"b":"x"}', 0)]


def test_arrow_nulls_into_nothing(tclient, table_name):
    s = pa.StructArray.from_arrays([pa.nulls(2)], ["a"])
    assert put(tclient, table_name, "Tuple(a Nothing)", s, "1") == [(1,)] * 2
    assert tclient.query_arrow(f"SELECT v FROM {table_name}").column(0).to_pylist() == \
        [{"a": None}] * 2


def test_arrow_fixed_offset_timestamp_into_dynamic_is_utc(tclient, table_name):
    arr = pa.array([1577836800123456], pa.timestamp("us", "+02:00"))
    assert put(tclient, table_name, "Dynamic", arr, "toString(v), dynamicType(v)") == \
        [("2020-01-01 00:00:00.123456", "DateTime64(6, 'UTC')")]


def test_arrow_struct_with_an_empty_field_name_into_dynamic(tclient, table_name):
    arr = pa.StructArray.from_arrays([pa.array([1]), pa.array([2])], ["a", ""])
    with pytest.raises(chconn.UsageError, match="column `v`.*empty field name"):
        put(tclient, table_name, "Dynamic", arr)


@pytest.mark.parametrize("arr", [pa.array([[]]), pa.array([[]], pa.large_list(pa.null()))])
@pytest.mark.parametrize("ty", ["Array(Variant(UInt8, String))", "Array(JSON)", "Array(Dynamic)",
                                "Array(Array(JSON))", "Array(Tuple(UInt8, JSON))",
                                "Map(String, Array(JSON))"])
def test_an_empty_list_of_nulls_goes_to_any_array(tclient, table_name, ty, arr):
    """What pyarrow makes of `[[]]`: a list of the null type."""
    if ty.startswith("Map"):
        arr = pa.MapArray.from_arrays(pa.array([0, 1], pa.int32()), pa.array(["k"]), arr)
        assert put(tclient, table_name, ty, arr, "length(v['k'])") == [(0,)]
    else:
        assert put(tclient, table_name, ty, arr, "length(v)") == [(0,)]


def test_what_a_null_date64_slot_holds_does_not_matter(tclient, table_name):
    ms = 1577836800000
    values = pa.py_buffer(array("q", [ms, ms + 1]))
    dates = pa.Array.from_buffers(pa.date64(), 2, [pa.py_buffer(b"\x01"), values])
    for arr, ty in [
        (dates, "Variant(Date32, String)"),
        (pa.ListArray.from_arrays(pa.array([0, 2], pa.int32()), dates),
         "Variant(Array(Nullable(Date32)), String)"),
    ]:
        want = [("2020-01-01",), ("",)] if arr is dates else [("['2020-01-01',NULL]",)]
        # The text of a NULL depends on the server's version.
        show = "if(variantType(v) = 'None', '', toString(v))"
        assert put(tclient, table_name, ty, arr, show) == want


def test_variants_of_several_types_in_one_value_are_rendered_by_their_own_members(tclient):
    q = """SELECT arrayMap(x -> (CAST(x, 'Variant(String, UInt64)'),
                                CAST('s' || toString(x), 'Variant(Date, String, UInt8)')),
                          range(number + 1)) v, CAST(v, 'Dynamic') y
           FROM numbers(3)"""
    t = tclient.query_arrow(q)
    want = ["[" + ",".join(f'[{i},"s{i}"]' for i in range(n + 1)) + "]" for n in range(3)]
    assert t.column("y").to_pylist() == want
