"""Variant and Dynamic: read as plain values and as JSON text in Arrow,
inserted from rows and Arrow, checked on the server."""

import json
from datetime import date, datetime
from decimal import Decimal

import pytest

import chconn


def text(col):
    """The server's text of a value, NULL as `NULL` (versions differ)."""
    return f"if(isNull({col}), 'NULL', toString({col}))"

V = "Variant(Float64, String, Array(UInt16), Date, Tuple(a Int8, b String))"
VARIANT = " UNION ALL ".join(
    f"SELECT {k} k, CAST({x} AS {V}) v" for k, x in enumerate([
        "1.5", "'x'", "CAST([1, 2] AS Array(UInt16))", "toDate('2020-01-02')",
        "CAST((-1, 'q') AS Tuple(a Int8, b String))", "NULL"]))
VARIANT = f"SELECT v FROM ({VARIANT}) ORDER BY k"


def test_variant_rows_and_arrow(tclient):
    rows = [r[0] for r in tclient.query(VARIANT).result_rows]
    assert rows == [1.5, "x", [1, 2], date(2020, 1, 2), (-1, "q"), None]
    t = tclient.query_arrow(VARIANT)
    assert str(t.schema.field("v").type) == "large_string"
    assert t.column("v").to_pylist() == ["1.5", '"x"', "[1,2]", '"2020-01-02"', '{"a":-1,"b":"q"}',
                                         None]
    assert tclient.query_df(VARIANT)["v"][1] == '"x"'
    assert tclient.query_polars(VARIANT)["v"].null_count() == 1


def test_variant_nested(tclient):
    v = "Variant(UInt8, String)"
    q = f"""SELECT [CAST(toUInt8(1) AS {v}), CAST('a' AS {v}), NULL] a,
              map('k', CAST('v' AS {v})) m, CAST(NULL AS {v}) n"""
    assert tclient.query(q).first_row == ([1, "a", None], {"k": "v"}, None)
    assert tclient.query_arrow(q).to_pylist() == [{"a": ["1", '"a"', None], "m": [("k", '"v"')],
                                                   "n": None}]


DYNAMIC = ["1", "'x'", "[1.5, 2]", "toDateTime64('2020-01-02 03:04:05.5', 3, 'UTC')", "NULL",
           "map('a', 1)", "toDecimal64(1.5, 2)"]


@pytest.mark.parametrize("max_types", [None, 0, 1])
def test_dynamic_rows_and_arrow(tclient, table_name, max_types):
    ty = "Dynamic" if max_types is None else f"Dynamic(max_types={max_types})"
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, d {ty}) ENGINE = Memory")
    for k, d in enumerate(DYNAMIC):
        tclient.command(f"INSERT INTO {table_name} SELECT {k}, CAST({d} AS Dynamic)")
    rows = [r[0] for r in tclient.query(f"SELECT d FROM {table_name} ORDER BY k").result_rows]
    assert rows[:3] == [1, "x", [1.5, 2.0]] and rows[4:] == [None, {"a": 1}, Decimal("1.50")]
    a = tclient.query_arrow(f"SELECT d FROM {table_name} ORDER BY k").column("d").to_pylist()
    assert a[:3] + a[4:] == ["1", '"x"', "[1.5,2]", None, '{"a":1}', "1.5"]
    # 24.8 casts a DateTime64 to a Decimal(18, 3) in a Dynamic.
    if tclient.command(f"SELECT dynamicType(d) FROM {table_name} WHERE k = 3") == "Decimal(18, 3)":
        assert (rows[3], a[3]) == (Decimal("1577934245.500"), "1577934245.5")
    else:
        assert rows[3].replace(tzinfo=None) == datetime(2020, 1, 2, 3, 4, 5, 500000)
        assert a[3] == '"2020-01-02T03:04:05.500Z"'


def test_dynamic_types_match_the_server_text(tclient):
    q = """SELECT d, toJSONString(map('v', d)) s FROM (SELECT arrayJoin([
        toInt128(-3)::Dynamic, 0.25::Dynamic, 'q"'::Dynamic, [[1], []]::Dynamic,
        toUUID('00000000-0000-0000-0000-000000000001')::Dynamic, (1, 'a')::Dynamic]) d)"""
    t = tclient.query_arrow(q, settings={"output_format_json_quote_64bit_integers": 0})
    for ours, theirs in zip(t.column("d").to_pylist(), t.column("s").to_pylist()):
        assert json.loads(ours) == json.loads(theirs)["v"]


def test_insert_variant_from_rows(tclient, table_name):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v Variant(Int64, String, Array(UInt8), "
                    "Float64, Bool, DateTime64(3, 'UTC')), a Array(Variant(UInt8, String))) "
                    "ENGINE = Memory")
    tclient.insert(table_name, [
        (0, 5, [1, "x", None]), (1, "s", []), (2, [1, 2], []), (3, 1.5, []), (4, True, []),
        (5, datetime(2020, 1, 1), []), (6, None, [None]),
    ], column_names=["k", "v", "a"])
    got = tclient.query(f"SELECT variantType(v), {text('v')}, toString(a) FROM {table_name} "
                        "ORDER BY k").result_rows
    assert got == [("Int64", "5", "[1,'x',NULL]"), ("String", "s", "[]"),
                   ("Array(UInt8)", "[1,2]", "[]"), ("Float64", "1.5", "[]"),
                   ("Bool", "true", "[]"), ("DateTime64(3, 'UTC')", "2020-01-01 00:00:00.000", "[]"),
                   ("None", "NULL", "[NULL]")]


@pytest.mark.parametrize("bad, msg", [
    ({"a": 1}, "no member of Variant.* holds {'a': 1} exactly"),
    ([300], r"no member of Variant.* holds \[300\] exactly"),
    (2**70, "no member of Variant.* holds 1180591620717411303424 exactly"),
])
def test_variant_errors_insert_nothing(tclient, table_name, bad, msg):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v Variant(Int64, String, Array(UInt8))) "
                    "ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=f"column `v`, row 1: {msg}"):
        tclient.insert(table_name, [(0, 1), (1, bad)], column_names=["k", "v"])
    assert tclient.command(f"SELECT count() FROM {table_name}") == 0


def test_insert_variant_from_arrow(tclient, table_name):
    pa = pytest.importorskip("pyarrow")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v Variant(Int64, String, Array(UInt8))) "
                    "ENGINE = Memory")
    tclient.insert_arrow(table_name, pa.table({"k": [0, 1], "v": pa.array([3, None], pa.int32())}))
    tclient.insert_arrow(table_name, pa.table({"k": [2], "v": pa.array(["s"], pa.string_view())}))
    tclient.insert_arrow(table_name, pa.table({"k": [3], "v": pa.array([[1, 2]], pa.list_(pa.uint8()))}))
    tclient.insert_arrow(table_name, pa.table({"k": [4], "v": pa.nulls(1)}))
    got = tclient.query(f"SELECT variantType(v), {text('v')} FROM {table_name} ORDER BY k").result_rows
    assert got == [("Int64", "3"), ("None", "NULL"), ("String", "s"), ("Array(UInt8)", "[1,2]"),
                   ("None", "NULL")]
    with pytest.raises(chconn.UsageError, match="column `v`, row 1: no member of Variant"):
        tclient.insert_arrow(table_name, pa.table({"k": [5, 6], "v": pa.array([[1], [300]])}))
    assert tclient.command(f"SELECT count() FROM {table_name}") == 5


def test_insert_dynamic_from_rows(tclient, table_name):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, d Dynamic, a Array(Dynamic), "
                    "s Dynamic(max_types=1)) ENGINE = Memory")
    rows = [(0, 1, [1, "x"], 1), (1, "x", [], "y"), (2, [1.5, 2], [None], [1]),
            (3, datetime(2020, 1, 2, 3, 4, 5), [], 2.5), (4, None, [], None),
            (5, Decimal("1.25"), [], True), (6, {"a": [1]}, [], {"b": 1}), (7, -1, [], 2**64 - 1)]
    tclient.insert(table_name, rows, column_names=["k", "d", "a", "s"])
    got = tclient.query(f"SELECT dynamicType(d), {text('d')}, toString(a), dynamicType(s), "
                        f"{text('s')} FROM {table_name} ORDER BY k",
                        settings={"output_format_json_quote_64bit_integers": 0}).result_rows
    assert got == [
        ("Int64", "1", "[1,'x']", "Int64", "1"),
        ("String", "x", "[]", "String", "y"),
        ("Array(Float64)", "[1.5,2]", "[NULL]", "Array(Int64)", "[1]"),
        ("DateTime64(6)", "2020-01-02 03:04:05.000000", "[]", "Float64", "2.5"),
        ("None", "NULL", "[]", "None", "NULL"),
        ("Decimal(3, 2)", "1.25", "[]", "Bool", "true"),
        ("JSON(max_dynamic_types=16, max_dynamic_paths=256)", '{"a":[1]}', "[]",
         "JSON(max_dynamic_types=16, max_dynamic_paths=256)", '{"b":1}'),
        ("Int64", "-1", "[]", "UInt64", str(2**64 - 1)),
    ]
    back = [r[0] for r in tclient.query(f"SELECT s FROM {table_name} ORDER BY k").result_rows]
    assert back == [1, "y", [1], 2.5, None, True, {"b": 1}, 2**64 - 1]


@pytest.mark.parametrize("bad, msg", [
    (object(), "cannot infer a type for a object"),
    ([1, None], "holds None"),
    (2**64, "out of the Int64 and UInt64 ranges"),
    ([1, "x"], "mixes values of types Int64 and String"),
])
def test_dynamic_errors_insert_nothing(tclient, table_name, bad, msg):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, d Dynamic) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=f"column `d`, row 1: .*{msg}"):
        tclient.insert(table_name, [(0, 1), (1, bad)], column_names=["k", "d"])
    assert tclient.command(f"SELECT count() FROM {table_name}") == 0


def test_insert_dynamic_from_arrow(tclient, table_name):
    pa = pytest.importorskip("pyarrow")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, d Dynamic) ENGINE = Memory")
    for k, arr in enumerate([pa.array([3], pa.uint16()), pa.array(["s"]), pa.array([1.5], pa.float32()),
                             pa.array([[1, 2]], pa.list_(pa.int8())),
                             pa.array([{"a": 1, "b": "x"}]),
                             pa.array([None], pa.int64()), pa.array([0], pa.timestamp("ms", "UTC")),
                             pa.array([Decimal("1.5")], pa.decimal128(5, 1)),
                             pa.array(["p"]).dictionary_encode()]):
        tclient.insert_arrow(table_name, pa.table({"k": [k], "d": arr}))
    got = tclient.query(f"SELECT dynamicType(d), {text('d')} FROM {table_name} ORDER BY k").result_rows
    assert got == [("UInt16", "3"), ("String", "s"), ("Float32", "1.5"), ("Array(Int8)", "[1,2]"),
                   ("Tuple(a Int64, b String)", "(1,'x')"), ("None", "NULL"),
                   ("DateTime64(3, 'UTC')", "1970-01-01 00:00:00.000"), ("Decimal(5, 1)", "1.5"),
                   ("String", "p")]
    with pytest.raises(chconn.UsageError, match="column `d`: .*Arrow"):
        tclient.insert_arrow(table_name, pa.table({"k": [20], "d": pa.array(
            [pa.MonthDayNano([1, 2, 3])], pa.month_day_nano_interval())}))
    assert tclient.command(f"SELECT count() FROM {table_name}") == 9
