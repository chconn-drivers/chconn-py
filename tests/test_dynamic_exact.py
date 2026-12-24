"""Types inferred for Dynamic values and JSON paths hold the value exactly,
or the insert is refused: checked with dynamicType and toString."""

from decimal import Decimal

import pytest

import chconn


def one(c, table, v):
    """The server's type and text of `v` inserted into a Dynamic."""
    c.command(f"DROP TABLE IF EXISTS {table}")
    c.command(f"CREATE TABLE {table} (d Dynamic) ENGINE = Memory")
    c.insert(table, [(v,)], column_names=["d"])
    return c.query(f"SELECT dynamicType(d), toString(d) FROM {table}").first_row


@pytest.mark.parametrize("v, ty, text", [
    ([1, 2.5], "Array(Float64)", "[1,2.5]"),
    ([2**53, 0.5], "Array(Float64)", "[9007199254740992,0.5]"),
    ([Decimal("1.5"), Decimal("-20.25")], "Array(Decimal(4, 2))", "[1.5,-20.25]"),
    ([Decimal("1e20"), Decimal("0.001")], "Array(Decimal(24, 3))",
     "[100000000000000000000,0.001]"),
    (Decimal("1e-76"), "Decimal(76, 76)", "0." + "0" * 75 + "1"),
    (Decimal("0.5"), "Decimal(1, 1)", "0.5"),
])
def test_inferred_types_hold_the_value(tclient, table_name, v, ty, text):
    assert one(tclient, table_name, v) == (ty, text)


def test_numpy_float32_is_float32(tclient, table_name):
    np = pytest.importorskip("numpy")
    assert one(tclient, table_name, np.float32(0.1)) == ("Float32", "0.1")


def test_pandas_nanoseconds_are_datetime64_9(tclient, table_name):
    pd = pytest.importorskip("pandas")
    ts = pd.Timestamp("2020-01-02 03:04:05.123456789")
    assert one(tclient, table_name, ts) == ("DateTime64(9)", "2020-01-02 03:04:05.123456789")
    assert one(tclient, table_name, pd.Timestamp("2020-01-02 03:04:05.5")) == \
        ("DateTime64(6)", "2020-01-02 03:04:05.500000")


@pytest.mark.parametrize("v, msg", [
    ([2**53 + 1, 0.5], "Float64 cannot hold 9007199254740993 exactly"),
    ([[1], [2**60 + 1, 0.5]], "Float64 cannot hold 1152921504606846977 exactly"),
    ([Decimal("1e60"), Decimal("1e-20")], "no Decimal holds"),
])
def test_values_no_inferred_type_holds_are_refused(tclient, table_name, v, msg):
    with pytest.raises(chconn.UsageError, match=f"column `d`, row 0: .*{msg}"):
        one(tclient, table_name, v)
    j = f"{table_name}_j"
    tclient.command(f"CREATE TABLE {j} (j JSON) ENGINE = Memory")
    try:
        with pytest.raises(chconn.UsageError, match=f"column `j`, row 0: path a: .*{msg}"):
            tclient.insert(j, [({"a": v},)], column_names=["j"])
    finally:
        tclient.command(f"DROP TABLE {j}")


@pytest.mark.parametrize("ty", ["Dynamic", "Dynamic(max_types=0)"])
def test_a_null_tuple_is_none(client, need, ty):
    need(26, 8, "Nullable(Tuple)")
    s = {"enable_nullable_tuple_type": 1}
    for sql, want in [
        ("CAST([NULL, tuple(1)], 'Array(Nullable(Tuple(Int8)))')", [None, (1,)]),
        ("CAST((NULL, 1), 'Tuple(a Nullable(Tuple(Int8)), b Int8)')", (None, 1)),
        ("CAST(map('k', NULL), 'Map(String, Nullable(Tuple(Int8, String)))')", {"k": None}),
        ("CAST([tuple(NULL), NULL], 'Array(Nullable(Tuple(Nullable(Tuple(Int8)))))')", [(None,), None]),
    ]:
        assert client.query(f"SELECT {sql}::{ty}", settings=s).first_row == (want,)


@pytest.mark.parametrize("ty", ["JSON", "JSON(max_dynamic_paths=0)"])
def test_a_null_tuple_at_a_json_path_is_none(client, need, ty):
    need(26, 8, "Nullable(Tuple)")
    text = '{"a": [[1, [2]], null]}'
    # An array of different types as a Tuple.
    settings = {"enable_nullable_tuple_type": 1,
                "input_format_json_infer_array_of_dynamic_from_array_of_different_types": 0}
    got = client.query(f"SELECT '{text}'::{ty} AS j, JSONAllPathsWithTypes(j)", settings=settings)
    assert got.first_row == ({"a": [(1, [2]), None]},
                             {"a": "Array(Nullable(Tuple(Int64, Array(Int64))))"})
