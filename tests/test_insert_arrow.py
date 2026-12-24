from datetime import date, datetime, timezone
from decimal import Decimal
from ipaddress import IPv4Address, IPv6Address
from uuid import UUID, uuid4

import pytest

import chconn

pa = pytest.importorskip("pyarrow")


def test_arrow_round_trip(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt16, s String, fs FixedString(3), "
                   "t DateTime64(3, 'UTC'), n Nullable(Int32), l Array(UInt8), lc LowCardinality(String)) "
                   "ENGINE = Memory")
    src = pa.table({"a": pa.array([1, 2], pa.int64()), "s": pa.array(["x", "y"], pa.string_view()),
                    "fs": ["ab", "abc"], "t": pa.array([0, 1500], pa.timestamp("ms")),
                    "n": [None, 3], "l": [[1], []], "lc": pa.array(["p", "p"]).dictionary_encode()})
    assert client.insert_arrow(table_name, src) == 2
    out = client.query_arrow(f"SELECT * FROM {table_name} ORDER BY a")
    assert out.column("fs").to_pylist() == [b"ab\x00", b"abc"]
    assert out.column("n").to_pylist() == [None, 3] and out.column("lc").to_pylist() == ["p", "p"]


@pytest.mark.parametrize("setting", [None, 1])
def test_lowcardinality_goes_dictionary_encoded(client, table_name, received_bytes, setting):
    client.command(f"CREATE TABLE {table_name} (i UInt32, lc LowCardinality(String), "
                   "lcn LowCardinality(Nullable(String)), "
                   "al Array(LowCardinality(String))) ENGINE = Memory")
    v = "x" * 200
    n = 50_000
    lc = [v if i % 2 else "y" for i in range(n)]
    lcn = [None if i % 3 == 0 else v for i in range(n)]
    src = pa.table({"i": pa.array(range(n), pa.uint32()), "lc": pa.array(lc).dictionary_encode(),
                    "lcn": pa.array(lcn, pa.large_string()), "al": [[v, "z"]] * n})
    settings = None if setting is None else {"low_cardinality_allow_in_native_format": setting}
    qid = str(uuid4())
    assert client.insert_arrow(table_name, src, settings=settings, query_id=qid) == n
    got = client.query_arrow(f"SELECT * FROM {table_name} ORDER BY i")
    assert got.column("lc").to_pylist() == lc and got.column("lcn").to_pylist() == lcn
    assert got.column("al").to_pylist() == [[v, "z"]] * n
    assert received_bytes(qid) < 1_000_000


def test_lowcardinality_fixed_string_goes_plain(client, table_name):
    client.command(f"CREATE TABLE {table_name} (i UInt8, lcf LowCardinality(FixedString(2)), "
                   "lcn LowCardinality(Nullable(String))) ENGINE = Memory")
    src = pa.table({"i": pa.array([1, 2], pa.uint8()), "lcf": ["ab", "c"], "lcn": [None, "q"]})
    assert client.insert_arrow(table_name, src, query_id=str(uuid4()),
                               settings={"low_cardinality_allow_in_native_format": 1}) == 2
    assert client.query(f"SELECT * FROM {table_name} ORDER BY i").result_rows == [
        (1, b"ab", None), (2, b"c\x00", "q")]


def test_df_round_trip_pandas_and_polars(client, table_name):
    pandas = pytest.importorskip("pandas")
    polars = pytest.importorskip("polars")
    client.command(f"CREATE TABLE {table_name} (a Int64, s String) ENGINE = Memory")
    client.insert_df(table_name, pandas.DataFrame({"a": [1], "s": ["x"]}))
    client.insert_df(table_name, polars.DataFrame({"a": [2], "s": ["y"]}))
    assert client.query(f"SELECT * FROM {table_name} ORDER BY a").result_rows == [(1, "x"), (2, "y")]


def test_null_into_non_nullable_named(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="a"):
        client.insert_arrow(table_name, pa.table({"a": [1, None]}))


def test_select_insert_select_identity(client, table_name):
    client.command(f"CREATE TABLE {table_name} ENGINE = Memory AS SELECT number::UInt64 n, "
                   "toString(number) s, [number] a, map(toString(number), number) m FROM numbers(100000)")
    t = client.query_arrow(f"SELECT * FROM {table_name} ORDER BY n")
    client.command(f"TRUNCATE TABLE {table_name}")
    client.insert_arrow(table_name, t)
    assert client.query_arrow(f"SELECT * FROM {table_name} ORDER BY n").equals(t)


def test_identity_of_every_scalar_type(client, table_name):
    client.command(
        f"CREATE TABLE {table_name} ENGINE = Memory AS SELECT * FROM values('i8 Int8, u64 UInt64, "
        "f32 Float32, b Bool, d Date, d32 Date32, dt DateTime(\\'UTC\\'), dt9 DateTime64(9, \\'UTC\\'), "
        "dec Decimal(20, 4), u UUID, v4 IPv4, v6 IPv6, e Enum8(\\'a\\' = 1, \\'b\\' = -2), "
        "e16 Enum16(\\'x\\' = 1000), fs FixedString(2), lcn LowCardinality(Nullable(String)), "
        "tup Tuple(a UInt8, b String), mn Map(String, Nullable(Float64))', "
        "(-8, 18446744073709551615, 1.5, true, '2024-01-02', '1960-05-06', '2024-01-02 03:04:05', "
        "'2024-01-02 03:04:05.123456789', '-12.3456', '01234567-89ab-cdef-0123-456789abcdef', "
        "'10.1.2.3', '::1', 'b', 'x', 'ab', NULL, (1, 'q'), map('k', NULL, 'j', 2.5)), "
        "(0, 0, 0, false, '1970-01-01', '1970-01-01', 0, 0, 0, '00000000-0000-0000-0000-000000000000', "
        "'0.0.0.0', '::', 'a', 'x', 'zz', 'v', (0, ''), map()))")
    t = client.query_arrow(f"SELECT * FROM {table_name} ORDER BY i8")
    client.command(f"TRUNCATE TABLE {table_name}")
    assert client.insert_arrow(table_name, t) == 2
    assert client.query_arrow(f"SELECT * FROM {table_name} ORDER BY i8").equals(t)
    row = client.query(f"SELECT u, v4, v6, dec FROM {table_name} WHERE i8 = -8").result_rows[0]
    assert row == (UUID("01234567-89ab-cdef-0123-456789abcdef"), IPv4Address("10.1.2.3"),
                   IPv6Address("::1"), Decimal("-12.3456"))


def test_conversions(client, table_name):
    client.command(f"CREATE TABLE {table_name} (f32 Float32, d Date, d32 Date32, dt DateTime('UTC'), "
                   "t6 DateTime64(6, 'UTC'), dec Decimal(9, 3), e Enum8('a' = 1, 'b' = 2), b String) "
                   "ENGINE = Memory")
    src = pa.table({
        "f32": pa.array([2.5], pa.float64()),
        "d": pa.array([date(2024, 1, 2)], pa.date32()),
        "d32": pa.array([86_400_000 * 3], pa.date64()),
        "dt": pa.array([1_700_000_000_123_456_789], pa.timestamp("ns", "Europe/Berlin")),
        "t6": pa.array([1500], pa.timestamp("s")),
        "dec": pa.array([Decimal("1.5")], pa.decimal128(5, 1)),
        "e": pa.array(["b"], pa.large_string()),
        "b": pa.array([b"ok"], pa.binary()),
    })
    client.insert_arrow(table_name, src)
    assert client.query(f"SELECT * FROM {table_name}").result_rows == [(
        2.5, date(2024, 1, 2), date(1970, 1, 4), datetime.fromtimestamp(1_700_000_000, timezone.utc),
        datetime.fromtimestamp(1500, timezone.utc), Decimal("1.500"), "b", "ok")]


@pytest.mark.parametrize("ty, arr, what", [
    ("UInt8", pa.array([256], pa.int64()), "256"),
    ("Int8", pa.array([2**63], pa.uint64()), "out of range"),
    ("Float32", pa.array([1e300], pa.float64()), "out of range"),
    ("FixedString(1)", pa.array(["ab"]), "too long"),
    ("Enum8('a' = 1)", pa.array(["z"]), "'z'"),
    ("Decimal(9, 1)", pa.array([Decimal("1.25")], pa.decimal128(5, 2)), "1.25 has more than 1 decimal places"),
    ("Decimal(2, 2)", pa.array([Decimal("1.25")], pa.decimal128(5, 2)), "1.25 is out of range"),
    ("DateTime('UTC')", pa.array([-1], pa.timestamp("s")), "out of range"),
    ("UUID", pa.array([b"short"], pa.binary(5)), "FixedSizeBinary"),
])
def test_bad_values_name_column_and_row(client, table_name, ty, arr, what):
    client.command(f"CREATE TABLE {table_name} (c {ty}) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=f"(?s)column `c`.*{what}"):
        client.insert_arrow(table_name, pa.table({"c": arr}))


def test_no_mapping_names_both_types(client, table_name):
    client.command(f"CREATE TABLE {table_name} (c UInt8) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=r"column `c`.*Utf8.*UInt8"):
        client.insert_arrow(table_name, pa.table({"c": ["x"]}))


def test_unknown_column_is_schema_error(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8) ENGINE = Memory")
    with pytest.raises(chconn.SchemaError, match="nope"):
        client.insert_arrow(table_name, pa.table({"a": [1], "nope": [2]}))


def test_batches_are_recut_into_blocks(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt32) ENGINE = Memory")
    batches = [pa.record_batch({"a": pa.array(range(s, s + n), pa.uint32())})
               for s, n in [(0, 100_000), (100_000, 0), (100_000, 7), (100_007, 70_000)]]
    reader = pa.RecordBatchReader.from_batches(batches[0].schema, batches)
    assert client.insert_arrow(table_name, reader) == 170_007
    assert client.query(f"SELECT count(), sum(a), uniqExact(a) FROM {table_name}").result_rows == [
        (170_007, 170_006 * 170_007 // 2, 170_007)]


@pytest.mark.parametrize(("ty", "kind"), [
    ("String", "string"), ("String", "large_string"), ("String", "string_view"),
    ("String", "dictionary"), ("Nullable(String)", "string"), ("Array(UInt64)", "list"),
    ("Array(String)", "strings"), ("Array(UInt64)", "list_view"), ("Array(UInt8)", "shared_view"),
    ("Array(String)", "fixed_list"),
    ("Map(String, String)", "map"), ("Tuple(s String)", "struct"),
])
def test_a_block_stays_small_when_long_rows_follow_short(client, table_name, ty, kind):
    client.command(f"CREATE TABLE {table_name} (i UInt32, v {ty}) ENGINE = MergeTree ORDER BY tuple()")
    client.command(f"SYSTEM STOP MERGES {table_name}")
    n, short, size = 24_000, 8_000, 4096
    text = pa.array(["x", "y" * size])
    keys = pa.array([0] * short + [1] * (n - short), pa.int32())
    v = {"string": text, "large_string": text.cast(pa.large_string()),
         "string_view": text.cast(pa.string_view()),
         "list": pa.array([[1], [2] * (size // 8)], pa.list_(pa.uint64())),
         "list_view": pa.array([[1], [2] * (size // 8)], pa.list_view(pa.uint64())),
         "fixed_list": pa.array([["x"] * 2, ["y" * (size // 2)] * 2], pa.list_(pa.string(), 2)),
         "strings": pa.array([["x"], ["y" * (size // 4)] * 4], pa.large_list(pa.string())),
         "map": pa.array([[("k", "x")], [("k", "y" * size)]], pa.map_(pa.string(), pa.string())),
         "struct": pa.array([{"s": "x"}, {"s": "y" * size}])}.get(kind, text)
    if kind == "shared_view":
        v = pa.LargeListViewArray.from_arrays(
            pa.array([0] * n, pa.int64()), pa.array([1] * short + [size] * (n - short), pa.int64()),
            pa.array([1] * size, pa.uint8()))
    elif kind == "dictionary":
        v = pa.DictionaryArray.from_arrays(keys, v)
    else:
        v = pa.concat_arrays([v.slice(0, 1)] * short + [v.slice(1, 1)] * (n - short))
    src = pa.table({"i": pa.array(range(n), pa.uint32()), "v": v})
    # Each block makes a part.
    keep = {"min_insert_block_size_rows": 1, "min_insert_block_size_bytes": 1}
    assert client.insert_arrow(table_name, src, settings=keep) == n
    blocks = client.query(f"SELECT count(), max(n) FROM (SELECT sum(byteSize(v)) n FROM {table_name} "
                          "GROUP BY _part)").first_row
    assert blocks[0] <= 6 and blocks[1] <= 17 << 20, blocks
    assert client.query(f"SELECT count(), sum(i) FROM {table_name}").first_row == (n, n * (n - 1) // 2)


def test_single_batch_capsule(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a Int32) ENGINE = Memory")
    batch = pa.record_batch({"a": pa.array([1, 2, 3], pa.int32())})

    class OnlyArray:
        def __arrow_c_array__(self, requested_schema=None):
            return batch.__arrow_c_array__(requested_schema)

    assert client.insert_arrow(table_name, OnlyArray()) == 3
    assert client.query(f"SELECT sum(a) FROM {table_name}").result_rows == [(6,)]


def test_sliced_and_dictionary_inputs(client, table_name):
    client.command(f"CREATE TABLE {table_name} (s String, l Array(Nullable(String))) ENGINE = Memory")
    t = pa.table({"s": pa.array(["a", "b", "a", "c"]).dictionary_encode(),
                  "l": pa.array([["x"], ["y", None], [], ["z"]], pa.list_(pa.string()))}).slice(1, 2)
    assert client.insert_arrow(table_name, t) == 2
    assert client.query(f"SELECT * FROM {table_name} ORDER BY s").result_rows == [
        ("a", []), ("b", ["y", None])]


def test_empty_input_inserts_nothing(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt8) ENGINE = Memory")
    assert client.insert_arrow(table_name, pa.table({"a": pa.array([], pa.uint8())})) == 0


def test_insert_df_rejects_other_types(client, table_name):
    with pytest.raises(chconn.UsageError):
        client.insert_df(table_name, {"a": [1]})
    with pytest.raises(chconn.UsageError):
        client.insert_arrow(table_name, [1, 2])


def test_producer_error_is_raised_and_connection_reusable(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt32) ENGINE = Memory")
    schema = pa.schema({"a": pa.uint32()})

    def gen():
        yield pa.record_batch({"a": pa.array(range(70_000), pa.uint32())})
        raise ValueError("boom")

    with pytest.raises(chconn.Error, match="boom") as e:
        client.insert_arrow(table_name, pa.RecordBatchReader.from_batches(schema, gen()))
    assert "not atomic" in "".join(getattr(e.value, "__notes__", []))
    assert client.query("SELECT 1").result_rows == [(1,)]


def test_pandas_nan_is_nan_or_null_by_column(client, table_name):
    pandas = pytest.importorskip("pandas")
    client.command(f"CREATE TABLE {table_name} (i UInt8, x Float64, f Float32, n Nullable(Float64), "
                   "l Array(Float64)) ENGINE = Memory")
    nan = float("nan")
    df = pandas.DataFrame({"i": [1, 2], "x": [1.0, nan], "f": [nan, 2.0], "n": [nan, 3.0],
                           "l": [[nan, 1.0], []]})
    assert client.insert_df(table_name, df) == 2
    rows = client.query(f"SELECT isNaN(x), isNaN(f), n, arrayMap(v -> isNaN(v), l) FROM {table_name} "
                        "ORDER BY i").result_rows
    assert rows == [(False, True, None, [True, False]), (True, False, 3.0, [])]


def test_arrow_null_into_float_still_errors(client, table_name):
    client.command(f"CREATE TABLE {table_name} (x Float64) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="(?s)column `x`, row 1.*NULL"):
        client.insert_arrow(table_name, pa.table({"x": pa.array([1.0, None])}))
    polars = pytest.importorskip("polars")
    with pytest.raises(chconn.UsageError, match="NULL"):
        client.insert_df(table_name, polars.DataFrame({"x": [1.0, None]}))


@pytest.mark.parametrize("ty, value", [
    ("Float64", pa.array([1.0, None])),
    ("Float32", pa.array([1.0, None], pa.float32())),
    ("Float32", pa.array([1, None])),
    ("Float64", pa.array([1, None], pa.int8())),
    ("Float64", pa.array([1.0, None]).dictionary_encode()),
    ("BFloat16", pa.array([1.0, None])),
    ("Int64", pa.array([1, None])),
    ("Array(Float64)", pa.array([[1.0], [None]])),
    ("Tuple(a Float64)", pa.array([{"a": 1.0}, {"a": None}])),
    ("Map(String, Float64)", pa.array([[("a", 1.0)], [("a", None)]], pa.map_(pa.string(), pa.float64()))),
])
def test_only_a_pandas_null_becomes_nan(tclient, table_name, need, ty, value):
    pandas = pytest.importorskip("pandas")
    if ty == "BFloat16":
        need(24, 11, "BFloat16")
    tclient.command(f"CREATE TABLE {table_name} (x {ty}) ENGINE = Memory")
    table = pa.table({"x": value})
    with pytest.raises(chconn.UsageError, match="column `x`"):
        tclient.insert_arrow(table_name, table)
    if hasattr(pandas.DataFrame, "__arrow_c_stream__"):
        # A pandas DataFrame given as Arrow data is Arrow data.
        with pytest.raises(chconn.UsageError, match="column `x`"):
            tclient.insert_arrow(table_name, table.to_pandas(types_mapper=pandas.ArrowDtype))
    assert tclient.command(f"SELECT count() FROM {table_name}") == 0


def test_insert_df_accepts_subclasses(client, table_name):
    pandas = pytest.importorskip("pandas")

    class Frame(pandas.DataFrame):
        pass

    client.command(f"CREATE TABLE {table_name} (a Int64) ENGINE = Memory")
    assert client.insert_df(table_name, Frame({"a": [5]})) == 1


def test_insert_df_pandas_without_pyarrow_hints_extra(client, table_name, monkeypatch):
    pandas = pytest.importorskip("pandas")
    import sys
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(ImportError, match=r"chconn\[pandas\]"):
        client.insert_df(table_name, pandas.DataFrame({"a": [1]}))


def test_no_connection_for_empty_or_malformed_arrow_data():
    c = chconn.Client(host="127.0.0.1", port=1)
    assert c.insert_arrow("t", pa.table({"a": pa.array([], pa.int64())})) == 0
    with pytest.raises(chconn.UsageError):
        c.insert_arrow("t", [1, 2])  # not Arrow data


def test_chconn_source_error_raised_as_itself(client, table_name):
    client.command(f"CREATE TABLE {table_name} (x UInt8) ENGINE = Memory")
    src = client.query_arrow_stream("SELECT throwIf(number >= 3, 'boom') x FROM numbers(10)",
                                    settings={"max_block_size": 1})
    with pytest.raises(chconn.ServerError, match="boom"):
        client.insert_arrow(table_name, src)
    assert client.command("SELECT 1") == 1


def test_ctrl_c_in_chconn_source_is_keyboard_interrupt(client, table_name):
    import signal
    import threading

    client.command(f"CREATE TABLE {table_name} (x UInt8) ENGINE = Null")
    src = client.query_arrow_stream("SELECT sleepEachRow(0.05) x FROM numbers(400)",
                                    settings={"max_block_size": 1})
    timer = threading.Timer(0.5, lambda: signal.raise_signal(signal.SIGINT))
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            client.insert_arrow(table_name, src)
    finally:
        timer.cancel()
    assert client.command("SELECT 1") == 1


@pytest.mark.parametrize("wrap", [lambda s: s, lambda s: pa.chunked_array([s.slice(0, 1), s.slice(1)])])
def test_a_null_struct_row_is_refused(client, table_name, wrap):
    client.command(f"CREATE TABLE {table_name} (a Nullable(Int64), b Nullable(String)) ENGINE = Memory")
    s = pa.StructArray.from_arrays([pa.array([1, 2, 3]), pa.array(["x", "y", "z"])], ["a", "b"],
                                   mask=pa.array([False, False, True]))
    with pytest.raises(chconn.UsageError, match="row 2: NULL"):
        client.insert_arrow(table_name, wrap(s))
    assert client.command(f"SELECT count() FROM {table_name}") == 0
    assert client.insert_arrow(table_name, wrap(s.slice(0, 2))) == 2
    assert client.query(f"SELECT * FROM {table_name} ORDER BY a").result_rows == [(1, "x"), (2, "y")]


def test_arrow_that_is_no_table_is_refused(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a Int64) ENGINE = Memory")
    for data in (pa.array([1]), pa.chunked_array([[1]])):
        with pytest.raises(chconn.UsageError, match="table or record batch"):
            client.insert_arrow(table_name, data)


def test_a_null_array_into_lowcardinality(client, table_name):
    client.command(f"CREATE TABLE {table_name} (n LowCardinality(Nullable(String)), "
                   "l Array(LowCardinality(Nullable(String)))) ENGINE = Memory")
    client.insert_arrow(table_name, pa.table({"n": pa.nulls(2), "l": pa.array([[None], []])}))
    assert client.query(f"SELECT * FROM {table_name}").result_rows == [(None, [None]), (None, [])]
    client.command(f"CREATE OR REPLACE TABLE {table_name} (n LowCardinality(String)) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="column `n`, row 0: NULL"):
        client.insert_arrow(table_name, pa.table({"n": pa.nulls(2)}))


def test_a_date64_with_a_time_of_day(tclient, table_name):
    """Cut into a Date, which the caller chose; refused where the type is
    inferred to hold the value."""
    ms = pa.array([86_399_999], pa.date64())
    midnight = pa.array([86_400_000], pa.date64())
    tclient.command(f"CREATE TABLE {table_name} (v Date32) ENGINE = Memory")
    tclient.insert_arrow(table_name, pa.table({"v": ms}))
    assert tclient.query(f"SELECT v FROM {table_name}").result_rows == [(date(1970, 1, 1),)]
    for ty, wrap in [("Dynamic", lambda a: a), ("Dynamic", lambda a: pa.ListArray.from_arrays([0, 1], a)),
                     ("JSON", lambda a: pa.StructArray.from_arrays([a], ["a"])),
                     ("JSON", lambda a: pa.StructArray.from_arrays(
                         [pa.ListArray.from_arrays([0, 1], a)], ["a"]))]:
        tclient.command(f"CREATE OR REPLACE TABLE {table_name} (v {ty}) ENGINE = Memory")
        with pytest.raises(chconn.UsageError, match="column `v`, row 0: .*finer than Date32"):
            tclient.insert_arrow(table_name, pa.table({"v": wrap(ms)}))
        tclient.insert_arrow(table_name, pa.table({"v": wrap(midnight)}))
        assert "1970-01-02" in tclient.command(f"SELECT toString(v) FROM {table_name}")


@pytest.mark.parametrize("ty", ["String", "FixedString(8)", "Nullable(String)", "Dynamic",
                                "Variant(FixedString(8), String)", "LowCardinality(String)"])
def test_a_polars_object_column_is_refused(tclient, table_name, ty):
    pl = pytest.importorskip("polars")
    tclient.command(f"CREATE TABLE {table_name} (a Int64, v {ty}) ENGINE = Memory")
    df = pl.DataFrame({"a": [1], "v": pl.Series([object()], dtype=pl.Object)})
    for insert in (tclient.insert_df, tclient.insert_arrow):
        with pytest.raises(chconn.UsageError, match="column `v`: a polars Object column"):
            insert(table_name, df)
    assert tclient.command(f"SELECT count() FROM {table_name}") == 0


def test_a_polars_object_is_found_at_any_depth():
    """polars itself makes no such column yet."""
    pl = pytest.importorskip("polars")
    from chconn._arrow import _has_object
    for t in (pl.Object(), pl.List(pl.Object), pl.Array(pl.Object, 2),
              pl.Struct({"a": pl.Int8, "b": pl.List(pl.Object)})):
        assert _has_object(t), t
    for t in (pl.Int8(), pl.Binary(), pl.List(pl.String), pl.Struct({"a": pl.Array(pl.Int8, 2)}),
              pl.Categorical(), pl.Enum(["a"]), pl.Decimal(9, 2)):
        assert not _has_object(t), t


def test_python_objects_in_pandas_are_refused(client, table_name):
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    client.command(f"CREATE TABLE {table_name} (v String) ENGINE = Memory")
    for bad in ([object()], [[object()]], [{"x": object()}]):
        with pytest.raises(pa.ArrowInvalid, match="column v "):
            client.insert_df(table_name, pd.DataFrame({"v": bad}))


def test_an_arrow_extension_goes_as_its_storage(client, table_name):
    """An extension type names a use of the bytes; they are the data."""
    pa = pytest.importorskip("pyarrow")
    client.command(f"CREATE TABLE {table_name} (v String) ENGINE = Memory")
    v = pa.ExtensionArray.from_storage(pa.opaque(pa.binary(), "t", "v"), pa.array([b"ab"]))
    client.insert_arrow(table_name, pa.table({"v": v}))
    assert client.command(f"SELECT v FROM {table_name}") == "ab"


def test_arrow_that_cannot_be_read_names_its_column(client, table_name):
    pl = pytest.importorskip("polars")
    i128 = pl.Series([1], dtype=pl.Int128)
    client.command(f"CREATE TABLE {table_name} (a Int64, n Nullable(String), v Int128) ENGINE = Memory")
    for bad in (i128, i128.reshape((1, 1)).arr.to_list(), pl.Series([{"x": 1}]).cast(pl.Struct({"x": pl.Int128})),
                pl.Series([None]), pl.Series([[None]]), pl.Series([{"Null": 1, "x": None}])):
        df = pl.DataFrame({"a": [1], "n": ["Null"], "v": bad})
        for insert in (client.insert_df, client.insert_arrow):
            with pytest.raises(chconn.Error, match="reading the Arrow data failed: column `v`: "):
                insert(table_name, df)
    # The first of two.
    with pytest.raises(chconn.Error, match="failed: column `n`: "):
        client.insert_df(table_name, pl.DataFrame({"a": [1], "n": [None], "v": [None]}))
    assert client.command(f"SELECT count() FROM {table_name}") == 0


LISTS = [pa.list_view(pa.int64()), pa.large_list_view(pa.int64()), pa.list_(pa.int64(), 2)]


@pytest.mark.parametrize("kind", LISTS, ids=str)
def test_every_list_layout(client, table_name, kind):
    rows = [[1, 2], [3, 4], [5, 6]]
    client.command(f"CREATE TABLE {table_name} (k UInt8, a Array(UInt16), n Array(Nullable(Int64)), "
                   "aa Array(Array(Int32))) ENGINE = Memory")
    n = [[None, 1], [2, None], [None, None]]
    src = pa.table({"k": range(3), "a": pa.array(rows, kind), "n": pa.array(n, kind),
                    "aa": pa.array([[r, r] for r in rows], pa.list_(kind))})
    client.insert_arrow(table_name, pa.concat_tables([src.slice(1), src.slice(0, 1)]))
    got = client.query(f"SELECT a, n, aa FROM {table_name} ORDER BY k").result_rows
    assert got == [(a, b, [a, a]) for a, b in zip(rows, n)]


def test_a_list_view_whose_rows_overlap_and_go_back(client, table_name):
    client.command(f"CREATE TABLE {table_name} (k UInt8, a Array(Int64)) ENGINE = Memory")
    a = pa.ListViewArray.from_arrays([3, 0, 1, 4], [1, 3, 2, 0], pa.array([10, 11, 12, 13]))
    client.insert_arrow(table_name, pa.table({"k": range(4), "a": a}))
    assert client.query(f"SELECT a FROM {table_name} ORDER BY k").result_rows == [
        ([13],), ([10, 11, 12],), ([11, 12],), ([],)]


@pytest.mark.parametrize("kind", LISTS, ids=str)
def test_bad_lists_name_the_row(client, table_name, kind):
    client.command(f"CREATE TABLE {table_name} (a Array(UInt8)) ENGINE = Memory")
    for v, what in [([[1, 2], [3, 256]], "row 1.*256"), ([[1, 2], None], "row 1.*NULL"),
                    ([[1, 2], [3, None]], "row 1.*NULL")]:
        with pytest.raises(chconn.UsageError, match=f"column `a`, {what}"):
            client.insert_arrow(table_name, pa.table({"a": pa.array(v, kind)}))


@pytest.mark.parametrize("kind", LISTS, ids=str)
def test_list_layouts_where_the_type_is_chosen(tclient, table_name, need, kind):
    need(25, 3, "JSON")
    tclient.command(f"CREATE TABLE {table_name} (v Variant(Array(Int64), String), d Dynamic, "
                    "j JSON) ENGINE = Memory")
    a = pa.array([[1, 2]], kind)
    tclient.insert_arrow(table_name, pa.table({"v": a, "d": a, "j": pa.StructArray.from_arrays([a], ["x"])}))
    assert tclient.query(f"SELECT v, variantType(v), d, dynamicType(d), j, dynamicType(j.x) "
                         f"FROM {table_name}").first_row == (
        [1, 2], "Array(Int64)", [1, 2], "Array(Int64)", {"x": [1, 2]}, "Array(Int64)")


def test_polars_arrays(client, table_name):
    pl = pytest.importorskip("polars")
    client.command(f"CREATE TABLE {table_name} (a Array(Float32)) ENGINE = Memory")
    client.insert_df(table_name, pl.DataFrame({"a": [[1.5, 2.5]]}, schema={"a": pl.Array(pl.Float32, 2)}))
    assert client.query(f"SELECT a FROM {table_name}").first_row == ([1.5, 2.5],)


@pytest.mark.parametrize("kind", [pa.decimal32(9, 2), pa.decimal64(18, 2)], ids=str)
def test_small_decimals(tclient, table_name, need, kind):
    need(25, 3, "JSON")
    tclient.command(f"CREATE TABLE {table_name} (a Decimal(9, 2), b Nullable(Decimal(38, 4)), "
                    "c Decimal(76, 2), i Int256, v Variant(Decimal(20, 2), String), d Dynamic, j JSON) "
                    "ENGINE = Memory")
    x = pa.array([Decimal("-12.00")], kind)
    src = {n: x for n in "abcivd"} | {"j": pa.StructArray.from_arrays([x], ["x"])}
    tclient.insert_arrow(table_name, pa.table(src))
    got = tclient.query(f"SELECT *, dynamicType(d), dynamicType(j.x) FROM {table_name}").first_row
    ty = f"Decimal({kind.precision}, 2)"
    assert got == (-12,) * 6 + ({"x": -12}, ty, ty)
    for t, v, what in [("Decimal(9, 1)", "1.25", "1.25 has more than 1 decimal places"),
                       ("Decimal(2, 2)", "1.25", "1.25 is out of range")]:
        tclient.command(f"DROP TABLE {table_name}")
        tclient.command(f"CREATE TABLE {table_name} (c {t}) ENGINE = Memory")
        with pytest.raises(chconn.UsageError, match=f"column `c`, row 1: {what}"):
            tclient.insert_arrow(table_name, pa.table({"c": pa.array([Decimal(0), Decimal(v)], kind)}))


INTS = [pa.int8(), pa.int16(), pa.int32(), pa.int64(), pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64()]


@pytest.mark.parametrize("kind", INTS, ids=str)
def test_integers_into_floats_and_decimals(client, table_name, kind):
    client.command(f"CREATE TABLE {table_name} (f Float32, d Float64, n Nullable(Float64), a Array(Float64), "
                   "e Decimal(9, 2), w Nullable(Decimal(76, 3))) ENGINE = Memory")
    x, y = pa.array([0, 100], kind), pa.array([None, 100], kind)
    client.insert_arrow(table_name, pa.table({"f": x, "d": x, "n": y, "a": pa.array([[0], [100]], pa.list_(kind)),
                                              "e": x, "w": y}))
    assert client.query(f"SELECT * FROM {table_name} ORDER BY f").result_rows == [
        (0.0, 0.0, None, [0.0], 0, None), (100.0, 100.0, 100.0, [100.0], 100, 100)]


EXACT = [("Float32", 2**24, 2**24 + 1, pa.int32()), ("Float32", -2**63, -2**63 + 1, pa.int64()),
         ("Float64", 2**53, 2**53 + 1, pa.int64()), ("Float64", 2**63, 2**64 - 1, pa.uint64()),
         ("Float64", -2**53, -2**53 - 1, pa.int64()), ("Float64", 2**62, 2**63 - 1, pa.int64()),
         ("BFloat16", 256, 257, pa.int16())]


@pytest.mark.parametrize("ty, good, bad, kind", EXACT)
def test_an_integer_a_float_cannot_hold_is_refused(tclient, table_name, need, ty, good, bad, kind):
    if ty == "BFloat16":
        need(24, 11, "BFloat16")
    tclient.command(f"CREATE TABLE {table_name} (c {ty}) ENGINE = Memory")
    tclient.insert_arrow(table_name, pa.table({"c": pa.array([good], kind)}))
    assert tclient.query(f"SELECT c FROM {table_name}").first_row == (good,)
    msg = f"column `c`, row 1: {ty} cannot hold {bad} exactly"
    with pytest.raises(chconn.UsageError, match=msg):
        tclient.insert_arrow(table_name, pa.table({"c": pa.array([good, bad], kind)}))
    # As from rows.
    with pytest.raises(chconn.UsageError, match=msg):
        tclient.insert(table_name, [(good,), (bad,)], column_names=["c"])


def test_an_integer_past_a_decimal_is_refused(client, table_name):
    client.command(f"CREATE TABLE {table_name} (c Decimal(4, 2)) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="column `c`, row 1: 100 is out of range"):
        client.insert_arrow(table_name, pa.table({"c": [99, 100]}))


def test_pandas_missing_integers_into_a_float(client, table_name):
    pd = pytest.importorskip("pandas")
    client.command(f"CREATE TABLE {table_name} (f Float32, n Nullable(Float64)) ENGINE = Memory")
    s = pd.array([1, None], "Int64")
    client.insert_df(table_name, pd.DataFrame({"f": s, "n": s}))
    assert client.query(f"SELECT isNaN(f), n FROM {table_name} ORDER BY n").result_rows == [(0, 1.0), (1, None)]
    with pytest.raises(chconn.UsageError, match="row 1: Float32 cannot hold 16777217 exactly"):
        client.insert_df(table_name, pd.DataFrame({"f": pd.array([None, 2**24 + 1], "Int64")}))
