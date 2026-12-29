from datetime import date
from decimal import Decimal
import uuid

import pytest

import chconn

pa = pytest.importorskip("pyarrow")


def test_scalars(client):
    t = client.query_arrow("SELECT toUInt8(1) u8, toInt64(-5) i64, toFloat32(1.5) f32, true b, "
                           "'héllo' s, toFixedString('ab', 3) fs, toDate('2024-02-29') d, "
                           "toDate32('1900-01-01') d32, toDecimal64(12.345, 3) dec, "
                           "toUUID('61f0c404-5cb3-11e7-907b-a6006ad3dba0') u, toIPv4('1.2.3.4') ip4, "
                           "toIPv6('::1') ip6, CAST('b', 'Enum8(\\'a\\'=1, \\'b\\'=2)') e")
    row = t.to_pylist()[0]
    assert row["u8"] == 1 and row["i64"] == -5 and row["f32"] == 1.5 and row["b"] is True
    assert row["s"] == "héllo" and row["fs"] == b"ab\x00"
    assert row["d"] == date(2024, 2, 29) and row["d32"] == date(1900, 1, 1)
    assert row["dec"] == Decimal("12.345") and t.schema.field("dec").type == pa.decimal128(18, 3)
    assert t.schema.field("u").type == pa.binary(16)
    assert row["u"] == bytes.fromhex("61f0c4045cb311e7907ba6006ad3dba0")
    assert row["ip4"] == 0x01020304 and row["e"] == "b"
    assert row["ip6"] == bytes(15) + b"\x01"
    assert t.schema.field("e").type == pa.dictionary(pa.int16(), pa.utf8())
    assert t.schema.field("s").metadata[b"chconn:type"] == b"String"


def test_datetime_zones(client):
    t = client.query_arrow("SELECT toDateTime('2024-01-01 00:00:00', 'Asia/Tokyo') z, "
                           "toDateTime64('2024-01-01 00:00:00.123456789', 9, 'UTC') n, now() local",
                           settings={"session_timezone": "Europe/Berlin"})
    assert t.schema.field("z").type == pa.timestamp("s", "Asia/Tokyo")
    assert t.schema.field("n").type == pa.timestamp("ns", "UTC")
    assert t.schema.field("local").type == pa.timestamp("s", "Europe/Berlin")
    assert t.column("n").cast(pa.int64())[0].as_py() == 1704067200123456789


def test_datetime64_odd_precision_is_scaled(client):
    t = client.query_arrow("SELECT toDateTime64('2024-01-01 00:00:00.12', 2, 'UTC') c, "
                           "toDateTime64('2024-01-01 00:00:00.1234567', 7, 'UTC') n")
    assert t.schema.field("c").type == pa.timestamp("ms", "UTC")
    assert t.column("c").cast(pa.int64())[0].as_py() == 1704067200120
    assert t.schema.field("n").type == pa.timestamp("ns", "UTC")
    assert t.column("n").cast(pa.int64())[0].as_py() == 1704067200123456700


def test_zoneless_uses_server_zone(client):
    t = client.query_arrow("SELECT now() n")
    assert t.schema.field("n").type.tz == client.server_timezone


def test_client_session_timezone(url):
    sep = "&" if "?" in url else "?"
    with chconn.Client(url + sep + "session_timezone=America/New_York") as c:
        t = c.query_arrow("SELECT now() n")
        assert t.schema.field("n").type.tz == "America/New_York"


def test_nullable_and_lowcard(client):
    t = client.query_arrow("SELECT if(number = 1, NULL, toString(number)) s, "
                           "toLowCardinality(toString(number % 2)) lc, "
                           "CAST(if(number = 0, NULL, 'x'), 'LowCardinality(Nullable(String))') lcn "
                           "FROM numbers(3)")
    assert t.column("s").to_pylist() == ["0", None, "2"]
    assert pa.types.is_dictionary(t.schema.field("lc").type)
    assert t.column("lc").to_pylist() == ["0", "1", "0"]
    assert t.column("lcn").to_pylist() == [None, "x", "x"]


def test_nullable_wide_types(client):
    t = client.query_arrow("SELECT if(number = 0, NULL, toDecimal32(1.5, 2)) d, "
                           "if(number = 0, NULL, CAST('a', 'Enum16(\\'a\\'=1000)')) e, "
                           "if(number = 0, NULL, toDate('2024-01-02')) dt FROM numbers(2)")
    assert t.column("d").to_pylist() == [None, Decimal("1.50")]
    assert t.column("e").to_pylist() == [None, "a"]
    assert t.schema.field("e").type == pa.dictionary(pa.int32(), pa.utf8())
    assert t.column("dt").to_pylist() == [None, date(2024, 1, 2)]


def test_zero_rows_keep_schema(client):
    t = client.query_arrow("SELECT toUInt64(number) n, toString(number) s FROM numbers(0)")
    assert t.num_rows == 0 and t.schema.names == ["n", "s"]


def test_many_blocks_in_order(client):
    t = client.query_arrow("SELECT number n FROM numbers(1000000)", settings={"max_block_size": 7919})
    assert t.column("n").to_pylist() == list(range(1000000))


def test_error_in_later_block(client):
    with pytest.raises(chconn.ServerError):
        client.query_arrow("SELECT throwIf(number = 500000) FROM numbers(1000000)",
                           settings={"max_block_size": 10000})
    assert client.command("SELECT 1") == 1


def test_unsupported_type_even_with_zero_rows(client):
    with pytest.raises(chconn.UnsupportedError, match="AggregateFunction"):
        client.query_arrow("SELECT initializeAggregation('sumState', number) FROM numbers(0)")


def test_df_and_polars(client):
    pytest.importorskip("pandas")
    pytest.importorskip("polars")
    assert client.query_df("SELECT 1 a, 'x' b").to_dict("records") == [{"a": 1, "b": "x"}]
    p = client.query_polars("SELECT 'x' b")
    assert p["b"].to_list() == ["x"]


def test_stream_into_pyarrow_reader(client):
    with client.query_arrow_stream("SELECT number FROM numbers(10)") as s:
        assert pa.RecordBatchReader.from_stream(s).read_all().num_rows == 10


def test_stream_iter_and_schema(client):
    with client.query_arrow_stream("SELECT number n FROM numbers(10)",
                                   settings={"max_block_size": 3}) as s:
        assert s.schema.names == ["n"]
        assert sum(b.num_rows for b in s) == 10


def test_view_strings(client):
    t = client.query_arrow("SELECT repeat('x', 20) s", strings="view")
    assert t.schema.field("s").type == pa.string_view()
    with pytest.raises(chconn.UsageError, match="'binary'"):
        client.query_arrow("SELECT 1", strings="bytes")


def test_invalid_utf8_names_column_and_option(client):
    for q in ["unhex('ff')", "toLowCardinality(unhex('ff'))", "[unhex('ff')]"]:
        with pytest.raises(chconn.UnsupportedError, match='column `bad_s`.*strings="binary"'):
            client.query_arrow(f"SELECT {q} bad_s")
    with pytest.raises(chconn.UnsupportedError, match='column `bad_s`.*strings="binary"'):
        client.query("SELECT unhex('ff') bad_s")


BINARY = ("SELECT unhex('ff00') s, if(number = 1, NULL, unhex('fe')) n, [unhex('fd'), ''] a, "
          "map(unhex('fc'), unhex('fb')) m, tuple(unhex('fa')) t, toLowCardinality(unhex('f9')) lc, "
          "toInt128(-7) i, CAST('x', 'Enum8(\\'x\\' = 1)') e FROM numbers(2)")


def test_binary_strings(client):
    t = client.query_arrow(BINARY, strings="binary")
    b = pa.large_binary()
    ty = {f.name: f.type for f in t.schema}
    assert ty["s"] == ty["n"] == ty["a"].value_type == b
    assert ty["m"].key_type == ty["m"].item_type == ty["t"].field(0).type == b
    assert ty["lc"] == pa.dictionary(pa.int32(), b)
    # Text by its nature stays text.
    assert ty["i"] == pa.large_string() and ty["e"].value_type == pa.string()
    want = {"s": b"\xff\0", "n": b"\xfe", "a": [b"\xfd", b""], "m": [(b"\xfc", b"\xfb")],
            "t": {"1": b"\xfa"}, "lc": b"\xf9", "i": "-7", "e": "x"}
    assert t.to_pylist() == [want, want | {"n": None}]


def test_binary_strings_leave_json_text(tclient, need):
    need(25, 3, "JSON")
    t = tclient.query_arrow("SELECT '{\"a\":1}'::JSON j, 'x'::Variant(String, UInt8) v, 1::Dynamic d",
                            strings="binary")
    assert [f.type for f in t.schema] == [pa.large_string()] * 3


def test_binary_strings_in_frames(client):
    pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    q = "SELECT unhex('ff') s, toLowCardinality(unhex('fe')) lc"
    assert client.query_df(q, strings="binary").to_dict("records") == [{"s": b"\xff", "lc": b"\xfe"}]
    df = client.query_polars(q, strings="binary", low_cardinality="values")
    assert df.schema == {"s": pl.Binary, "lc": pl.Binary} and df.rows() == [(b"\xff", b"\xfe")]


def test_binary_strings_of_many_blocks(client):
    q = "SELECT if(number % 3 = 0, '', reverse(toString(number))) s FROM numbers(100000)"
    want = client.query_arrow(q)["s"].cast(pa.large_binary())
    assert client.query_arrow(q, strings="binary")["s"].to_pylist() == want.to_pylist()


LOW = ("SELECT toLowCardinality(toString(number % 3)) s, "
       "toLowCardinality(if(number % 2 = 0, NULL, 'v' || toString(number % 3))) n, "
       "toLowCardinality(toFixedString(toString(number % 3), 2)) f, "
       "[s, 'a string of more than 12 bytes'] a, map(s, n) m, tuple(n, 1) t FROM numbers(1000)")


@pytest.mark.parametrize("strings, ty", [("utf8", pa.large_string()), ("view", pa.string_view()),
                                         ("binary", pa.large_binary())])
def test_low_cardinality_as_values(client, strings, ty):
    d = client.query_arrow(LOW, strings=strings)
    v = client.query_arrow(LOW, strings=strings, low_cardinality="values")
    assert v.to_pylist() == d.to_pylist()
    assert [v.schema.field(n).type for n in "snf"] == [ty, ty, pa.binary(2)]
    assert v.schema.field("a").type.value_type == ty
    assert (v.schema.field("m").type.key_type, v.schema.field("m").type.item_type) == (ty, ty)
    assert v.schema.field("t").type.field(0).type == ty
    assert v.schema.field("n").metadata[b"chconn:type"] == b"LowCardinality(Nullable(String))"
    assert client.query_arrow(LOW, low_cardinality="dictionary", strings=strings).equals(d)


@pytest.mark.parametrize("ty", ["String", "FixedString(2)"])
@pytest.mark.parametrize("value, rows", [
    ("NULL", 3), ("NULL", 0), ("'b'", 4), ("''", 2), ("if(number % 2 = 0, NULL, '')", 4),
    ("[NULL, '', 'b', 'c'][number % 4 + 1]", 20_000)])
def test_null_is_not_in_the_dictionary(client, ty, value, rows):
    pd = pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    low = f"CAST({value} AS LowCardinality(Nullable({ty})))"
    q = f"SELECT number n, {low} v FROM numbers({rows})"
    many = {"max_block_size": 6000}
    want = [r[1] for r in client.query(q, settings=many).result_rows]
    t = client.query_arrow(q, settings=many)
    assert t["v"].to_pylist() == want == client.query_arrow(q, low_cardinality="values")["v"].to_pylist()
    for c in t["v"].chunks:
        c.validate(full=True)
        d = c.dictionary.to_pylist()
        assert len(set(d)) == len(d) and c.indices.null_count == c.null_count
    df = client.query_df(q, settings=many)
    assert isinstance(df["v"].dtype, pd.CategoricalDtype) or rows == 0
    assert [None if pd.isna(x) else x for x in df["v"]] == want
    p = client.query_polars(q, settings=many)["v"]
    assert (p if ty.startswith("Fixed") else p.cast(pl.String)).to_list() == want
    if rows:
        nested = f"SELECT [v, NULL, ''] a, map('k', v) m, tuple(v, 1) t FROM ({q})"
        got = client.query_arrow(nested, settings=many)
        assert got["a"].to_pylist() == [r[0] for r in client.query(nested, settings=many).result_rows]
        assert got["m"].to_pylist() == [[("k", x)] for x in want]
        assert [r["1"] for r in got["t"].to_pylist()] == want
        client.query_df(nested, settings=many)


def test_low_cardinality_option_everywhere(client):
    pd = pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    q = "SELECT toLowCardinality('x') s"
    assert isinstance(client.query_df(q)["s"].dtype, pd.CategoricalDtype)
    assert not isinstance(client.query_df(q, low_cardinality="values")["s"].dtype, pd.CategoricalDtype)
    assert client.query_polars(q, low_cardinality="values").schema == {"s": pl.String}
    with client.query_arrow_stream(q, low_cardinality="values") as s:
        assert s.schema.field("s").type == pa.large_string()
    assert client.query_arrow(q + " WHERE 0", low_cardinality="values").schema.field("s").type == pa.large_string()
    with pytest.raises(chconn.UsageError, match="low_cardinality must be"):
        client.query_arrow(q, low_cardinality="plain")


def test_parameters_formatted(client):
    t = client.query_arrow("SELECT has({a:Array(String)}, 'it''s') a, {d:Date} d, {b:Bool} b, "
                           "{s:String} s",
                           parameters={"a": ["x", "it's"], "d": date(2024, 2, 29), "b": True,
                                       "s": "plain"})
    assert t.to_pylist() == [{"a": 1, "d": date(2024, 2, 29), "b": True, "s": "plain"}]


def test_close_mid_stream_cancels_and_settles(client, url):
    qid = f"chpy-{uuid.uuid4()}"
    s = client.query_arrow_stream("SELECT number FROM system.numbers", query_id=qid,
                                  settings={"max_block_size": 1000})
    next(iter(s))
    s.close()
    # Another client: this one's pool would settle the connection on reuse.
    with chconn.Client(url) as other:
        assert other.command(f"SELECT count() FROM system.processes WHERE query_id = '{qid}'") == 0
    assert client.command("SELECT 1") == 1


def test_stored_nulls_of_every_nullable_scalar(client, table_name):
    # A stored NULL holds the type's zero, which need not be a valid value
    # (an enum without 0, say).
    cols = {"e8": ("Nullable(Enum8('a' = 1))", "'a'"),
            "e16": ("Nullable(Enum16('b' = 1000))", "'b'"),
            "d": ("Nullable(Date)", "'2024-01-02'"),
            "d32": ("Nullable(Date32)", "'1900-01-01'"),
            "t": ("Nullable(DateTime('UTC'))", "'2024-01-01 00:00:00'"),
            "t64": ("Nullable(DateTime64(7, 'UTC'))", "'2024-01-01 00:00:00.1234567'"),
            "dec": ("Nullable(Decimal(10, 2))", "'1.5'"),
            "dec38": ("Nullable(Decimal(38, 5))", "'2.5'"),
            "u": ("Nullable(UUID)", "'61f0c404-5cb3-11e7-907b-a6006ad3dba0'"),
            "ip4": ("Nullable(IPv4)", "'1.2.3.4'"),
            "ip6": ("Nullable(IPv6)", "'::1'"),
            "fs": ("Nullable(FixedString(2))", "'ab'"),
            "b": ("Nullable(Bool)", "true"),
            "s": ("Nullable(String)", "'x'"),
            "lc": ("LowCardinality(Nullable(String))", "'y'")}
    decl = "i UInt8, " + ", ".join(f"{k} {t}" for k, (t, _) in cols.items())
    data = f"(0{', NULL' * len(cols)}), (1, {', '.join(v for _, v in cols.values())})"

    def lit(text):
        return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"

    # format(Values, ...) parses as an INSERT does: a NULL stores the zero.
    client.command(f"CREATE TABLE {table_name} ENGINE = Memory AS "
                   f"SELECT * FROM format(Values, {lit(decl)}, {lit(data)})")
    rows = client.query_arrow(f"SELECT * FROM {table_name} ORDER BY i").to_pylist()
    assert all(v is None for k, v in rows[0].items() if k != "i")
    assert rows[1]["e8"] == "a" and rows[1]["e16"] == "b" and rows[1]["dec"] == Decimal("1.50")
    assert rows[1]["lc"] == "y" and rows[1]["fs"] == b"ab"


def test_closed_stream_is_not_a_silent_end(client):
    s = client.query_arrow_stream("SELECT number FROM numbers(100000)",
                                  settings={"max_block_size": 1000})
    it = iter(s)
    next(it)
    s.close()
    with pytest.raises(chconn.Error, match="closed"):
        list(it)


def test_nested(client):
    t = client.query_arrow("SELECT [1, 2] a, [[], ['x', NULL]] aa, map('k', 1) m, "
                           "tuple(1, 'z')::Tuple(n UInt8, s String) tn, (1, 'z') tu, "
                           "[(1, map('a', [1]))] deep FROM numbers(2)")
    r = t.to_pylist()[0]
    assert r["a"] == [1, 2] and r["aa"] == [[], ["x", None]]
    assert r["m"] == [("k", 1)] and r["tn"] == {"n": 1, "s": "z"} and r["tu"] == {"1": 1, "2": "z"}
    assert t.schema.field("a").type == pa.large_list(pa.uint8())
    assert r["deep"] == [{"1": 1, "2": [("a", [1])]}]


def test_nested_empty_and_nullable_inner(client):
    t = client.query_arrow("SELECT emptyArrayUInt8() a, [NULL, 1]::Array(Nullable(UInt8)) b")
    assert t.to_pylist() == [{"a": [], "b": [None, 1]}]


def test_nested_children_reuse_scalar_conversions(client):
    t = client.query_arrow(
        "SELECT [toLowCardinality('a'), toLowCardinality('b')] lc, "
        "['x']::Array(Enum8('x' = 1)) e, "
        "[toDateTime('2024-01-01 00:00:00', 'UTC')] dt, "
        "map(toLowCardinality('k'), toDecimal32(1.5, 2)) m, "
        "tuple(CAST(NULL AS Nullable(String)), toUUID('61f0c404-5cb3-11e7-907b-a6006ad3dba0')) tu")
    r = t.to_pylist()[0]
    assert r["lc"] == ["a", "b"] and r["e"] == ["x"]
    assert r["dt"][0].isoformat() == "2024-01-01T00:00:00+00:00"
    assert r["m"] == [("k", Decimal("1.50"))]
    assert r["tu"]["1"] is None
    assert t.schema.field("tu").type.field("1").nullable
    assert t.schema.field("m").type.key_field.nullable is False
    assert t.schema.field("lc").metadata[b"chconn:type"] == b"Array(LowCardinality(String))"


def test_nested_many_rows_and_empty_result(client):
    t = client.query_arrow("SELECT range(number) a, map(number, toString(number)) m "
                           "FROM numbers(5000)", settings={"max_block_size": 1000})
    rows = t.to_pylist()
    assert rows[4999]["a"] == list(range(4999)) and rows[7]["m"] == [(7, "7")]
    t = client.query_arrow("SELECT [1] a, map(1, 2) m, (1, 2) t FROM numbers(0)")
    assert t.num_rows == 0 and t.schema.field("m").type == pa.map_(pa.uint8(), pa.uint8())


def test_nested_unsupported_type(client):
    with pytest.raises(chconn.UnsupportedError, match="AggregateFunction"):
        client.query_arrow("SELECT [initializeAggregation('sumState', number)] FROM numbers(0)")


def test_datetime64_past_nanoseconds(client):
    # Arrow holds DateTime64(7) and (8) as nanoseconds, the years 1677 to 2262.
    for p in (7, 8):
        ok = f"SELECT toDateTime64('2262-04-11 00:00:00', {p}, 'UTC') AS x"
        assert client.query_arrow(ok).num_rows == 1
        for day in ("1600-01-01", "2290-01-01"):
            sql = f"SELECT toDateTime64('{day} 00:00:00', {p}, 'UTC') AS x"
            got = str(client.query(sql).result_rows[0][0].date())
            if day.startswith("1600") and got == "1900-01-01":
                continue  # as older servers read it
            assert got == day
            with pytest.raises(chconn.UnsupportedError, match="column `x` has a .*1677 to 2262"):
                client.query_arrow(sql)
        nullable = f"SELECT CAST(NULL AS Nullable(DateTime64({p}, 'UTC'))) AS x"
        assert client.query_arrow(nullable)["x"].to_pylist() == [None]


@pytest.mark.parametrize("bad, why", [
    ("unhex('ff')", "UTF-8"),
    ("toLowCardinality(unhex('ff'))", "UTF-8"),
    ("toDateTime64('2290-01-01 00:00:00', 7, 'UTC')", "1677 to 2262"),
    ("CAST(tuple(unhex('ff')) AS Variant(Tuple(String), UInt8))", "UTF-8"),
])
@pytest.mark.parametrize("wrap", ["{}", "[{0}, {0}]"])
def test_a_value_arrow_cannot_hold_names_its_column_and_no_row(tclient, bad, why, wrap):
    """The place in a block, a list or a dictionary is not the result's row."""
    sql = f"SELECT number, {wrap.format(bad)} AS x FROM numbers(3) SETTINGS max_block_size = 1"
    with pytest.raises(chconn.UnsupportedError, match=f"column `x` has a .*{why}") as e:
        tclient.query_arrow(sql)
    assert " row " not in str(e.value).split(";")[0]
