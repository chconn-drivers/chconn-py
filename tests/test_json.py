"""The JSON type: read as dicts and as JSON text in Arrow, inserted from
dicts, JSON text and Arrow, checked on the server."""

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from uuid import UUID

import pytest

import chconn


def test_rows_nest_dotted_paths(tclient):
    q = """SELECT '{"a":{"b":1,"c":[1,2]},"d":"x","e":[{"f":1},{"g":"y"}],"n":null}'::JSON j"""
    assert tclient.query(q).first_row == (
        {"a": {"b": 1, "c": [1, 2]}, "d": "x", "e": [{"f": 1}, {"g": "y"}]},)


def test_typed_paths_give_their_value_even_null(tclient):
    # An absent Enum path is its 0 value, which 24.8 cannot read unless it is a name.
    q = """SELECT CAST(s AS JSON(a.b UInt8, n Nullable(String), e Enum8('x' = 0, 'y' = 2),
             t DateTime64(3, 'UTC'))) j
           FROM (SELECT arrayJoin(['{"a":{"b":5},"e":"y","n":"v","z":1.5}', '{}']) s)"""
    rows = [r[0] for r in tclient.query(q).result_rows]
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    assert rows == [{"a": {"b": 5}, "e": "y", "n": "v", "t": epoch, "z": 1.5},
                    {"a": {"b": 0}, "e": "x", "n": None, "t": epoch}]


@pytest.mark.parametrize("max_paths", [0, 1, None])
def test_paths_in_shared_data_are_read(tclient, table_name, max_paths):
    ty = "JSON" if max_paths is None else f"JSON(max_dynamic_paths={max_paths})"
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j {ty}) ENGINE = Memory")
    docs = ['{"a":1,"b":{"c":"x","d":[1.5]},"e":"2020-01-02"}',
            '{"a":-2,"f":[{"g":true}],"h":{"i":{"j":18446744073709551615}}}', '{}']
    tclient.command(f"INSERT INTO {table_name} VALUES " +
                    ", ".join(f"({i}, '{d}')" for i, d in enumerate(docs)))
    got = [r[0] for r in tclient.query(f"SELECT j FROM {table_name} ORDER BY k").result_rows]
    assert got == [{"a": 1, "b": {"c": "x", "d": [1.5]}, "e": date(2020, 1, 2)},
                   {"a": -2, "f": [{"g": True}], "h": {"i": {"j": 2**64 - 1}}}, {}]
    t = tclient.query_arrow(f"SELECT j FROM {table_name} ORDER BY k")
    assert [json.loads(s) for s in t.column("j").to_pylist()] == [
        {"a": 1, "b": {"c": "x", "d": [1.5]}, "e": "2020-01-02"},
        {"a": -2, "f": [{"g": True}], "h": {"i": {"j": 2**64 - 1}}}, {}]


def test_arrow_gives_json_text(tclient):
    q = """SELECT CAST('{"a":{"b":1},"s":"q\\\\"\\\\u00e9","f":1.25}' AS JSON(t Nullable(UInt8))) j,
              CAST(NULL AS Nullable(UInt8)) n,
              [CAST('{"x":1}' AS JSON), CAST('{}' AS JSON)] arr"""
    t = tclient.query_arrow(q)
    assert str(t.schema.field("j").type) == "large_string"
    assert t.schema.field("j").metadata[b"chconn:type"] == b"JSON(t Nullable(UInt8))"
    assert json.loads(t.column("j")[0].as_py()) == {"a": {"b": 1}, "s": 'q"\u00e9', "f": 1.25,
                                                    "t": None}
    assert t.column("arr").to_pylist() == [['{"x":1}', "{}"]]
    assert str(tclient.query_arrow(q, strings="view").schema.field("j").type) == "string_view"
    assert json.loads(tclient.query_df(q)["j"][0])["a"] == {"b": 1}
    pl = pytest.importorskip("polars")
    p = tclient.query_polars(q)
    assert p["j"].dtype == pl.String
    assert p["j"].str.json_path_match("$.a.b")[0] == "1"


def test_json_text_matches_the_server(tclient):
    """Each value's JSON text is the server's toJSONString of it."""
    q = """SELECT CAST('{"i":-3,"u":18446744073709551615,"f":0.5,"big":5,"s":"x\\\\ty","w":2.0}'
              AS JSON(big Int128)) j"""
    ours = json.loads(tclient.query_arrow(q).column("j")[0].as_py())
    theirs = json.loads(tclient.command(f"SELECT toJSONString(j) FROM ({q})",
                                        settings={"output_format_json_quote_64bit_integers": 0}))
    assert ours == theirs


def test_empty_result(tclient):
    q = "SELECT CAST('{}' AS JSON) j FROM numbers(0)"
    assert tclient.query(q).result_rows == []
    assert tclient.query_arrow(q).num_rows == 0


# Inserts.


def server_rows(c, table):
    return c.query(f"SELECT k, toJSONString(j) FROM {table} ORDER BY k",
                   settings={"output_format_json_quote_64bit_integers": 0}).result_rows


def types_of(c, table, k, paths):
    return {p: c.command(f"SELECT dynamicType(j.{p}) FROM {table} WHERE k = {k}") for p in paths}


def test_insert_dicts_and_text_infers_as_the_ts_client(tclient, table_name):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON) ENGINE = Memory")
    now = datetime(2024, 5, 6, 7, 8, 9, 123456, tzinfo=UTC)
    rows = [
        (0, {"s": "x", "b": True, "i": -5, "u": 2**64 - 1, "f": 1.5, "t": now,
             "d": date(2020, 1, 2), "a": [1, 2], "m": [1, 2.5], "e": [],
             "o": {"p": {"q": 1}}, "n": None, "l": [{"x": 1}, {"y": "z"}],
             "dec": Decimal("1.50"), "uu": UUID(int=1), "big": 2**63}),
        (1, '{"s": "y", "o": {"p": {"q": 2}}}'),
        (2, {}),
    ]
    tclient.insert(table_name, rows, column_names=["k", "j"])
    got = dict(server_rows(tclient, table_name))
    assert json.loads(got[1]) == {"s": "y", "o": {"p": {"q": 2}}} and got[2] == "{}"
    assert types_of(tclient, table_name, 0, ["s", "b", "i", "u", "f", "t", "d", "a", "m", "e",
                                             "o.p.q", "l", "dec", "uu", "big"]) == {
        "s": "String", "b": "Bool", "i": "Int64", "u": "UInt64", "f": "Float64",
        "t": "DateTime64(6)", "d": "Date32", "a": "Array(Int64)", "m": "Array(Float64)",
        "e": "Array(String)", "o.p.q": "Int64",
        "l": "Array(JSON(max_dynamic_types=16, max_dynamic_paths=256))",
        "dec": "Decimal(3, 2)", "uu": "UUID", "big": "UInt64"}
    back = tclient.query(f"SELECT j FROM {table_name} WHERE k = 0").first_row[0]
    assert back["t"] == now.replace(tzinfo=None) or back["t"] == now
    assert back["l"] == [{"x": 1}, {"y": "z"}] and "n" not in back
    assert back["dec"] == Decimal("1.50") and back["big"] == 2**63 and back["e"] == []


def test_insert_typed_paths_skip_and_regexp(tclient, table_name):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(a.b UInt16, e Enum8('x' = 1, 'y' = 2), "
                    "n Nullable(String), SKIP s, SKIP REGEXP '^r[0-9]$', SKIP REGEXP 'z$')) "
                    "ENGINE = Memory")
    tclient.insert(table_name, [
        (0, {"a": {"b": 7, "c": 1}, "e": "y", "n": None, "s": {"t": 1}, "r1": 1, "r12": 2,
             "q": {"z": 3}, "w": 4}),
        (1, {"e": 2}),
    ], column_names=["k", "j"])
    got = [json.loads(s) for _, s in server_rows(tclient, table_name)]
    # 'z$' matches q.z anywhere in it when the server has the setting for
    # that (on by default), and as a whole path when it lacks it.
    partial = tclient.command("SELECT count() FROM system.settings WHERE name = "
                              "'type_json_use_partial_match_to_skip_paths_by_regexp'")
    q = {} if partial else {"q": {"z": 3}}
    assert got == [{"a": {"b": 7, "c": 1}, "e": "y", "n": None, "r12": 2, "w": 4, **q},
                   {"a": {"b": 0}, "e": "y", "n": None}]
    assert tclient.command(f"SELECT toTypeName(j.a.b) FROM {table_name} LIMIT 1") == "UInt16"


@pytest.mark.parametrize("max_paths", [0, 1, None])
def test_insert_into_shared_data(tclient, table_name, max_paths):
    ty = "JSON" if max_paths is None else f"JSON(max_dynamic_paths={max_paths})"
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j {ty}) ENGINE = Memory")
    docs = [{"a": 1, "b": {"c": "x"}, "d": [1.5]}, {"a": "s", "e": [{"f": 1}]}, {}]
    tclient.insert(table_name, list(enumerate(docs)), column_names=["k", "j"])
    assert [json.loads(s) for _, s in server_rows(tclient, table_name)] == docs
    assert tclient.command(f"SELECT groupArray(dynamicType(j.a)) FROM (SELECT j FROM {table_name} "
                           "ORDER BY k)") == ["Int64", "String", "None"]
    assert [r[0] for r in tclient.query(f"SELECT j FROM {table_name} ORDER BY k").result_rows] == docs


def test_odd_path_names(tclient, table_name):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON) ENGINE = Memory")
    doc = {"with space": 1, "é ü": "x", "": {"x": 2}, "a.b": 3, "q\"t": 4, "`b`": 5, "1": 6}
    tclient.insert(table_name, [(0, doc)], column_names=["k", "j"])
    paths = tclient.command(f"SELECT arraySort(JSONAllPaths(j)) FROM {table_name}")
    assert paths == sorted(["with space", "é ü", ".x", "a.b", "q\"t", "`b`", "1"])
    back = tclient.query(f"SELECT j FROM {table_name}").first_row[0]
    assert back == {"with space": 1, "é ü": "x", "": {"x": 2}, "a": {"b": 3}, "q\"t": 4,
                    "`b`": 5, "1": 6}


@pytest.mark.parametrize("bad, msg", [
    ({"a": [1, None]}, r"path a: \[1, None\] holds None"),
    ({"a": [1, "x"]}, "path a: .*mixes values of types Int64 and String"),
    ({"a": [{"x": 1}, 2]}, "mixes dicts and other values"),
    ({"a": 2**64}, "path a: .*out of the Int64 and UInt64 ranges"),
    ({"a": -1, "t": "x"}, "path t: .*expected int"),
    ({"e": "nope"}, "path e: .*'nope' is not a name of Enum8"),
    ({1: 2}, "a JSON key must be a str, not int"),
    ({"a.b": 1, "a": {"b": 2}}, "JSON path a.b is given twice"),
    ({"t": {"u": 1}}, ""),
    ("[1]", "not JSON text: JSON text that is not an object"),
    ("{nope", "not JSON text"),
    (5, "expected dict or str of a JSON object"),
    (None, "None"),
    ({"a": object()}, "path a: cannot infer a type for a object"),
])
def test_insert_errors_name_the_row_and_insert_nothing(tclient, table_name, bad, msg):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(t UInt8, e Enum8('x' = 1))) "
                    "ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=f"column `j`, row 1: .*{msg}"):
        tclient.insert(table_name, [(0, {"a": 1}), (1, bad)], column_names=["k", "j"])
    assert tclient.command(f"SELECT count() FROM {table_name}") == 0


def test_insert_array_of_json_and_tuple(tclient, table_name):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, a Array(JSON(x UInt8)), "
                    "t Tuple(n String, j JSON)) ENGINE = Memory")
    tclient.insert(table_name, [(0, [{"x": 1, "y": "z"}, '{"w": [1]}'], ("p", {"q": 1})),
                                (1, [], ("r", {}))], column_names=["k", "a", "t"])
    got = tclient.query(f"SELECT a, t FROM {table_name} ORDER BY k").result_rows
    assert got == [([{"x": 1, "y": "z"}, {"x": 0, "w": [1]}], ("p", {"q": 1})), ([], ("r", {}))]
    t = tclient.query_arrow(f"SELECT a, t FROM {table_name} ORDER BY k")
    assert t.column("a").to_pylist()[0] == ['{"x":1,"y":"z"}', '{"w":[1],"x":0}']
    tclient.insert_arrow(table_name, tclient.query_arrow(
        f"SELECT k + 10 k, a, t FROM {table_name}"))
    assert tclient.query(f"SELECT a, t FROM {table_name} WHERE k >= 10 ORDER BY k").result_rows == got


def test_insert_json_from_arrow(tclient, table_name):
    pa = pytest.importorskip("pyarrow")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(a.b UInt8, SKIP s)) "
                    "ENGINE = Memory")
    tclient.insert_arrow(table_name, pa.table({
        "k": [0, 1], "j": pa.array(['{"a":{"b":1},"c":"x","s":1}', "{}"], pa.string_view())}))
    struct = pa.array([{"a": {"b": 2, "c": [1, 2]}, "d": None, "s": "q", "t": 1.5, "l": [{"m": 1}]},
                       {"a": {"b": 3, "c": []}, "d": "w", "s": None, "t": None, "l": []}])
    tclient.insert_arrow(table_name, pa.table({"k": [2, 3], "j": struct}))
    got = [json.loads(s) for _, s in server_rows(tclient, table_name)]
    assert got == [{"a": {"b": 1}, "c": "x"}, {"a": {"b": 0}},
                   {"a": {"b": 2, "c": [1, 2]}, "t": 1.5, "l": [{"m": 1}]},
                   {"a": {"b": 3, "c": []}, "d": "w", "l": []}]
    assert types_of(tclient, table_name, 2, ["a.c", "t"]) == {"a.c": "Array(Int64)",
                                                             "t": "Float64"}
    assert types_of(tclient, table_name, 3, ["a.c", "l"]) == {
        "a.c": "Array(Int64)", "l": "Array(JSON(max_dynamic_types=16, max_dynamic_paths=256))"}
    # What query_arrow gives goes back as it came.
    tclient.insert_arrow(table_name, tclient.query_arrow(f"SELECT k + 10 k, j FROM {table_name}"))
    again = [json.loads(s) for k, s in server_rows(tclient, table_name) if k >= 10]
    assert again == got
    for src, msg in [(pa.array(['{"a":1}', None]), "row 1: .*NULL"),
                     (pa.array(['{"a":{"b":1}}', '{"a":{"b":300}}']), "row 1: .*300 is out of range"),
                     (pa.array(["{}", "[]"]), "row 1: not JSON text: JSON text that is not an object"),
                     (pa.array([1, 2]), "cannot insert Arrow Int64 into JSON")]:
        with pytest.raises(chconn.UsageError, match=f"column `j`.*{msg}"):
            tclient.insert_arrow(table_name, pa.table({"k": [20, 21], "j": src}))
    assert tclient.command(f"SELECT count() FROM {table_name}") == 8


def test_insert_json_from_dataframes(tclient, table_name):
    pd = pytest.importorskip("pandas")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON) ENGINE = Memory")
    tclient.insert_df(table_name, pd.DataFrame({"k": [0], "j": ['{"a": 1}']}))
    pl = pytest.importorskip("polars")
    tclient.insert_df(table_name, pl.DataFrame({"k": [1], "j": [{"a": 2, "b": "x"}]}))
    tclient.insert_df(table_name, tclient.query_polars(f"SELECT k + 10 k, j FROM {table_name}"))
    got = [json.loads(s) for _, s in server_rows(tclient, table_name)]
    assert got == [{"a": 1}, {"a": 2, "b": "x"}] * 2
