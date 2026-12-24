"""JSON values are stored as given, or refused: checked against the
server's own reading of the same JSON text."""

import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

import chconn


def json_of(c, table, k=0):
    return c.command(f"SELECT toJSONString(j) FROM {table} WHERE k = {k}",
                     settings={"output_format_json_quote_64bit_integers": 0,
                               "output_format_json_quote_decimals": 0})


def test_a_value_with_paths_below_keeps_both(tclient, table_name):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(a UInt32)) ENGINE = Memory")
    tclient.command(f"""INSERT INTO {table_name} VALUES (0, '{{"a":7,"a.b":5,"x":{{"y":1,"y.z":[2]}}}}')""")
    want = {"a": 7, "a.b": 5, "x": {"y": 1, "y.z": [2]}}
    assert tclient.query(f"SELECT j FROM {table_name}").first_row == (want,)
    text = tclient.query_arrow(f"SELECT j FROM {table_name}").column("j")[0].as_py()
    assert json.loads(text) == want
    theirs = json_of(tclient, table_name)
    # Back unchanged, from the dict and from the text.
    tclient.insert(table_name, [(1, want), (2, text)], column_names=["k", "j"])
    pa = pytest.importorskip("pyarrow")
    tclient.insert_arrow(table_name, pa.table({"k": [3], "j": [text]}))
    for k in (1, 2, 3):
        assert json_of(tclient, table_name, k) == theirs


@pytest.mark.parametrize("text", [
    '{"a":1,"a":2}', '{"a":{"x":1},"a":{"y":2}}', '{"a.b":1,"a":{"b":2}}', '{"a":1e400}', '{"a":[-1e309]}', '{"a":NaN}',
    '{"a":Infinity}', '{"a":-Infinity}', '{"a":"\\ud800"}', '{"a":1} x', '{"b":[{"c":1,"c":2}]}',
])
def test_json_text_the_server_refuses_is_refused(tclient, table_name, server_version, text):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON) ENGINE = Memory")
    if server_version >= (25, 1) or text != '{"a":{"x":1},"a":{"y":2}}':  # 24.8 merges them
        with pytest.raises(chconn.ServerError):
            tclient.command(f"INSERT INTO {table_name} SELECT 0, {{t:String}}",
                            parameters={"t": text})
    with pytest.raises(chconn.UsageError, match="column `j`, row 0"):
        tclient.insert(table_name, [(0, text)], column_names=["k", "j"])
    pa = pytest.importorskip("pyarrow")
    with pytest.raises(chconn.UsageError, match="column `j`, row 0"):
        tclient.insert_arrow(table_name, pa.table({"k": [0], "j": [text]}))
    assert tclient.command(f"SELECT count() FROM {table_name}") == 0


def test_a_bom_is_skipped_as_the_server_does(tclient, table_name):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON) ENGINE = Memory")
    tclient.command(f"INSERT INTO {table_name} SELECT 0, {{t:String}}",
                    parameters={"t": '\ufeff{"a":1}'})
    tclient.insert(table_name, [(1, '\ufeff{"a":1}')], column_names=["k", "j"])
    assert json_of(tclient, table_name, 1) == json_of(tclient, table_name, 0)


@pytest.mark.parametrize("ty, text, want", [
    ("Decimal(40, 2)", '{"d":1.25}', Decimal("1.25")),
    ("Decimal(40, 20)", '{"d":0.12345678901234567891}', Decimal("0.12345678901234567891")),
    ("Decimal(18, 3)", '{"d":-12}', Decimal(-12)),
    ("Array(Decimal(9, 1))", '{"d":[0.1,0.2,3]}', [Decimal("0.1"), Decimal("0.2"), Decimal(3)]),
    ("Nullable(Decimal(76, 70))", '{"d":1.' + "0" * 69 + '1}', Decimal("1." + "0" * 69 + "1")),
])
def test_a_decimal_path_takes_the_number_written(tclient, table_name, ty, text, want):
    """Exactly: the server reads the number as a Float64 first."""
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(d {ty})) ENGINE = Memory")
    tclient.insert(table_name, [(1, text)], column_names=["k", "j"])
    pa = pytest.importorskip("pyarrow")
    tclient.insert_arrow(table_name, pa.table({"k": [2], "j": [text]}))
    got = [r[0] for r in tclient.query(f"SELECT j.d FROM {table_name} ORDER BY k").result_rows]
    assert got == [want, want]


@pytest.mark.parametrize("ty, text", [
    ("Decimal(18, 3)", '{"d":-12}'),
    ("DateTime64(3, 'UTC')", '{"d":1700000000}'),
    ("DateTime64(3, 'UTC')", '{"d":1700000000.123}'),
    ("DateTime64(6, 'UTC')", '{"d":-1.5}'),
    ("Tuple(DateTime64(3, 'UTC'), Int64)", '{"d":[1700000000,2]}'),
    ("Tuple(x DateTime64(3, 'UTC'), y Int64)", '{"d":[1700000000,2]}'),
    ("Tuple(x DateTime64(3, 'UTC'), y Int64)", '{"d":{"y":2,"x":1700000000}}'),
    ("Array(Tuple(DateTime64(3, 'UTC'), String))", '{"d":[[1700000000,"x"]]}'),
    ("Map(String, DateTime64(3, 'UTC'))", '{"d":{"k":1700000000}}'),
    ("JSON(t DateTime64(3, 'UTC'))", '{"d":{"t":1700000000}}'),
    ("Array(JSON(t DateTime64(3, 'UTC')))", '{"d":[{"t":1700000000}]}'),
    ("Array(JSON(t.u Tuple(DateTime64(3, 'UTC'))))", '{"d":[{"t":{"u":[1700000000]}}]}'),
    ("Tuple(Decimal(20, 2))", '{"d":[1.10]}'),
    ("Array(JSON(t Decimal(20, 2)))", '{"d":[{"t":1.10}]}'),
])
@pytest.mark.parametrize("settings", [None, {"input_format_read_datetime_number_as_raw_value": 1}])
def test_typed_paths_read_json_numbers_as_the_server(tclient, table_name, server_version, ty, text,
                                                     settings):
    """An integer at a DateTime64 path is seconds on 24.8 and on 26.8 (where a
    setting can make it ticks), and ticks from 25.8 to 26.7."""
    if settings and server_version < (26, 8):
        pytest.skip("the setting is newer")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(d {ty})) ENGINE = Memory")
    tclient.command(f"INSERT INTO {table_name} SELECT 0, {{t:String}}", parameters={"t": text},
                    settings=settings)
    tclient.insert(table_name, [(1, text)], column_names=["k", "j"], settings=settings)
    pa = pytest.importorskip("pyarrow")
    tclient.insert_arrow(table_name, pa.table({"k": [2], "j": [text]}), settings=settings)
    theirs = json_of(tclient, table_name, 0)
    assert json_of(tclient, table_name, 1) == theirs
    assert json_of(tclient, table_name, 2) == theirs


@pytest.mark.parametrize("ty, text", [
    ("Decimal(40, 2)", '{"d":1.255}'),
    ("Decimal(9, 2)", '{"d":12345678}'),
    ("DateTime64(3, 'UTC')", '{"d":1700000000.1234}'),
])
def test_typed_paths_refuse_numbers_they_cannot_hold(tclient, table_name, ty, text):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(d {ty})) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="path d"):
        tclient.insert(table_name, [(1, text)], column_names=["k", "j"])


def test_a_decimal_path_round_trips_through_arrow_text(tclient, table_name):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(d Decimal(40, 2))) "
                    "ENGINE = Memory")
    tclient.insert(table_name, [(0, {"d": Decimal("1.25")})], column_names=["k", "j"])
    t = tclient.query_arrow(f"SELECT k + 1 k, j FROM {table_name}")
    tclient.insert_arrow(table_name, t)
    assert tclient.query(f"SELECT j FROM {table_name} WHERE k = 1").first_row == \
        ({"d": Decimal("1.25")},)


@pytest.mark.parametrize("key", ["UInt8", "Date", "Bool", "FixedString(1)", "Enum8('1' = 1)"])
def test_the_server_has_no_typed_map_path_with_other_keys_than_strings(tclient, table_name, key):
    """So a key of JSON text at such a path is always the string it is."""
    with pytest.raises(chconn.ServerError, match="key type not String"):
        tclient.command(f"CREATE TABLE {table_name} (j JSON(m Map({key}, String))) ENGINE = Memory")


@pytest.mark.parametrize("key", ["String", "LowCardinality(String)"])
def test_a_typed_map_path_goes_back_as_json_text(tclient, table_name, key):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(m Map({key}, UInt8))) "
                    "ENGINE = Memory")
    row = {"m": {"1": 1, "true": 2}}
    tclient.insert(table_name, [(0, row)], column_names=["k", "j"])
    tclient.insert_arrow(table_name, tclient.query_arrow(f"SELECT k, j FROM {table_name}"))
    assert tclient.query(f"SELECT j FROM {table_name}").result_rows == [(row,)] * 2


def test_a_null_in_the_values_of_a_dictionary_leaves_its_path_out(tclient, table_name):
    pa = pytest.importorskip("pyarrow")
    tclient.command(f"CREATE TABLE {table_name} (j JSON) ENGINE = Memory")
    names = pa.DictionaryArray.from_arrays(pa.array([1, 0, None], pa.int8()), ["a", None])
    data = pa.StructArray.from_arrays([names, pa.nulls(3), pa.array([1, 2, 3])], ["d", "n", "x"])
    tclient.insert_arrow(table_name, pa.table({"j": data}))
    assert tclient.query(f"SELECT j FROM {table_name}").result_rows == \
        [({"x": 1},), ({"d": "a", "x": 2},), ({"x": 3},)]
    lists = pa.ListArray.from_arrays([0, 1, 2, 3], names)
    with pytest.raises(chconn.UsageError, match="row 0: .*a list holds a null"):
        tclient.insert_arrow(table_name, pa.table({
            "j": pa.StructArray.from_arrays([lists], ["l"])}))


def test_a_wide_row_that_gives_a_path_twice_is_refused(tclient, table_name):
    pa = pytest.importorskip("pyarrow")
    tclient.command(f"CREATE TABLE {table_name} (j JSON) ENGINE = Memory")
    n = 300
    wide = {f"p{i}": i for i in range(n)}
    for at in (0, 31, 32, n - 1):
        text = json.dumps(wide)[:-1] + f', "p{at}": 1}}'
        with pytest.raises(chconn.UsageError, match=f'row 0: .*key "p{at}" given twice'):
            tclient.insert(table_name, [{"j": text}])
        # The same path, dotted and nested.
        twice = {**wide, f"o{at}.x": 1, f"o{at}": {"x": 2}}
        with pytest.raises(chconn.UsageError, match=f"row 0: JSON path o{at}.x is given twice"):
            tclient.insert_arrow(table_name, pa.table({"j": pa.array([twice])}))
    tclient.insert(table_name, [{"j": json.dumps(wide)}])
    tclient.insert_arrow(table_name, pa.table({"j": pa.array([wide])}))
    assert tclient.query(f"SELECT j FROM {table_name}").result_rows == [(wide,), (wide,)]


def test_a_typed_tuple_path_takes_an_object_by_name(tclient, table_name):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(t Tuple(x UInt8, y String))) "
                    "ENGINE = Memory")
    text = '{"t":{"y":"b","x":1}}'
    tclient.command(f"INSERT INTO {table_name} SELECT 0, {{t:String}}", parameters={"t": text})
    tclient.insert(table_name, [(1, text), (2, {"t": {"y": "b", "x": 1}})],
                   column_names=["k", "j"])
    theirs = json_of(tclient, table_name, 0)
    assert json_of(tclient, table_name, 1) == theirs and json_of(tclient, table_name, 2) == theirs
    for bad in ['{"t":{"x":1}}', '{"t":{"x":1,"y":"b","z":2}}']:
        with pytest.raises(chconn.UsageError, match="path t"):
            tclient.insert(table_name, [(3, bad)], column_names=["k", "j"])


PARTIAL = "type_json_use_partial_match_to_skip_paths_by_regexp"


def has_partial(c):
    return c.command(f"SELECT count() FROM system.settings WHERE name = '{PARTIAL}'")


@pytest.mark.parametrize("settings", [None, {PARTIAL: 0}])
def test_skip_regexp_matches_as_the_server_does(tclient, table_name, settings):
    if settings and not has_partial(tclient):
        pytest.skip("the server lacks the setting")
    ty = "JSON(SKIP REGEXP 'b', SKIP REGEXP '^x\\\\.y$')"
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j {ty}) ENGINE = Memory")
    text = '{"abc":3,"b":1,"c":2,"x":{"y":1,"yy":2},"q":{"b":4}}'
    tclient.command(f"INSERT INTO {table_name} SELECT 0, {{t:String}}", parameters={"t": text},
                    settings=settings)
    tclient.insert(table_name, [(1, text), (2, json.loads(text))], column_names=["k", "j"],
                   settings=settings)
    theirs = json_of(tclient, table_name, 0)
    assert json_of(tclient, table_name, 1) == theirs
    assert json_of(tclient, table_name, 2) == theirs


def test_paths_past_max_dynamic_paths_go_in_the_shared_data(tclient, table_name):
    pa = pytest.importorskip("pyarrow")
    # 150 rows of 100 paths each: 15,000 paths, more than a block can list.
    rows = [{f"p{r}_{i}": r * 100 + i for i in range(100)} for r in range(150)]
    tclient.command(f"CREATE TABLE {table_name} (k UInt32, j JSON) ENGINE = Memory")
    ks = pa.array(range(150), pa.uint32())
    for data in ([(k, r) for k, r in enumerate(rows)],
                 pa.table({"k": ks, "j": [json.dumps(r) for r in rows]}),
                 pa.table({"k": ks, "j": pa.array(rows)})):
        tclient.command(f"TRUNCATE TABLE {table_name}")
        if isinstance(data, list):
            tclient.insert(table_name, data, column_names=["k", "j"])
        else:
            tclient.insert_arrow(table_name, data)
        got = tclient.query(f"SELECT toJSONString(j) FROM {table_name} ORDER BY k",
                            settings={"output_format_json_quote_64bit_integers": 0}).result_rows
        assert [json.loads(r[0]) for r in got] == rows


def test_a_value_above_a_typed_path_is_kept_as_the_server_keeps_it(tclient, table_name):
    pa = pytest.importorskip("pyarrow")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(`a.b` UInt32)) ENGINE = Memory")
    tclient.command(f"""INSERT INTO {table_name} VALUES (0, '{{"a":3}}')""")
    tclient.insert(table_name, [(1, {"a": 3}), (2, '{"a":3}')], column_names=["k", "j"])
    tclient.insert_arrow(table_name, pa.table({"k": [3], "j": ['{"a":3}']}))
    rows = tclient.query(f"SELECT k + 10, j FROM {table_name}").result_rows
    assert {r[1]["a"] for r in rows} == {3} and rows[0][1] == {"a": 3, "a.b": 0}
    tclient.insert(table_name, rows, column_names=["k", "j"])
    tclient.insert_arrow(table_name, tclient.query_arrow(
        f"SELECT k + 20 AS kk, j FROM {table_name} WHERE k < 4").rename_columns(["k", "j"]))
    assert {json_of(tclient, table_name, k) for k in [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23]} \
        == {json_of(tclient, table_name, 0)}


@pytest.mark.parametrize("max_paths", [0, 1])
def test_blocks_past_max_dynamic_paths_keep_the_server_sound(tclient, table_name, max_paths):
    """An insert of several blocks whose rows have more paths than the type
    keeps: the paths past it go as shared data, which servers before 26.8
    need (they fail, or stop, on such blocks otherwise)."""
    pa = pytest.importorskip("pyarrow")
    n = 70_000  # two blocks
    tclient.command(f"CREATE TABLE {table_name} (k UInt32, j JSON(max_dynamic_paths={max_paths})) "
                    "ENGINE = MergeTree ORDER BY k")
    rows = [(k, {"a": k, f"b{k % 3}": "x"}) for k in range(n)]
    tclient.insert(table_name, rows, column_names=["k", "j"])
    tclient.insert_arrow(table_name, pa.table({
        "k": pa.array(range(n, 2 * n), pa.uint32()),
        "j": pa.array([{"a": k, f"b{k % 3}": "x"} for k in range(n, 2 * n)])}))
    got = tclient.query(f"SELECT count(), sum(j.a::Int64), countIf(j.b1::String = 'x'), "
                        f"max(length(JSONDynamicPaths(j))) FROM {table_name}").first_row
    assert got == (2 * n, (2 * n) * (2 * n - 1) // 2, len(range(1, 2 * n, 3)), max_paths)
    memory = tclient.command("SELECT value FROM system.metrics WHERE metric = 'MemoryTracking'")
    assert memory < 16 << 30


@pytest.mark.parametrize("ty, text", [
    ("JSON(a Array(JSON(SKIP REGEXP 'b')))", '{"a":[{"abc":1,"b":2,"x":3}]}'),
    ("JSON(a JSON(SKIP REGEXP 'b'))", '{"a":{"abc":1,"b":2,"x":3}}'),
    ("SimpleAggregateFunction(anyLast, JSON(SKIP REGEXP 'b'))", '{"abc":1,"b":2,"x":3}'),
    ("SimpleAggregateFunction(anyLast, JSON(a DateTime64(3, 'UTC')))", '{"a":1700000000}'),
])
@pytest.mark.parametrize("setting", [None, 0, 1])
def test_the_server_rules_reach_nested_types(tclient, table_name, ty, text, setting):
    if setting is not None and not has_partial(tclient):
        pytest.skip("the server lacks the setting")
    settings = None if setting is None else {PARTIAL: setting}
    plain = f"{table_name}_o"
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j {ty}) ENGINE = Memory")
    # The server's own reading is asked with the function's value type.
    value = ty.removeprefix("SimpleAggregateFunction(anyLast, ")
    value = value if value == ty else value[:-1]
    tclient.command(f"CREATE TABLE {plain} (k UInt8, j {value}) ENGINE = Memory")
    try:
        tclient.command(f"INSERT INTO {plain} SELECT 0, {{t:String}}", parameters={"t": text},
                        settings=settings)
        theirs = json_of(tclient, plain)
        tclient.insert(table_name, [(1, text)], column_names=["k", "j"], settings=settings)
        pa = pytest.importorskip("pyarrow")
        tclient.insert_arrow(table_name, pa.table({"k": [2], "j": [text]}), settings=settings)
        assert json_of(tclient, table_name, 1) == theirs
        assert json_of(tclient, table_name, 2) == theirs
    finally:
        tclient.command(f"DROP TABLE {plain}")


def test_an_insert_while_another_reads_its_source_keeps_the_rules_of_each(tclient, table_name):
    if not has_partial(tclient):
        pytest.skip("the server lacks the setting")
    pa = pytest.importorskip("pyarrow")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(SKIP REGEXP 'b')) ENGINE = Memory")
    batch = [pa.record_batch({"k": pa.array([k], pa.uint8()), "j": ['{"abc":1,"x":2}']})
             for k in range(2)]

    def batches():
        yield batch[0]
        tclient.insert(table_name, [(9, {"abc": 1})], column_names=["k", "j"],
                       settings={PARTIAL: 0})
        yield batch[1]

    tclient.insert_arrow(table_name, pa.RecordBatchReader.from_batches(batch[0].schema, batches()))
    assert [json.loads(json_of(tclient, table_name, k)) for k in (0, 1, 9)] == \
        [{"x": 2}, {"x": 2}, {"abc": 1}]


@pytest.mark.parametrize("ty", ["JSON(SKIP REGEXP 'b')", "JSON(d DateTime64(3, 'UTC'))"])
def test_the_limits_of_an_insert_are_not_those_of_the_rule_lookup(tclient, table_name, ty):
    tclient.command(f"CREATE TABLE {table_name} (j {ty}) ENGINE = Memory")
    for limits in [{"max_result_bytes": 1}, {"max_result_rows": 1, "limit": 0, "offset": 5}]:
        tclient.insert(table_name, [{"j": {"x": 1}}], settings=limits)
    assert tclient.command(f"SELECT count() FROM {table_name}") == 2


# Where RE2 and other engines part: ASCII classes, `$`, case folding, POSIX
# classes, escapes, and what is a class or a repetition at all.
PATHS = ["a", "A", "ab", "a1", "1", "12", "b", "é", "É", "\u0663", "a\u00a0b", "a b", "a\tb", "a\x0bb",
         "a\n", "\na", "a\nb", "k", "K", "\u212a", "s", "\u017f", "\u03c3", "\u03c2", "\u03a3", "ß", "ẞ",
         "_", "-", "[", "]", "a]", "&", "<", "a{,2}", "aa", "aaa", "x-y", "ab.c", "日本", "😀", "", ".",
         "a.b", "a{2", "a{02}", "\\", "a|b", "ab+", "^", "~", "b{start}", "@", "a0"]
SAME = [r"\w+", r"\W", r"\d+", r"\D", r"\s", r"\S+", r"[\w]", r"[^\w]", r"[\s-]", r"[^\S]", r"(?i)\w",
        r"(?i)[^\W]", r"(?i)[[:word:]]", r"(?i)[[:^alpha:]]", r"\ba\b", r"\bé", r"\B", r"^\B.\B$",
        "a$", "^a$", "(?m)a$", "(?m)^a", r"a\z", r"\Aa", ".", "(?s)a.b", "a.b", "^.$", "^..$",
        "[[:digit:]]+", "[[:^digit:]]", "[[:space:]]", "[[:alpha:]_]", "[^a]", "[^[:ascii:]]", "[]a]",
        "[^]a]", "[a-]", "[-a]", "^$", "^x*$", "[a-c]", "[日-本]", "(?i)A", "(?i)é", "(?i)k", "(?i)s", "(?i)σ", "(?i)ß",
        "(?i)[^k]", "(?i)[a-z]", "(?i:a)b", "a(?i)B|K", "(?-i)a", "(?U)a+", "a{2}", "a{2,}", "^a{1,2}$",
        "a*?b", "a{ 2 }", "(?:a|b)+", "(|a)*b", "a||b", "()", "", "(?P<n>a)", "(?<n>a)", r"\x61", r"\x{e9}", r"\.",
        r"\-", r"\[", r"\t", r"\v", r"\n", "日", "^😀$", "x-y", r"[\x{80}-\x{10ffff}]", "[:alpha:]",
        # What the regex crate has no syntax for, or reads in another way.
        r"\Qa.b\E", r"\Qa.b", r"\Qa|b\E", r"^\Qab\E+$", r"\Q\\E", r"\Q^", r"a\Q\E+", r"(?i)\QK\E", r"\Q日\E$",
        r"\Q[\E|\Qa{\E", r"\101", r"\07", r"\0", r"\60", r"[\101-\103]", r"\1010", "a{", "a{2", "^a{,2}$", "a{02}", "{",
        "^a{,2}?$", "[[]", "[a[]", "[a[b]", "[a[b]]", "[&&a]", "[a&&b]", "[a~~b]", "[--a]", "[]-a]", "[*--b]",
        "[a-b-c]", r"[\w-a]", r"[\d-]", r"[[:digit:]-a]", r"[^\[-\]]", r"\<", r"\>", r"\_", "(?P<n>a)(?P<n>b)", r"b{start}", r"\b{start}",
        r"^\C$", r"^\C\C$", r"^a\C+$", r"^a\Cb$"]
REFUSED = [r"\pL+", r"\p{Greek}", r"\PN", "[[:alpha:]\\pN]", r"a+\Q\E?", "(?)a", "(?i)ƛ", "(?i)[ɐ-ɿ]"]


@pytest.mark.parametrize("partial", [1, 0])
def test_skip_regexp_is_the_dialect_of_the_server(tclient, table_name, partial):
    settings = {PARTIAL: partial} if has_partial(tclient) else None
    for re in SAME + REFUSED:
        paths = PATHS + ["\u019b"] * (re in REFUSED)
        text = json.dumps({p: i for i, p in enumerate(paths)}, ensure_ascii=False)
        lit = re.replace("\\", "\\\\")
        tclient.command(f"CREATE OR REPLACE TABLE {table_name} (k UInt8, j JSON(SKIP REGEXP '{lit}')) "
                        "ENGINE = Memory")
        tclient.command(f"INSERT INTO {table_name} SELECT 0, {{t:String}}",
                        parameters={"t": text}, settings=settings)
        if re in REFUSED:
            with pytest.raises(chconn.UsageError, match="row 0: SKIP REGEXP .* as the server"):
                tclient.insert(table_name, [(1, text)], column_names=["k", "j"], settings=settings)
        else:
            tclient.insert(table_name, [(1, text)], column_names=["k", "j"], settings=settings)
            assert json_of(tclient, table_name, 1) == json_of(tclient, table_name, 0), re


D3 = datetime(2020, 1, 2, 3, 4, 5, 500_000, UTC)


@pytest.mark.parametrize("ty, v", [
    ("DateTime64(3, 'UTC')", D3),
    ("DateTime64(3, 'Asia/Tokyo')", D3),
    ("DateTime64(9)", D3),
    ("DateTime", D3.replace(microsecond=0)),
    ("Nullable(DateTime64(3))", D3),
    ("Array(DateTime64(3))", [D3]),
    ("Tuple(DateTime64(3), Date)", (D3, date(2020, 1, 2))),
    ("Map(String, DateTime64(3))", {"k": D3}),
    ("JSON(t DateTime64(3))", {"t": D3}),
    ("Date", date(2020, 2, 29)),
    ("Date32", date(1901, 1, 2)),
    ("Time", timedelta(hours=-100, seconds=-5)),
    ("Time64(3)", timedelta(hours=999, milliseconds=5)),
])
def test_dates_and_times_go_back_as_json_text(tclient, table_name, need, ty, v):
    pa = pytest.importorskip("pyarrow")
    if "Time" in ty.replace("DateTime", ""):
        need(25, 6, "Time")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(d {ty})) ENGINE = Memory")
    tclient.insert(table_name, [(0, {"d": v})], column_names=["k", "j"])
    text = tclient.query_arrow(f"SELECT j FROM {table_name}").column("j")[0].as_py()
    tclient.insert_arrow(table_name, pa.table({"k": [1], "j": [text]}))
    tclient.insert(table_name, [(2, text)], column_names=["k", "j"])
    rows = tclient.query(f"SELECT toJSONString(j) FROM {table_name}").result_rows
    assert len(rows) == 3 and len(set(rows)) == 1


@pytest.mark.parametrize("ty, text", [
    ("DateTime64(3)", "2020-07-01 01:02:03.25"),
    ("DateTime64(3)", "2020-07-01T01:02:03"),
    ("DateTime64(6, 'Europe/Berlin')", "2020-07-01 01:02:03"),
    ("DateTime('America/New_York')", "2020-01-01 01:02:03"),
    ("DateTime", "2020-01-01 01:02:03"),
])
@pytest.mark.parametrize("zone", [None, "Asia/Tokyo"])
def test_a_time_without_a_zone_is_in_the_column_s_as_on_the_server(tclient, table_name, ty, text,
                                                                   zone):
    settings = {"session_timezone": zone} if zone else None
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(d {ty})) ENGINE = Memory")
    text = json.dumps({"d": text})
    tclient.command(f"INSERT INTO {table_name} SELECT 0, {{t:String}}", parameters={"t": text},
                    settings=settings)
    tclient.insert(table_name, [(1, text)], column_names=["k", "j"], settings=settings)
    assert json_of(tclient, table_name, 1) == json_of(tclient, table_name, 0)


@pytest.mark.parametrize("ty, text", [
    ("DateTime64(3)", "2020-01-02T03:04:05.1234Z"),
    ("DateTime", "2020-01-02T03:04:05.5Z"),
    ("DateTime", "1960-01-02T03:04:05Z"),
    ("DateTime64(3)", "2020-02-30T00:00:00Z"),
    ("DateTime64(3)", "2020-01-02T24:00:00Z"),
    ("DateTime64(3)", "2020-01-02T03:04:05+0"),
    ("DateTime64(3)", "2020-01-02T03:04Z"),
    ("DateTime64(3)", "2020-01-02T03:04:05Z01:00"),
    ("DateTime", "2020-01-02T03:04:05Z01:00"),
    ("DateTime64(3)", "2020-01-02"),
    ("DateTime64(3)", "1577934245"),
    ("DateTime64(3)", "+020-01-02T03:04:05Z"),
    ("DateTime64(3, 'Europe/Berlin')", "2020-10-25 02:30:00"),
    ("DateTime64(3, 'Europe/Berlin')", "2020-03-29 02:30:00"),
    ("Date", "2020-01-02T00:00:00Z"),
    ("Date", "2020-13-02"),
    ("Date", "1960-01-02"),
    ("Date", "x"),
])
def test_other_strings_at_a_date_path_are_refused(tclient, table_name, ty, text):
    tclient.command(f"CREATE TABLE {table_name} (j JSON(d {ty})) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="column `j`, row 0: path d: "):
        tclient.insert(table_name, [{"j": json.dumps({"d": text})}])


@pytest.mark.parametrize("ty, text", [("Time", "00:00:01.5"), ("Time64(3)", "00:00:01.0005"),
                                      ("Time", "1000:00:00"), ("Time", "00:60:00"), ("Time", "5")])
def test_other_strings_at_a_time_path_are_refused(tclient, table_name, need, ty, text):
    need(25, 6, "Time")
    test_other_strings_at_a_date_path_are_refused(tclient, table_name, ty, text)


@pytest.mark.parametrize("ty", ["DateTime", "DateTime64(3)", "Decimal(9, 2)", "Decimal(20, 2)",
                                "Decimal(76, 2)", "Enum8('a' = 1)", "Time", "Time64(3)",
                                "Array(Decimal(20, 2))"])
def test_a_json_bool_is_no_time_decimal_or_enum(tclient, table_name, need, ty):
    if ty.startswith("Time"):
        need(25, 6, "Time")
    tclient.command(f"CREATE TABLE {table_name} (j JSON(d {ty})) ENGINE = Memory")
    text = '{"d":[true]}' if ty.startswith("Array") else '{"d":true}'
    with pytest.raises(chconn.ServerError):
        tclient.command(f"INSERT INTO {table_name} SELECT {{t:String}}", parameters={"t": text})
    with pytest.raises(chconn.UsageError, match="path d: expected .*, got bool"):
        tclient.insert(table_name, [{"j": text}])


def test_a_str_in_a_dict_is_no_date(tclient, table_name):
    """Only JSON text has no other way to give one."""
    tclient.command(f"CREATE TABLE {table_name} (j JSON(d Date)) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="path d: expected date, got str"):
        tclient.insert(table_name, [{"j": {"d": "2020-01-02"}}])


@pytest.mark.parametrize("ns, text", [
    (-(2**63), "1677-09-21T00:12:43.145224192Z"),
    (-(2**63) + 1, "1677-09-21T00:12:43.145224193Z"),
    (2**63 - 1, "2262-04-11T23:47:16.854775807Z"),
])
def test_the_bounds_of_datetime64_9_as_json_text(tclient, table_name, ns, text):
    tclient.command(f"CREATE TABLE {table_name} (j JSON(t DateTime64(9, 'UTC'))) ENGINE = Memory")
    tclient.insert(table_name, [('{"t":"%s"}' % text,)], column_names=["j"])
    assert tclient.command(f"SELECT reinterpretAsInt64(j.t) FROM {table_name}") == ns


@pytest.mark.parametrize("text", ["1677-09-21T00:12:43.145224191Z", "2262-04-11T23:47:16.854775808Z"])
def test_past_the_bounds_of_datetime64_9_is_refused(tclient, table_name, text):
    tclient.command(f"CREATE TABLE {table_name} (j JSON(t DateTime64(9, 'UTC'))) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="out of range"):
        tclient.insert(table_name, [('{"t":"%s"}' % text,)], column_names=["j"])


@pytest.mark.parametrize("ty, text", [
    ("JSON", '{"a":"{\\"b\\":1}"}'),
    ("Array(JSON)", '{"a":["{\\"b\\":1}"]}'),
])
def test_a_string_of_json_text_is_no_object(tclient, table_name, ty, text):
    pa = pytest.importorskip("pyarrow")
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, j JSON(a {ty})) ENGINE = Memory")
    with pytest.raises(chconn.ServerError):
        tclient.command(f"INSERT INTO {table_name} SELECT 0, {{t:String}}", parameters={"t": text})
    with pytest.raises(chconn.UsageError, match="column `j`, row 0: path a: expected"):
        tclient.insert(table_name, [(0, text)], column_names=["k", "j"])
    with pytest.raises(chconn.UsageError, match="column `j`, row 0: path a: expected"):
        tclient.insert_arrow(table_name, pa.table({"k": [0], "j": [text]}))
    # In a dict it is JSON text, as at the top.
    tclient.insert(table_name, [(0, json.loads(text))], column_names=["k", "j"])
    want = {"b": 1} if ty == "JSON" else [{"b": 1}]
    assert tclient.query(f"SELECT j FROM {table_name}").result_rows == [({"a": want},)]
