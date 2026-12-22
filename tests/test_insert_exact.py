"""Values are stored exactly as given, or refused with an error naming the
column and row: checked against the server's own view of what it holds."""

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
])
def test_unordered_values_are_refused_where_order_matters(client, table_name, ty, v, msg):
    client.command(f"CREATE TABLE {table_name} (k UInt8, v {ty}) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=f"column `v`, row 0: .*{msg}"):
        client.insert(table_name, [(0, v)], column_names=["k", "v"])
