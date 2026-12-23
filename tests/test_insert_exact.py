"""Values are stored exactly as given, or refused with an error naming the
column and row: checked against the server's own view of what it holds."""

import ipaddress
from collections import UserDict
from datetime import date, datetime, timedelta, tzinfo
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
