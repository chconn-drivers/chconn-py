import gc
import sys
from datetime import date, timedelta
from decimal import Decimal
from ipaddress import IPv4Address
from uuid import UUID

import pytest

import chconn

np = pytest.importorskip("numpy")


def test_numbers_have_their_width(client):
    types = {"Int8": "i1", "Int16": "i2", "Int32": "i4", "Int64": "i8", "UInt8": "u1", "UInt16": "u2",
             "UInt32": "u4", "UInt64": "u8", "Float32": "f4", "Float64": "f8", "Bool": "?"}
    q = ", ".join(f"CAST(number % 2 AS {t}) {t}" for t in types)
    got = client.query_np(f"SELECT {q} FROM numbers(5)")
    assert list(got) == list(types)
    for t, d in types.items():
        assert type(got[t]) is np.ndarray and got[t].dtype == np.dtype(d)
        assert got[t].tolist() == [0, 1, 0, 1, 0]


def test_extremes(client):
    got = client.query_np("SELECT -9223372036854775808 a, 18446744073709551615 b, nan c, -inf d")
    assert (got["a"][0], got["b"][0]) == (-2**63, 2**64 - 1)
    assert np.isnan(got["c"][0]) and got["d"][0] == -np.inf


def test_many_blocks(client):
    got = client.query_np("SELECT number n, if(number % 3 = 0, NULL, number) o, toString(number) s "
                          "FROM numbers(100000)", settings={"max_block_size": 7919})
    n = np.arange(100000, dtype="u8")
    assert (got["n"] == n).all() and got["s"].tolist() == [str(i) for i in range(100000)]
    assert (got["o"].mask == (n % 3 == 0)).all() and (got["o"].compressed() == n[n % 3 != 0]).all()


def test_nullable_numbers_are_masked(client):
    got = client.query_np("SELECT if(number = 1, NULL, toInt32(number)) i, "
                          "if(number = 1, NULL, (number = 2)::Bool) b, toNullable(1.5) f FROM numbers(3)")
    assert all(isinstance(a, np.ma.MaskedArray) for a in got.values())
    assert got["i"].tolist() == [0, None, 2] and got["i"].dtype == "i4"
    assert got["b"].tolist() == [False, None, True] and got["b"].dtype == bool
    # A mask whatever the values, as the type says.
    assert got["f"].mask.tolist() == [False] * 3


def test_dates(client):
    got = client.query_np(
        "SELECT toDate('2024-02-29') d, toDate32('1900-01-01') e, "
        "toDateTime('2024-01-01 09:00:00', 'Asia/Tokyo') t, "
        "toDateTime64('2024-01-01 00:00:00.12', 2, 'UTC') c, "
        "toDateTime64('2024-01-01 00:00:00.123456', 6, 'UTC') u, "
        "toDateTime64('2024-01-01 00:00:00.1234567', 7, 'UTC') n, "
        "toDateTime64('1960-01-01 00:00:00', 0, 'UTC') z")
    want = {"d": ("D", "2024-02-29"), "e": ("D", "1900-01-01"), "t": ("s", "2024-01-01T00:00:00"),
            "c": ("ms", "2024-01-01T00:00:00.120"), "u": ("us", "2024-01-01T00:00:00.123456"),
            "n": ("ns", "2024-01-01T00:00:00.123456700"), "z": ("s", "1960-01-01T00:00:00")}
    for name, (unit, text) in want.items():
        assert got[name].dtype == f"M8[{unit}]" and got[name][0] == np.datetime64(text, unit), name


def test_null_dates_are_nat(client):
    got = client.query_np("SELECT if(number = 0, NULL, toDate('2024-01-02')) d, "
                          "if(number = 0, NULL, toDateTime64('2024-01-02', 3, 'UTC')) t FROM numbers(2)")
    for a in got.values():
        assert type(a) is np.ndarray and np.isnat(a).tolist() == [True, False]
        assert a[1] == np.datetime64("2024-01-02")


def test_datetime64_past_nanoseconds(client):
    with pytest.raises(chconn.UnsupportedError, match="column `t`.*1677 to 2262"):
        client.query_np("SELECT toDateTime64('2290-01-01 00:00:00', 7, 'UTC') t")
    assert client.command("SELECT 1") == 1


def test_time_is_timedelta64(tclient, need):
    need(25, 6, "Time")
    got = tclient.query_np("SELECT '-100:00:01'::Time a, '00:00:01.5'::Time64(1) b, NULL::Nullable(Time) c")
    assert got["a"].dtype == "m8[s]" and got["a"][0] == np.timedelta64(-360001, "s")
    assert got["b"].dtype == "m8[ms]" and got["b"][0] == np.timedelta64(1500, "ms")
    assert np.isnat(got["c"][0])


def test_the_rest_are_the_row_values(client):
    q = ("SELECT 'é' s, toLowCardinality('x') l, toFixedString('ab', 3) f, toDecimal32(1.5, 2) d, "
         "toUUID('61f0c404-5cb3-11e7-907b-a6006ad3dba0') u, toIPv4('1.2.3.4') i, "
         "CAST('b', 'Enum8(\\'b\\' = 2)') e, [1, 2] a, map('k', 1) m, (1, 'z') t, "
         "toInt128('170141183460469231731687303715884105727') w, NULL n, "
         "[toDate('2024-01-01')] ad FROM numbers(2)")
    got = client.query_np(q)
    rows = client.query(q).result_rows
    assert all(a.dtype == object and a.shape == (2,) for a in got.values())
    assert [tuple(r) for r in zip(*got.values())] == rows
    assert rows[0][2:6] == (b"ab\0", Decimal("1.5"), UUID("61f0c404-5cb3-11e7-907b-a6006ad3dba0"),
                            IPv4Address("1.2.3.4"))
    assert got["a"][0] == [1, 2] and got["ad"][1] == [date(2024, 1, 1)]


def test_wrapped_types(client):
    got = client.query_np("SELECT CAST(5, 'SimpleAggregateFunction(sum, UInt64)') s, "
                          "toIntervalDay(3) i, CAST((1., 2.), 'Point') p")
    assert got["s"].dtype == "u8" and got["i"].dtype == "i8" and got["i"][0] == 3
    assert got["p"][0] == (1.0, 2.0)


def test_bfloat16_widens(tclient, need):
    need(24, 11, "BFloat16")
    a = tclient.query_np("SELECT toBFloat16(1.5) b")["b"]
    assert a.dtype == "f4" and a[0] == 1.5


def test_no_rows(client):
    got = client.query_np("SELECT number n, toNullable(number) o, toString(number) s, now() t FROM numbers(0)")
    assert [len(a) for a in got.values()] == [0] * 4
    assert (got["n"].dtype, got["s"].dtype, got["t"].dtype) == ("u8", object, "M8[s]")
    assert isinstance(got["o"], np.ma.MaskedArray)


def test_two_columns_of_one_name(client):
    with pytest.raises(chconn.UsageError, match="two columns named `a`"):
        client.query_np("SELECT a, 2 b, a FROM (SELECT number a FROM numbers(10))")
    assert client.command("SELECT 1") == 1


def test_arrays_own_their_memory_and_are_writable(client):
    a = client.query_np("SELECT number n FROM numbers(100000)")["n"]
    tail = a[-3:]
    del a
    gc.collect()
    b = [client.query_np("SELECT 0 n FROM numbers(100000)") for _ in range(3)]
    assert tail.tolist() == [99997, 99998, 99999]
    tail[0] = 1
    assert tail[0] == 1 and b[0]["n"].sum() == 0


def test_errors_and_parameters(client):
    with pytest.raises(chconn.ServerError):
        client.query_np("SELECT throwIf(number = 500000) FROM numbers(1000000)",
                        settings={"max_block_size": 10000})
    assert client.query_np("SELECT {x:Int32} + 1 y", parameters={"x": 4})["y"].tolist() == [5]
    with client.connection() as c:
        assert c.query_np("SELECT 1 a")["a"].tolist() == [1]


def test_without_numpy(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.delitem(sys.modules, "chconn._numpy", raising=False)
    with pytest.raises(ImportError):
        client.query_np("SELECT 1")


def test_result_inserts_back(client, table_name):
    client.command(f"CREATE TABLE {table_name} (i Int32, f Float64, s String) ENGINE = Memory")
    q = "SELECT toInt32(number) i, number / 4 f, toString(number) s FROM numbers(1000)"
    assert client.insert(table_name, client.query_np(q)) == 1000
    assert client.query(f"SELECT * FROM {table_name} ORDER BY i").result_rows == client.query(q).result_rows


def test_timedelta_rows_agree(tclient, need):
    need(25, 6, "Time")
    q = "SELECT '01:02:03'::Time t"
    assert tclient.query_np(q)["t"].astype("O")[0] == tclient.command(q) == timedelta(hours=1, minutes=2, seconds=3)
