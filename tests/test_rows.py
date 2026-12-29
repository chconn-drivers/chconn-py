from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from ipaddress import IPv4Address, IPv6Address
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import pytest

import chconn
from test_lifecycle import assert_leaves_processes


def test_row_values(client):
    r = client.query("SELECT 1::UInt8 a, 'x' s, toDateTime('2024-01-01 00:00:00', 'UTC') t, "
                     "toDateTime64('2024-01-01 00:00:00.1234567', 7, 'UTC') t7, toDecimal32(1.5, 2) d, "
                     "toUUID('61f0c404-5cb3-11e7-907b-a6006ad3dba0') u, toIPv6('::1') ip, "
                     "[1, NULL]::Array(Nullable(UInt8)) arr, map('k', (1, 'v')) m, NULL::Nullable(String) n")
    a, s, t, t7, d, u, ip, arr, m, n = r.first_row
    assert (a, s) == (1, "x") and t == datetime(2024, 1, 1, tzinfo=timezone.utc)
    assert t7.microsecond == 123456 and d == Decimal("1.50")
    assert u == UUID("61f0c404-5cb3-11e7-907b-a6006ad3dba0") and ip == IPv6Address("::1")
    assert arr == [1, None] and m == {"k": (1, "v")} and n is None
    assert r.column_names[0] == "a" and r.column_types[0] == "UInt8"


def test_zoneless_rows_use_server_zone(client):
    (t,) = client.query("SELECT toDateTime('2024-01-01 00:00:00') t").first_row
    assert str(t.tzinfo) == client.server_timezone


def test_named_and_zero_rows(client):
    assert list(client.query("SELECT 1 a, 2 b").named_results()) == [{"a": 1, "b": 2}]
    r = client.query("SELECT 1 a FROM numbers(0)")
    assert r.result_rows == [] and r.column_names == ("a",) and r.first_row is None


def test_stream_blocks(client):
    with client.query_rows_stream("SELECT number FROM numbers(100000)",
                                  settings={"max_block_size": 1000}) as rows:
        assert sum(len(b) for b in rows.blocks()) == 100000


def test_stream_early_exit_leaves_pool_usable(client):
    with client.query_rows_stream("SELECT number FROM numbers(100000000)") as rows:
        next(iter(rows))
    assert client.command("SELECT 1") == 1


def test_scalars(client):
    r = client.query("SELECT toInt8(-1) i8, toInt64(-5) i64, toUInt64(18446744073709551615) u64, "
                     "toFloat32(1.5) f32, true b, 'héllo' s, toFixedString('ab', 3) fs, "
                     "toDate('2024-02-29') d, toDate32('1900-01-01') d32, "
                     "toDecimal128('-12345678901234567890.123', 3) dec, toIPv4('1.2.3.4') ip4, "
                     "CAST('b', 'Enum8(\\'a\\'=1, \\'b\\'=2)') e8, "
                     "CAST('z', 'Enum16(\\'z\\'=-1000)') e16")
    assert r.first_row == (-1, -5, 2**64 - 1, 1.5, True, "héllo", b"ab\x00", date(2024, 2, 29),
                           date(1900, 1, 1), Decimal("-12345678901234567890.123"),
                           IPv4Address("1.2.3.4"), "b", "z")
    assert type(r.first_row[4]) is bool
    assert r.column_types[-1] == "Enum16('z' = -1000)"


def test_datetimes(client):
    r = client.query("SELECT toDateTime('2024-07-01 12:00:00', 'Asia/Tokyo') tokyo, "
                     "toDateTime64('1960-05-06 07:08:09.987654321', 9, 'UTC') old, "
                     "toDateTime64('2024-07-01 12:00:00.5', 1, 'Europe/Berlin') berlin, "
                     "toDateTime64('2299-12-31 23:59:59.999999', 6, 'UTC') last, now() local",
                     settings={"session_timezone": "America/New_York"})
    tokyo, old, berlin, last, local = r.first_row
    assert tokyo == datetime(2024, 7, 1, 12, tzinfo=ZoneInfo("Asia/Tokyo"))
    assert tokyo.tzinfo == ZoneInfo("Asia/Tokyo") and tokyo.hour == 12
    assert old == datetime(1960, 5, 6, 7, 8, 9, 987654, tzinfo=timezone.utc)
    assert berlin.utcoffset() == timedelta(hours=2) and berlin.hour == 12
    assert berlin.microsecond == 500000
    assert last == datetime(2299, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)
    assert str(local.tzinfo) == "America/New_York"


def test_many_rows_in_order(client):
    r = client.query("SELECT number n, toDateTime(number, 'UTC') t FROM numbers(200000)",
                     settings={"max_block_size": 7919})
    assert r.row_count == 200000
    assert [x[0] for x in r.result_rows] == list(range(200000))
    assert r.result_rows[199999][1] == datetime(1970, 1, 3, 7, 33, 19, tzinfo=timezone.utc)


def test_lowcardinality_shares_values(client):
    r = client.query("SELECT toLowCardinality(concat('val', toString(number % 2))) lc, "
                     "CAST(if(number = 0, NULL, 'x'), 'LowCardinality(Nullable(String))') lcn, "
                     "toLowCardinality(toFixedString('ab', 2)) lcf, "
                     "concat('val', toString(number % 2)) plain FROM numbers(3)")
    assert r.result_rows == [("val0", None, b"ab", "val0"), ("val1", "x", b"ab", "val1"),
                             ("val0", "x", b"ab", "val0")]
    assert r.result_rows[0][0] is r.result_rows[2][0]
    # Control: a plain String column makes one object per row.
    assert r.result_rows[0][3] is not r.result_rows[2][3]


def test_nested(client):
    r = client.query("SELECT [[], ['x', NULL]] aa, tuple(1, 'z')::Tuple(n UInt8, s String) tn, "
                     "[(1, map('a', [toDate('2024-01-02')]))] deep, "
                     "map(toLowCardinality('k'), toDecimal32(1.5, 2)) m, "
                     "range(number) r FROM numbers(3)")
    aa, tn, deep, m, rng = r.result_rows[2]
    assert aa == [[], ["x", None]] and tn == (1, "z")
    assert deep == [(1, {"a": [date(2024, 1, 2)]})] and m == {"k": Decimal("1.50")}
    assert rng == [0, 1]


def test_query_id(client):
    assert client.query("SELECT 1", query_id="chpy-qid").query_id == "chpy-qid"
    assert client.query("SELECT 1").query_id


def test_stored_nulls_of_every_nullable_scalar(client, table_name):
    cols = {"e8": ("Nullable(Enum8('a' = 1))", "'a'"),
            "d": ("Nullable(Date)", "'2024-01-02'"),
            "t64": ("Nullable(DateTime64(7, 'UTC'))", "'2024-01-01 00:00:00.1234567'"),
            "dec": ("Nullable(Decimal(10, 2))", "'1.5'"),
            "u": ("Nullable(UUID)", "'61f0c404-5cb3-11e7-907b-a6006ad3dba0'"),
            "ip4": ("Nullable(IPv4)", "'1.2.3.4'"),
            "fs": ("Nullable(FixedString(2))", "'ab'"),
            "b": ("Nullable(Bool)", "true")}
    decl = "i UInt8, " + ", ".join(f"{k} {t}" for k, (t, _) in cols.items())
    data = f"(0{', NULL' * len(cols)}), (1, {', '.join(v for _, v in cols.values())})"

    def lit(text):
        return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"

    client.command(f"CREATE TABLE {table_name} ENGINE = Memory AS "
                   f"SELECT * FROM format(Values, {lit(decl)}, {lit(data)})")
    rows = client.query(f"SELECT * FROM {table_name} ORDER BY i").result_rows
    assert rows[0] == (0,) + (None,) * len(cols)
    assert rows[1][1:] == ("a", date(2024, 1, 2),
                           datetime(2024, 1, 1, 0, 0, 0, 123456, tzinfo=timezone.utc),
                           Decimal("1.50"), UUID("61f0c404-5cb3-11e7-907b-a6006ad3dba0"),
                           IPv4Address("1.2.3.4"), b"ab", True)


def test_unsupported_type_even_with_zero_rows(client):
    with pytest.raises(chconn.UnsupportedError, match="AggregateFunction"):
        client.query("SELECT initializeAggregation('sumState', number) FROM numbers(0)")
    with pytest.raises(chconn.UnsupportedError, match="AggregateFunction"):
        client.query("SELECT [initializeAggregation('sumState', number)] FROM numbers(0)")


def test_invalid_utf8_names_column(client):
    with pytest.raises(chconn.Error, match="column `bad_s`"):
        client.query("SELECT unhex('ff') bad_s")


def test_error_in_later_block(client):
    with pytest.raises(chconn.ServerError):
        client.query("SELECT throwIf(number = 500000) FROM numbers(1000000)",
                     settings={"max_block_size": 10000})
    assert client.command("SELECT 1") == 1


def test_stream_columns_and_close(client):
    s = client.query_rows_stream("SELECT number n, 'x' s FROM numbers(100000)",
                                 settings={"max_block_size": 1000})
    assert s.column_names == ("n", "s")
    it = iter(s)
    assert next(it) == (0, "x")
    s.close()
    with pytest.raises(chconn.Error, match="closed"):
        list(it)


def test_command_uses_row_values(client):
    assert client.command("SELECT toDate('2024-02-29')") == date(2024, 2, 29)
    assert client.command("SELECT [1, 2]") == [1, 2]
    assert client.command("SELECT number FROM numbers(10) WHERE number > 100") is None


def test_stream_error_is_raised_again(client):
    with client.query_rows_stream("SELECT throwIf(number = 50000) FROM numbers(100000)",
                                  settings={"max_block_size": 1000}) as rows:
        with pytest.raises(chconn.ServerError):
            list(rows)
        with pytest.raises(chconn.ServerError):
            list(rows.blocks())
    assert client.command("SELECT 1") == 1


def test_two_threads_reading_one_stream_do_not_deadlock(url):
    # A deadlock would hold the GIL, so the main thread could not time out a
    # join: the readers run in a child process with a timeout.
    import subprocess
    import sys
    script = f"""
import threading, chconn
c = chconn.Client({url!r})
total = []
with c.query_rows_stream("SELECT number FROM numbers(2000000)",
                         settings={{"max_block_size": 1000}}) as rows:
    def read():
        n = 0
        try:
            for b in rows.blocks():
                n += len(b)
        except chconn.Error:
            pass
        total.append(n)
    ts = [threading.Thread(target=read) for _ in range(2)]
    for t in ts: t.start()
    for t in ts: t.join()
assert sum(total) == 2000000, total
"""
    r = subprocess.run([sys.executable, "-c", script], timeout=60, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_second_reader_sees_a_clean_end(url):
    # When one reader takes the end, another one waiting on the channel must
    # see the end too, not an error.
    import subprocess
    import sys
    script = f"""
import threading, chconn
c = chconn.Client({url!r})
for _ in range(50):
    total, errors = [], []
    with c.query_rows_stream("SELECT number FROM numbers(2000)",
                             settings={{"max_block_size": 10}}) as rows:
        def read():
            n = 0
            try:
                for b in rows.blocks():
                    n += len(b)
            except Exception as e:
                errors.append(repr(e))
            total.append(n)
        ts = [threading.Thread(target=read) for _ in range(4)]
        for t in ts: t.start()
        for t in ts: t.join()
    assert not errors, errors
    assert sum(total) == 2000, total
"""
    r = subprocess.run([sys.executable, "-c", script], timeout=120, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_missing_zone_names_it_and_tzdata(client, monkeypatch):
    import zoneinfo

    def missing(key):
        raise zoneinfo.ZoneInfoNotFoundError(f"No time zone found with key {key}")

    monkeypatch.setattr(zoneinfo, "ZoneInfo", missing)
    with pytest.raises(chconn.UnsupportedError, match=r"Asia/Tokyo.*pip install tzdata") as e:
        client.query("SELECT toDateTime('2026-01-01 00:00:00', 'Asia/Tokyo') d")
    assert isinstance(e.value.__cause__, zoneinfo.ZoneInfoNotFoundError)


def test_a_row_that_cannot_be_read_ends_the_stream(client, url):
    qid = f"chpy-{uuid4()}"
    sql = "SELECT if(number = 20, unhex('ff'), 'a') || toString(sleepEachRow(0.02)) FROM numbers(1000)"
    with client.query_rows_stream(sql, settings={"max_block_size": 5}, query_id=qid) as s:
        errors = []
        for _ in range(3):
            with pytest.raises(chconn.Error, match="(?i)utf-?8") as e:
                list(s)
            errors.append(e.value)
        assert errors[0] is errors[1] is errors[2]
        assert_leaves_processes(url, qid, within=5)
