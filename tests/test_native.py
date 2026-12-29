"""`NativeData`: data in the Native format, made by the server as a file."""

import sys
import threading
import time
from array import array

import pytest

import chconn

# Every row of a block is a few bytes at least, so this is several blocks.
QUERY = """SELECT number n, toString(number) s, toInt32(number) - 5 i, number / 4 f,
  if(number % 3 = 0, NULL, number) o, toLowCardinality(toString(number % 7)) l,
  toLowCardinality(toNullable(toDate(number % 9))) ld, toDate('2024-01-02') + number % 50 d,
  toDateTime(1700000000 + number) t, toDateTime64('2024-01-02 03:04:05.678', 3, 'UTC') t3,
  [number, 1] a, map(toString(number), number) m, (number, 'x') tu, toDecimal64(number, 2) de,
  toUUID('61f0c404-5cb3-11e7-907b-a6006ad3dba0') u, toFixedString('ab', 3) fs,
  CAST(number % 2 AS Enum8('no' = 0, 'yes' = 1)) e, toInt256(number) * -1 w, NULL nu
  FROM numbers({rows})"""


@pytest.fixture
def native(client, table_name):
    """The Native bytes of a query, written and read back by the server."""
    def native(sql, settings=None):
        pytest.importorskip("pyarrow")
        settings = {"engine_file_truncate_on_insert": 1, "max_block_size": 1000,
                    "min_insert_block_size_rows": 1000, **(settings or {})}
        f = f"{table_name}.native"
        client.command(f"INSERT INTO FUNCTION file('{f}', Native) {sql}", settings=settings)
        t = client.query_arrow(f"SELECT * FROM file('{f}', RawBLOB, 'data String')", strings="binary")
        return t.column(0)[0].as_py()
    return native


def test_rows(client, native):
    sql = QUERY.format(rows=5000)
    data = native(sql)
    want = client.query(sql)
    got = chconn.NativeData(data, timezone=client.server_timezone).rows()
    assert got.result_rows == want.result_rows and got.row_count == 5000
    assert got.column_names == want.column_names and got.column_types == want.column_types


@pytest.mark.parametrize("options", [{}, {"strings": "view"}, {"low_cardinality": "values"}])
def test_arrow(client, native, options):
    sql = QUERY.format(rows=5000)
    d = chconn.NativeData(native(sql), timezone=client.server_timezone)
    for _ in range(2):  # each call reads it from the start
        got = d.arrow(**options)
        got.validate(full=True)
        assert got.schema.equals(client.query_arrow(sql, **options).schema, check_metadata=True)
        assert got.to_pylist() == client.query_arrow(sql).to_pylist()


def test_dataframes_and_numpy(client, native):
    np = pytest.importorskip("numpy")
    sql = "SELECT number n, toString(number) s, if(number = 3, NULL, number) o FROM numbers(3000)"
    d = chconn.NativeData(native(sql))
    got, want = d.np(), client.query_np(sql)
    assert list(got) == list(want)
    for c in want:
        assert got[c].dtype == want[c].dtype and got[c].tolist() == want[c].tolist()
    assert isinstance(got["o"], np.ma.MaskedArray)
    pytest.importorskip("pandas")
    assert d.df().equals(client.query_df(sql))
    pytest.importorskip("polars")
    assert d.polars().equals(client.query_polars(sql))


def test_newer_types(tclient, native, need):
    need(25, 3, "JSON in Native")
    sql = ("SELECT '{\"a\": 1, \"b\": {\"c\": \"x\"}}'::JSON j, 5::Dynamic d, "
           "'x'::Variant(String, UInt8) v FROM numbers(3)")
    settings = {"allow_experimental_json_type": 1, "allow_experimental_dynamic_type": 1,
                "allow_experimental_variant_type": 1}
    assert chconn.NativeData(native(sql, settings)).rows().result_rows == tclient.query(sql).result_rows


# SELECT 7::UInt8 AS n, toDateTime(0) AS t
ONE = b"\x02\x01\x01n\x05UInt8\x07\x01t\x08DateTime\0\0\0\0"


@pytest.mark.parametrize("kind", [bytes, bytearray, memoryview, lambda b: memoryview(bytearray(b))])
def test_bytes_like_data(kind):
    assert chconn.NativeData(kind(ONE)).rows().first_row[0] == 7


def test_data_that_can_change_is_copied():
    b = bytearray(ONE)
    datas = [chconn.NativeData(b), chconn.NativeData(memoryview(b).toreadonly())]
    b[:] = b"x"  # not locked by an export
    assert [d.rows().first_row[0] for d in datas] == [7, 7]


def test_other_buffers():
    every_other = memoryview(bytes(x for c in ONE for x in (c, 0)))[::2]
    signed = memoryview(ONE).cast("b")
    for data in (every_other, signed, array("b", signed)):
        assert chconn.NativeData(data).rows().first_row[0] == 7
    pa = pytest.importorskip("pyarrow")
    assert chconn.NativeData(pa.py_buffer(ONE)).rows().first_row[0] == 7


def test_an_unknown_timezone_is_refused():
    with pytest.raises(chconn.UnsupportedError, match="Nope"):
        chconn.NativeData(ONE, timezone="Nope")


def test_data_is_freed_after_an_error():
    data = b"".join([ONE, b"\x01"])
    before = sys.getrefcount(data)
    for _ in range(200):
        with pytest.raises(chconn.Error):
            chconn.NativeData(data).rows()
    end = time.monotonic() + 5
    while sys.getrefcount(data) != before and time.monotonic() < end:
        time.sleep(0.01)
    assert sys.getrefcount(data) == before


def test_timezone():
    assert chconn.NativeData(ONE).rows().first_row[1].isoformat() == "1970-01-01T00:00:00+00:00"
    d = chconn.NativeData(ONE, timezone="Asia/Tokyo")
    assert d.rows().first_row[1].isoformat() == "1970-01-01T09:00:00+09:00"
    pytest.importorskip("pyarrow")
    assert d.arrow().schema.field("t").type.tz == "Asia/Tokyo"


def test_no_data_has_no_columns():
    d = chconn.NativeData(b"")
    assert d.rows().result_rows == [] and d.rows().column_names == ()
    pytest.importorskip("pyarrow")
    assert d.arrow().num_columns == 0


@pytest.mark.parametrize("data", [ONE[:-1], ONE + b"\x02", b"id,name\n1,a\n"])
def test_bad_data(data):
    d = chconn.NativeData(data)
    for read in (d.rows, d.rows):
        with pytest.raises(chconn.Error):
            read()
    pytest.importorskip("pyarrow")
    with pytest.raises(chconn.Error):
        d.arrow()


def test_bad_arguments():
    pytest.importorskip("pyarrow")
    with pytest.raises(TypeError):
        chconn.NativeData("text")
    with pytest.raises(chconn.UsageError, match="strings"):
        chconn.NativeData(ONE).arrow(strings="x")


@pytest.mark.parametrize("read", ["rows", "arrow", "np"])
def test_an_error_midway_ends_the_read(read):
    pytest.importorskip({"arrow": "pyarrow", "np": "numpy"}.get(read, "chconn"))
    good = b"\x01\x01\x01s\x06String\x01a"
    d = chconn.NativeData(good + good.replace(b"\x01a", b"\x01\xff") + good * 1000)
    with pytest.raises(chconn.UnsupportedError, match="UTF-8"):
        getattr(d, read)()


def test_bytes_are_not_copied():
    data = b"".join([ONE] * 3)
    before = sys.getrefcount(data)
    d = chconn.NativeData(data)
    assert sys.getrefcount(data) == before + 1
    assert d.rows().row_count == 3


def test_threads_share_it():
    d = chconn.NativeData(ONE * 2000)
    got = []
    ts = [threading.Thread(target=lambda: got.append(d.rows().row_count)) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert got == [2000] * 8
