"""Checks the Python port of chconn-rs `bench/competitors/src/workload.rs` against the server.

Uses CHCONN_TEST_URL (default clickhouse://default@127.0.0.1:29500/default).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import workloads as w  # noqa: E402

chconn = pytest.importorskip("chconn")
URL = os.environ.get("CHCONN_TEST_URL", "clickhouse://default@127.0.0.1:29500/default")


@pytest.fixture(scope="module")
def client():
    with chconn.Client(URL) as c:
        yield c


def server(client, sql):
    row = client.query(sql).first_row
    return w.Expected(row[0], f"{row[1]}:{row[2]}:{row[3]}:{row[4]}:{row[5]}:{row[6]}")


def test_text_matches_server(client):
    rows = client.query(w.source_sql("select", 21)).result_rows
    assert [r[1] for r in rows] == [w.text(n) for n in range(21)]
    s = w.Sum()
    for n in range(21):
        s.str(w.text(n))
    exp = server(client, w.checksum_sql(w.source_sql("select", 21), "select"))
    assert exp.checksum.split(":")[2:4] == [str(s.sl), str(s.sc)]


@pytest.mark.parametrize("wl", ["insert", "wide-insert"])
@pytest.mark.parametrize("n", [0, 1, 20, 1000])
def test_generated_inputs_match_server(client, wl, n):
    exp = server(client, w.checksum_sql(w.source_sql(wl, n), wl))
    assert w.fold_rows(w.insert_rows(wl, n), wl) == exp
    assert w.fold_columns(list(w.columns(wl, n).values()), wl) == exp
    assert w.fold_arrow(w.arrow_table(wl, n), wl) == exp


def test_full_size_checksums_match_rust_results(client):
    # Expected values from chconn-rs bench/competitors/RESULTS.md.
    assert server(client, w.checksum_sql(w.source_sql("select", 5_000_000), "select")) == w.Expected(
        5_000_000, "12499997500000:12499997500000:34388890:353500000:0:5012499997500000")
    assert server(client, w.checksum_sql(w.source_sql("wide-select", 100_000), "wide-select")) == w.Expected(
        100_000, "200388000000:200392000000:45984810:829200000:400000:0")


@pytest.mark.parametrize("wl", ["select", "wide-select"])
def test_folds_match_server(client, wl):
    import pyarrow as pa

    sql = w.source_sql(wl, 1234)
    exp = server(client, w.checksum_sql(sql, wl))
    assert w.fold_rows(client.query(sql).result_rows, wl) == exp
    t = client.query_arrow(sql)
    assert w.fold_arrow(t, wl) == exp
    assert w.fold_arrow(client.query_arrow(sql, strings="view"), wl) == exp
    assert w.fold_pandas(client.query_df(sql), wl) == exp
    assert w.fold_polars(client.query_polars(sql), wl) == exp
    assert w.fold_columns(list(zip(*client.query(sql).result_rows)), wl) == exp
    # The ArrowStream shapes: strings as binary, DateTime as uint32.
    cast = pa.table([c.cast(pa.int64()).cast(pa.uint32()) if pa.types.is_timestamp(c.type) else
                     c.cast(pa.large_binary()) if pa.types.is_large_string(c.type) else c
                     for c in t.columns], names=t.column_names)
    assert w.fold_arrow(cast, wl) == exp


@pytest.mark.parametrize("wl", ["select", "wide-select"])
def test_filled_table_matches_source(client, wl):
    table = f"{w.table_of(wl)}_test"
    client.command(f"DROP TABLE IF EXISTS {table}")
    client.command(w.create_table_sql(table, wl))
    try:
        client.command(w.fill_sql(table, wl, 20_000))
        assert server(client, w.checksum_sql(f"SELECT * FROM {table}", wl)) == server(
            client, w.checksum_sql(w.source_sql(wl, 20_000), wl))
        assert client.query(f"SELECT engine FROM system.tables WHERE name = '{table}' AND database = currentDatabase()"
                            ).first_row[0] == "Memory"
    finally:
        client.command(f"DROP TABLE IF EXISTS {table}")
