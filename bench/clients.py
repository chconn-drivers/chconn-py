"""`python clients.py <client> <workload> <rows> <tag>`: one timed run of one client, printed as one
JSON line `{client, workload, rows, checksum, ms, cpu_ms, peak_rss_bytes, lib}`. Each run is its own
process, so its peak RSS is its own.

Timing starts before the client (or connection) is created and stops when the result is fully
materialised (select) or the insert has returned. For row inserts, generating the input tuples is
inside the timed region, as in chconn-rs. Columnar inserts get their input (an Arrow table, a
DataFrame, or a dict of arrays) built before the clock starts, since each client takes a different
form. `cpu_ms` is the process's user + system CPU time over the same timed part, from
`time.process_time()`, which counts every thread: a client that decodes on several threads can use
more CPU than wall time. Peak RSS is read right after the clock stops; the checksum fold runs after
that, over the returned data (select) or the input (insert).

A select carries ` /* run-<tag> */` so the runner can find it in `system.query_log`.

Server: CHCONN_BENCH_HOST, CHCONN_BENCH_TCP_PORT, CHCONN_BENCH_HTTP_PORT.
"""

import json
import os
import resource
import sys
import time

import workloads as w

HOST = os.environ.get("CHCONN_BENCH_HOST", "127.0.0.1")
TCP = int(os.environ.get("CHCONN_BENCH_TCP_PORT", "29600"))
HTTP = int(os.environ.get("CHCONN_BENCH_HTTP_PORT", "29623"))
CHCONN_URL = f"clickhouse://default@{HOST}:{TCP}/default"

# client -> (select result kind or None, insert input kind or None)
# Select kinds: arrow, pandas, polars, rows, np, cols. Insert kinds: rows (tuples generated inside
# the clock), and the columnar inputs arrow, pandas, polars, cols (built before the clock).
CLIENTS = {
    "chconn-arrow": ("arrow", "arrow"),
    "chconn-df": ("pandas", "pandas"),
    "chconn-polars": ("polars", "polars"),
    "chconn-cols": (None, "cols"),
    "chconn-rows": ("rows", "rows"),
    "chconn-rows-stream": ("rows", None),
    "connect-arrow": ("arrow", "arrow"),
    "connect-arrow-dict": ("arrow", None),
    "connect-df": ("pandas", "pandas"),
    "connect-np": ("np", None),
    "connect-rows": ("rows", "rows"),
    "http-arrowstream": ("arrow", "arrow"),
    "http-arrowstream-dict": ("arrow", None),
    "driver-rows": ("rows", "rows"),
    "driver-cols": ("cols", None),
    "driver-np": ("pandas", "pandas"),
}

ROW_KINDS = ("rows",)


# ClickHouse 26.8 compresses Arrow/ArrowStream output with LZ4 frames by default
# (output_format_arrow_compression_method = lz4_frame). The bench turns that off for every
# Arrow client. The -dict variants also ask for LowCardinality as Arrow dictionaries, as chconn
# returns it.
def arrow_settings(client):
    s = {"output_format_arrow_compression_method": "none"}
    if client.endswith("-dict"):
        s["output_format_arrow_low_cardinality_as_dictionary"] = "1"
    return s


def supports(client, workload):
    return CLIENTS[client][1 if w.is_insert(workload) else 0] is not None


def kind(client, workload):
    return CLIENTS[client][1 if w.is_insert(workload) else 0]


def _chconn():
    import chconn

    return chconn.Client(CHCONN_URL)


def _connect():
    import clickhouse_connect

    return clickhouse_connect.get_client(host=HOST, port=HTTP, username="default", compress=False)


def _driver(**settings):
    import clickhouse_driver

    return clickhouse_driver.Client(HOST, port=TCP, user="default", compression=False, settings=settings)


def _http(sql, settings, body=None):
    import urllib.parse

    import urllib3

    query = urllib.parse.urlencode({**settings, **({"query": sql} if body is not None else {})})
    resp = urllib3.PoolManager().request("POST", f"http://{HOST}:{HTTP}/?{query}",
                                         body=body if body is not None else sql.encode(),
                                         preload_content=False)
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:500]!r}")
    return resp


def select(client, sql):
    if client == "chconn-arrow":
        return _chconn().query_arrow(sql)
    if client == "chconn-df":
        return _chconn().query_df(sql)
    if client == "chconn-polars":
        return _chconn().query_polars(sql)
    if client == "chconn-rows":
        return _chconn().query(sql).result_rows
    if client == "chconn-rows-stream":
        out = []
        with _chconn().query_rows_stream(sql) as rows:
            for block in rows.blocks():
                out += block
        return out
    if client.startswith("connect-arrow"):
        return _connect().query_arrow(sql, settings=arrow_settings(client))
    if client == "connect-df":
        return _connect().query_df(sql)
    if client == "connect-np":
        return _connect().query_np(sql)
    if client == "connect-rows":
        return _connect().query(sql).result_rows
    if client.startswith("http-arrowstream"):
        import pyarrow as pa

        return pa.ipc.open_stream(_http(sql + "\nFORMAT ArrowStream", arrow_settings(client))).read_all()
    if client == "driver-rows":
        return _driver().execute(sql)
    if client == "driver-cols":
        return _driver().execute(sql, columnar=True)
    if client == "driver-np":
        return _driver(use_numpy=True).query_dataframe(sql)
    raise ValueError(client)


def insert_input(client, workload, rows):
    """The input of a columnar insert, built before the clock starts."""
    k = kind(client, workload)
    if k == "cols":
        return w.columns(workload, rows)
    t = w.arrow_table(workload, rows)
    if k == "arrow":
        return t
    if k == "polars":
        import polars as pl

        return pl.from_arrow(t)
    df = t.to_pandas()
    if client == "driver-np":
        # clickhouse-driver's NumPy insert takes naive datetime64 and object strings.
        for name, kd, _ in w.schema(workload):
            if kd == w.DT:
                df[name] = df[name].dt.tz_localize(None)
            elif kd in w.STRS:
                df[name] = df[name].astype(object).where(df[name].notna(), None)
    return df


def insert(client, workload, table, data):
    names = w.names(workload)
    if client == "chconn-rows":
        _chconn().insert(table, data, column_names=names)
    elif client == "chconn-cols":
        _chconn().insert(table, data)
    elif client == "chconn-arrow":
        _chconn().insert_arrow(table, data)
    elif client in ("chconn-df", "chconn-polars"):
        _chconn().insert_df(table, data)
    elif client == "connect-rows":
        _connect().insert(table, data, column_names=names)
    elif client == "connect-arrow":
        _connect().insert_arrow(table, data)
    elif client == "connect-df":
        _connect().insert_df(table, data)
    elif client == "http-arrowstream":
        import pyarrow as pa

        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, data.schema) as writer:
            writer.write_table(data, max_chunksize=w.BLOCK_ROWS)
        _http(f"INSERT INTO {table} FORMAT ArrowStream", {}, body=sink.getvalue().to_pybytes())
    elif client == "driver-rows":
        _driver(insert_block_size=w.BLOCK_ROWS).execute(f"INSERT INTO {table} ({', '.join(names)}) VALUES", data)
    elif client == "driver-np":
        _driver(use_numpy=True, insert_block_size=w.BLOCK_ROWS).insert_dataframe(
            f"INSERT INTO {table} ({', '.join(names)}) VALUES", data)
    else:
        raise ValueError(client)


def fold_input(client, workload, data):
    k = kind(client, workload)
    if k == "rows":
        return w.fold_rows(data, workload)
    if k == "cols":
        return w.fold_columns(list(data.values()), workload)
    if k == "pandas":  # driver-np's naive datetime64 folds as UTC
        return w.fold_pandas(data, workload)
    if k == "polars":
        return w.fold_polars(data, workload)
    return w.fold_arrow(data, workload)


def lib(client):
    if client.startswith("chconn"):
        import chconn

        return os.path.relpath(chconn._native.__file__, sys.prefix)  # relative to the venv
    if client.startswith("connect"):
        import clickhouse_connect

        return f"clickhouse-connect {clickhouse_connect.__version__}"
    if client.startswith("driver"):
        import clickhouse_driver

        return f"clickhouse-driver {clickhouse_driver.__version__}"
    import pyarrow
    import urllib3

    return f"urllib3 {urllib3.__version__}, pyarrow {pyarrow.__version__}"


def main():
    client, wl, rows, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    if not supports(client, wl):
        raise SystemExit(f"{client} does not run {wl}")
    k = kind(client, wl)
    # Import everything before the clock starts.
    info = lib(client)
    import numpy  # noqa: F401
    import pyarrow  # noqa: F401
    if k == "pandas":
        import pandas  # noqa: F401
    if k == "polars":
        import polars  # noqa: F401
    if client.startswith("connect"):
        import clickhouse_connect.driver  # noqa: F401

    if w.is_insert(wl):
        table = w.table_of(wl)
        if k in ROW_KINDS:
            cpu_start, start = time.process_time(), time.perf_counter()
            data = w.insert_rows(wl, rows)
            insert(client, wl, table, data)
        else:
            data = insert_input(client, wl, rows)
            cpu_start, start = time.process_time(), time.perf_counter()
            insert(client, wl, table, data)
        ms = (time.perf_counter() - start) * 1000
        cpu_ms = (time.process_time() - cpu_start) * 1000
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        got = fold_input(client, wl, data)
    else:
        sql = f"{w.select_sql(wl)} /* run-{tag} */"
        cpu_start, start = time.process_time(), time.perf_counter()
        data = select(client, sql)
        ms = (time.perf_counter() - start) * 1000
        cpu_ms = (time.process_time() - cpu_start) * 1000
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        fold = {"arrow": w.fold_arrow, "pandas": w.fold_pandas, "polars": w.fold_polars, "rows": w.fold_rows,
                "np": w.fold_np, "cols": w.fold_columns}[k]
        got = fold(data, wl)
    print(json.dumps({"client": client, "workload": wl, "rows": got.rows, "checksum": got.checksum,
                      "ms": ms, "cpu_ms": cpu_ms, "peak_rss_bytes": rss, "lib": info}))


if __name__ == "__main__":
    main()
