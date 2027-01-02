# chconn
[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2Fchconn-drivers%2Fchconn-py.svg?type=shield)](https://app.fossa.com/projects/git%2Bgithub.com%2Fchconn-drivers%2Fchconn-py?ref=badge_shield)


A fast ClickHouse client for Python over the native protocol (TCP port 9000), or over
[HTTP](#http).

- Results as Python rows, as Arrow, as NumPy arrays, or as pandas and polars DataFrames. The Arrow conversion runs
  in Rust, on worker threads, without the GIL.
- Inserts from rows, dicts of columns, Arrow data, and pandas or polars DataFrames.
- `Client`, [`AsyncClient`](#asyncio) for asyncio, and a [DB-API (PEP 249)](#db-api) module.
- A connection pool inside the client, and sessions pinned to one connection when you need `SET`
  or temporary tables.
- No required dependencies. pyarrow, pandas, polars and NumPy are imported only by the methods
  that need them.

It is built on [chconn for Rust](https://github.com/chconn-drivers/chconn-rs). See also
[Not in 0.4](#not-in-04).

## Benchmarks

Medians of 5 rounds against ClickHouse 26.8 on the same machine, Python 3.12, no compression,
clients on 4 cpus (lower is better). Every table is `ENGINE = Memory`: selects read a table filled
before the runs, and inserts write to one. The machine was not otherwise quiet during the runs. The
Arrow and NumPy lines compare with each library's fastest columnar mode, the tuples line with its
row mode:

| Workload | chconn | clickhouse-connect | clickhouse-driver |
| --- | ---: | ---: | ---: |
| Select 5M rows × 4 columns to Arrow | 79 ms | 455 ms | 2,690 ms |
| Select 100k rows × 200 columns to Arrow | 99 ms | 414 ms | 1,264 ms |
| Columnar insert, 5M rows × 4 columns from Arrow | 91 ms | 888 ms | 623 ms |
| Columnar insert, 5M rows × 4 columns from a dict of NumPy arrays and lists | 367 ms | 888 ms | 623 ms |
| Select 5M rows as Python tuples | 986 ms | 1,410 ms | 4,153 ms |
| One-row query (median) | 498 µs | 1,022 µs | 592 µs |

Fetching `FORMAT ArrowStream` over plain HTTP and reading it with pyarrow is a close alternative for
selects. With 4 cpus chconn is about level with it on the 4-column select (79 against 84 ms) and
faster on the 200-column one (99 against 145 ms), but uses more client CPU. **With the client on one
core, chconn is slower on both**: 135 against 83 ms, and 172 against 137 ms.

See [bench/RESULTS.md](https://github.com/chconn-drivers/chconn-py/blob/main/bench/RESULTS.md) for the method and every number.

## Install

```sh
pip install chconn             # rows only
pip install "chconn[arrow]"    # + pyarrow, for query_arrow / insert_arrow
pip install "chconn[pandas]"   # + pandas and pyarrow, for query_df / insert_df
pip install "chconn[polars]"   # + polars, for query_polars / insert_df (no pyarrow needed)
pip install "chconn[numpy]"    # + numpy, for query_np
```

CPython 3.11 or newer. One wheel per platform serves every version (abi3).

## Connect

```python
import chconn

client = chconn.Client("clickhouse://default@localhost:9000/default")
client.ping()
print(client.server_timezone)
```

The URL is `clickhouse://user:password@host:port/database?key=value&...`. Defaults: user
`default`, empty password, port 9000 (9440 with `secure=true`), database `default`. Every query
key is a ClickHouse setting sent with each query, except these:

| Key | Meaning |
| --- | --- |
| `secure` | `true` connects over TLS, checked against the built-in Mozilla roots |
| `compress` | `none` (default), `lz4` or `zstd`: compression of data blocks, both ways |
| `connect_timeout_ms` | TCP connect and handshake, together (default 10,000) |
| `query_timeout_ms` | a whole query, from sending it to the end of its result (default none) |

An `http://` or `https://` URL connects over [HTTP](#http).

Or pass keyword arguments instead of a URL (not both):

```python
client = chconn.Client(
    host="localhost", port=9000, username="default", password="", database="default",
    settings={"max_threads": 4}, pool_size=4, connect_timeout=5, query_timeout=60,
)
```

`secure=True` turns on TLS; `ca_cert="ca.pem"` trusts that PEM file instead of the built-in
roots, and `server_name=` names the host the certificate must hold. Certificate checks cannot be
turned off. `compression=` takes `"lz4"` or `"zstd"`. `pool_size` (default 10) bounds the pooled
connections, and also works with a URL.

Nothing connects until the first call. The client is thread-safe: threads share its pool.
`close()`, or leaving a `with chconn.Client(...) as client:` block, closes the idle connections;
later calls raise `UsageError`.

- When every connection is busy, a call waits up to 30 s for one, then raises `TimeoutError`.
  That includes a call on the client inside its own `connection()` block with `pool_size=1`.
- Idle connections are not checked before reuse: if the server dropped one, the first call on it
  raises `NetworkError`. Retrying is up to the caller.
- Each call takes any pooled connection, so a `SET` run with `client.command` stays on whichever
  connection ran it and may or may not apply to later calls. Use `connection()` for session
  state.

### HTTP

A server that is reached over HTTP or HTTPS, such as behind a proxy, only needs another URL. The
methods, types and errors are the same:

```py
client = chconn.Client("http://default:password@localhost:8123/default")
client = chconn.Client("https://default:password@example.com/default?compress=lz4")
client = chconn.Client(host="example.com", port=8443, password="password")
```

- The default ports are 8123 for `http://` and 8443 for `https://`. `clickhouse://` and `port=` use
  HTTP with port 8123 and HTTPS with port 8443 too, and the native protocol with any other.
  `http=True` or `http=False` says which one it is, for a server on another port. `http=True` alone
  is not encrypted: add `secure=True` for HTTPS on a port other than 8443. These are keywords, and
  can't be given next to a URL: for a server with the native protocol on port 8123, use
  `Client(host=..., port=8123, http=False)`, and on port 8443 with TLS add `secure=True`.
- The path of the URL is the database. For a server behind a path, add `http_path`:
  `https://example.com/default?http_path=/clickhouse`, or pass `http_path="/clickhouse"`.

Where the native port can be reached, it is the better choice. What differs over HTTP:

- There are no sessions: `SET`, `USE` and temporary tables raise `UnsupportedError`, also in a
  `connection()` block. Pass `settings=` and `database=` instead.
- A result without rows has no columns: `column_names` is empty, and a table or DataFrame has no
  columns either. In `chconn.dbapi`, `description` is an empty list.
- `on_progress` is called once, with what the server knew when its answer started. An exception
  it raises does not stop the query on the server.
- A query that is interrupted, timed out or closed raises at once, but the server only stops it
  when it next writes to the connection.
- The server collects small blocks before it sends them, so the first rows of a slow query come later.
- Settings, parameters and the text of an `INSERT` are sent in the address, which can have 64 KB.
- A column whose name has a backslash can't be inserted.
- An answer that is not from ClickHouse, such as the page of a proxy, raises `NetworkError`, or
  `InsertOutcomeUnknown` after the data of an insert was sent.

## Query

```python
client.command(
    "CREATE TABLE trades (id UInt64, sym LowCardinality(String), px Float64, at DateTime) "
    "ENGINE = MergeTree ORDER BY id"
)
client.insert("trades", {
    "id": range(1000),
    "sym": ["A", "B"] * 500,
    "px": [i / 4 for i in range(1000)],
    "at": range(1767225600, 1767226600),   # epoch seconds
})
print(client.command("SELECT count() FROM trades"))   # the first value of the first row
```

Every query method takes `parameters=`, `settings=`, `timeout=` (seconds; raises
`chconn.TimeoutError`), `query_id=` and [`on_progress=`](#progress). Parameters are bound by the
server: write `{name:Type}` in the SQL and pass the values. There is no client-side substitution.
A `str` or `bytes` value arrives exactly, `None` (or `numpy.ma.masked`) is NULL, an aware
`datetime` is its instant (a naive one is read in the parameter type's zone), a `list` is an Array,
a `tuple` a Tuple and a `dict` a Map. An aware `datetime` in the last second before 1970, and a naive one before
1900 or after 2299, raise `UsageError`: servers read their text as another time.

The server reads a value as the type you write, and does not always check that it fits: 300 for
`{n:UInt8}` is 44, and digits of a `Decimal` or `DateTime64` past its scale are cut. Write a type
that holds your values.

There are five ways to read a result.

**Rows, all at once.** `query()` returns a `QueryResult`:

```python
res = client.query("SELECT id, sym, px FROM trades WHERE id < {n:UInt64} ORDER BY id",
                   parameters={"n": 3})
print(res.column_names, res.column_types, res.row_count, res.query_id)
print(res.result_rows)        # [(0, 'A', 0.0), (1, 'B', 0.25), (2, 'A', 0.5)]
print(res.first_row)
for row in res.named_results():
    print(row["sym"])
```

**Rows, streamed.** `query_rows_stream()` converts one block at a time:

```python
with client.query_rows_stream("SELECT id, px FROM trades") as rows:
    total = sum(px for _, px in rows)    # or rows.blocks(): one list of tuples per block
```

Leaving the `with` block early cancels the query.

**Arrow.** `query_arrow()` returns a `pyarrow.Table`. `query_arrow_stream()` returns a stream
with `__arrow_c_stream__`, so pyarrow, polars or DuckDB can read it batch by batch:

```python
import pyarrow as pa

table = client.query_arrow("SELECT * FROM trades")
with client.query_arrow_stream("SELECT * FROM trades") as stream:
    for batch in stream:      # pyarrow.RecordBatch, one per block
        pass
with client.query_arrow_stream("SELECT * FROM trades") as stream:
    print(pa.RecordBatchReader.from_stream(stream).read_all().num_rows)
```

Read through `pa.RecordBatchReader.from_stream(stream)`, an error in the query (a server error, or
Ctrl-C) arrives as `pyarrow.ArrowInvalid` carrying its text. Iterating the stream itself, or
`query_arrow()`, raises the real exception.

**DataFrames.** `query_df()` returns a pandas DataFrame (through pyarrow) and `query_polars()` a
polars DataFrame (without pyarrow):

```python
df = client.query_df("SELECT * FROM trades")
pl_df = client.query_polars("SELECT * FROM trades")
```

Strings arrive as `large_string` on the Arrow and pandas paths and as string views on the polars
path. All four methods take two options:

- `strings=` is `"utf8"`, `"view"` or `"binary"`. Binary strings are `large_binary` (`bytes` in
  Python) and hold any bytes; the other two raise `UnsupportedError` for a value that is not
  valid UTF-8. pandas does not take `"view"` for strings inside an Array: `query_df` then raises
  pyarrow's `ArrowNotImplementedError`, so use `"utf8"` there. The option is about String values:
  an enum's names, wide integers, and JSON, Variant and Dynamic columns are text in any case.
- `low_cardinality=` is `"dictionary"` (default), which gives a LowCardinality column of text as an Arrow
  dictionary and a pandas `category`, or `"values"`, which gives it as its plain values. It holds
  inside Array, Map and Tuple too. One of numbers, dates and the like is always its plain values.

```python
raw = client.query_arrow("SELECT unhex('ff00') AS b", strings="binary")
plain = client.query_df("SELECT sym FROM trades", low_cardinality="values")
```

**NumPy.** `query_np()` returns a dict of column name to array:

```python
arrays = client.query_np("SELECT id, px, at FROM trades")
print(arrays["px"].mean())
```

- Integers, floats and `Bool` have the dtype of their width (`BFloat16` is `float32`, an `Interval`
  its count as `int64`). A `Nullable` one is a masked array, `numpy.ma.MaskedArray`, even when the
  result has no NULL.
- `Date` and `Date32` are `datetime64[D]`; `DateTime` is `datetime64[s]` and `DateTime64(p)` the
  first of `[s]`, `[ms]`, `[us]` and `[ns]` that holds p. NumPy has no time zones: the values are
  UTC. `Time` and `Time64(p)` are `timedelta64` in the same units. A NULL is `NaT`.
- Every other type (strings, decimals, UUIDs, lists, ...) is an object array of the values that
  `query()` gives.
- Two columns with the same name raise `UsageError`.

### Progress

`on_progress=` is a function that is called with a `chconn.Progress` for each report the server
sends while the query runs, about ten a second:

```python
read = 0

def show(p):
    global read
    read += p.rows
    print(f"{read:,} rows read")

client.query("SELECT sym, avg(px) FROM trades GROUP BY sym", on_progress=show)
```

- Its fields are `rows`, `bytes`, `total_rows` (the rows the server found it has to read),
  `written_rows` and `written_bytes` (of an `INSERT ... SELECT` run by `command()`), and
  `elapsed_ns`. Each is what was added since the report before: sum them up.
- It runs on the thread that made the call, while that thread waits for the result; for a stream,
  while the stream is read. With `AsyncClient` it is a plain function, called on the event loop's
  thread.
- An exception it raises cancels the query, and the call raises it.
- It may use the client, but not the `Connection` that its query runs on: that raises
  `UsageError`.

## Insert

```python
import datetime as dt

import numpy as np

at = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
client.insert("trades", [(1001, "C", 1.5, at), (1002, "C", 2.5, at)],
              column_names=["id", "sym", "px", "at"])
client.insert("trades", [{"id": 1003, "sym": "D", "px": 1.0, "at": at}])
client.insert("trades", {"id": np.arange(2000, 2010, dtype=np.uint64), "px": np.zeros(10)})
client.insert_arrow("trades", table)
client.insert_df("trades", df)       # pandas
client.insert_df("trades", pl_df)    # polars
```

Each returns the number of rows written.

- `insert` takes a list of tuples (with `column_names`), a list of dicts (the first dict's keys
  name the columns), or a dict of columns, each any sequence: a list, a NumPy array, a `range`.
- Rows may also come from a generator or any other iterable. The first block of them is read before
  the insert starts and takes a connection, the others as the blocks are made, so the rows are
  never all in memory. The iterable may change a list, dict or array it gave, and give it again: the
  rows read ahead are copies. A value of a class the client does not know, or a `memoryview`, is not
  copied, so reading ahead stops at its row. The time the iterable takes after the first block
  counts towards `timeout=`.
  The columns of a dict of columns are read whole first.
- An iterable of more than one block may itself use the client, such as a query for each row or a
  `query_rows_stream`. It then needs a connection beside the insert's, so `pool_size` must have room
  for both: a call that gets no connection within 30 seconds raises `TimeoutError`. On a
  `Connection`, which is only one, such a call raises `UsageError`; with an async one it would wait
  for the insert for ever, so use the client there. Rows that are all read ahead need no second
  connection, once a stream they come from has ended.
- In a dict of columns, a column that is a one-dimensional, C-contiguous buffer of integers, floats
  or bools (a NumPy array, an `array.array`) is read straight from memory for the integer, float,
  `Bool`, `DateTime` and `DateTime64` types, with the same range checks; anything else (a strided or
  big-endian array, another target type) is read value by value. A NumPy `datetime64[s]`, `[ms]` or
  `[us]` array goes into `DateTime` and `DateTime64` value by value; `[ns]` and `[D]` arrays,
  `timedelta64` arrays and `NaT` raise `UsageError`. For speed, pass
  `a.astype("datetime64[s]").view("int64")` as epoch seconds.
- A masked item of a NumPy masked array, or `numpy.ma.masked` as a value, is a NULL, as `None` is.
- `insert_arrow` takes anything with `__arrow_c_stream__` or `__arrow_c_array__`: a
  `pyarrow.Table` or `RecordBatchReader`, a polars DataFrame, and so on. Columns are matched by
  name.
- `insert_df` takes a pandas DataFrame (converted with pyarrow, without the index) or a polars
  DataFrame.
- The INSERT names exactly the columns your data has; the table's other columns get their
  defaults.
- Each value is checked against the column's type as the server reports it. An integer out of
  range, a float too large for `Float32`, a `Decimal` that does not fit exactly, or a string too
  long for a `FixedString` raises `UsageError` naming the column and row. A NULL is accepted only
  by a `Nullable` column. When a Python conversion said why (a `TypeError`, `ValueError` or
  `ArithmeticError` of the value), that error is the `UsageError`'s `__cause__`. Any other
  exception from the value's own code (`KeyboardInterrupt`, `MemoryError`, an error raised by its
  `__index__` or its iterator) is raised as it is, with a note naming the column and row.
- A named Tuple takes a `tuple` or a `dict` keyed by its element names (all of them, and no
  others); an unnamed Tuple takes no `dict`. A `set` is refused for an Array or a Tuple, whose
  order it does not have.
- A naive `datetime`, or an Arrow timestamp without a zone, is read as UTC. An integer (a Python
  `int` or a NumPy one) is accepted as epoch seconds for `DateTime` and as raw ticks for
  `DateTime64`.
- pandas marks NaN as missing. So `insert_df` with a pandas DataFrame puts a NaN, `None` or `<NA>`
  into a `Nullable` column as NULL, and into a non-Nullable `Float32` or `Float64` column as NaN.
  A null of any other Arrow data is refused there.
- `LowCardinality(String)` and `LowCardinality(Nullable(String))` columns are sent
  dictionary-encoded, each block with its own dictionary. A `LowCardinality` column
  of any other type cannot be: an insert with one asks the server again with
  `low_cardinality_allow_in_native_format=0` (one extra round trip) and sends that insert's
  LowCardinality columns as plain values, which the server converts. Otherwise that setting in
  `settings=` is passed on as given. Inside a `Variant` or a `JSON` path the server keeps
  LowCardinality whatever the setting, and chconn sends those values dictionary-encoded too.

**Inserts are not atomic.** Data is sent in blocks of 65,536 rows, cut also at 16 MiB. A
`JSON` column's block has at most as many dynamic paths as its type keeps (`max_dynamic_paths`,
1024 by default), as the server's own blocks do: the paths first given in the block; any other
path goes in the row's shared data. If an insert fails part-way (a bad value, a server or network error, Ctrl-C), the blocks
sent before the failure may already be stored. The error says which block failed.
`InsertOutcomeUnknown` means the end of the insert was sent but its reply never arrived, so the
rows may or may not be written.

`command()` also runs `INSERT ... SELECT` and `INSERT ... VALUES` with the values written in the
SQL, and returns `None`. For data from Python, use `insert()`.

## Native data and chDB

`NativeData` reads data in ClickHouse's `Native` format from memory, without a server: a file written
with `INTO OUTFILE ... FORMAT Native`, or what `clickhouse-local` or [chDB](https://github.com/chdb-io/chdb),
ClickHouse inside Python, give for a query:

```python
import chdb

result = chdb.query("SELECT number AS id, toString(number) AS name FROM numbers(1000)", "Native")
data = chconn.NativeData(result.bytes())
rows = data.rows()        # a QueryResult, as query() gives
table = data.arrow()      # a pyarrow.Table, as query_arrow() gives
frame = data.df()         # a pandas.DataFrame, as query_df() gives
```

Reading chDB's `Native` output this way is faster than chDB's own DataFrame: 5M rows of an integer
and a string took about 120 ms here, against about 340 ms for chDB's `"DataFrame"` output. It also
keeps the data in ClickHouse's type system rather than Arrow's — each column's exact ClickHouse type
(`LowCardinality`, `Enum`, `Decimal`, `UUID`, `Map`, `Tuple`) travels with it — while still giving you
`arrow()`, `df()` and `polars()` from the same bytes.

There are also `polars()` and `np()`. `arrow()`, `df()` and `polars()` take `strings=` and
`low_cardinality=` as the client's methods do. The data is any bytes-like object: a `bytes` is
read where it is, and anything else, such as an `mmap` or a pyarrow `Buffer`, is copied first.

- The format drops the time zone of a `DateTime` column, also that of a `DateTime('Asia/Tokyo')`.
  Name it with `NativeData(data, timezone="Asia/Tokyo")`; the default is UTC. A `DateTime64` keeps
  its own.
- A query without rows may give no data at all, and then the result has no columns.
- Data that is cut or is not `Native` raises an error, mostly `chconn.NetworkError`, as such data from a
  server does.
- chDB is not a dependency of chconn; install it with `pip install chdb`.

## Sessions

`SET` and temporary tables live on one connection. `client.connection()` returns a `Connection`,
which has every method of `Client` and runs them all on one connection:

```python
with client.connection() as conn:
    conn.command("CREATE TEMPORARY TABLE ids (id UInt64)")
    conn.insert("ids", [(1,), (2,)], column_names=["id"])
    print(conn.query("SELECT px FROM trades WHERE id IN ids ORDER BY id").result_rows)
```

- The connection is taken from the pool, so it counts towards `pool_size` while the `with`
  block runs. When the block ends it is closed, never returned to the pool. So its `SET`s and
  temporary tables never reach any other call.
- It runs one call at a time. A call while a stream from it is still open raises `UsageError`:
  read or close the stream first.
- A `SET session_timezone = ...` run on it changes the values the server sends, but not the zone
  chconn labels a `DateTime` with (see [Time zones](#time-zones)). Pass `session_timezone` in
  `settings=` instead.

## asyncio

`AsyncClient` takes the same arguments as `Client` and has the same methods, as coroutines:

```python
import asyncio

async def main():
    async with chconn.AsyncClient("clickhouse://default@localhost:9000/default") as client:
        await client.insert("trades", [(3000, "E", 1.0)], column_names=["id", "sym", "px"])
        counts = await asyncio.gather(*(
            client.command("SELECT count() FROM trades WHERE sym = {s:String}", parameters={"s": s})
            for s in "ABCDE"))
        async with client.query_rows_stream("SELECT id, px FROM trades") as rows:
            total = 0
            async for _, px in rows:    # or rows.blocks(): one list of tuples per block
                total += px
        async with client.connection() as conn:
            await conn.command("SET max_threads = 2")

asyncio.run(main())
```

- `query_rows_stream`, `query_arrow_stream` and `connection` are for `async with`.
  `server_timezone` is a method to await.
- The waiting is done by the Rust runtime, not on the event loop. The Python values of a result
  are made on the loop's thread, one block at a time, so other tasks run between blocks. An insert
  reads its data on another thread: do not change the data, or use it elsewhere, until the insert
  is done.
- Cancelling a task, also by `asyncio.timeout`, cancels its query on the server. The
  `CancelledError` is raised at once, and the connection goes back to the pool when the query has
  stopped. A cancelled insert first waits until its data is no longer read; blocks sent before may
  be stored. Cancelled a second time meanwhile, it returns at once, and its data may still be read
  until the iterator gives its next row.
- A read of a stream that is cancelled, by `asyncio.wait_for(anext(it), 1)` say, loses nothing:
  the next `anext(it)` goes on with the same row or block.
- The client belongs to no event loop: it can be used from several, one after another or at once.
- On a loop that is never idle, inserts, `query_arrow`, `query_df` and `query_polars` can be slow:
  they need a second Python thread, which such a loop may keep waiting for seconds.
- On one `connection()`, calls made at the same time run one after another, but a call while a
  stream is open raises `UsageError`.

## DB-API

`chconn.dbapi` is a PEP 249 module, for code and tools that expect one:

```python
from chconn import dbapi

with dbapi.connect("clickhouse://default@localhost:9000/default") as con:
    cur = con.cursor()
    cur.executemany("INSERT INTO trades (id, sym, px) VALUES (%s, %s, %s)", [(4000, "F", 1.5), (4001, "F", 2.5)])
    cur.execute("SELECT id, px FROM trades WHERE sym = %(sym)s AND id IN %(ids)s", {"sym": "F", "ids": [4000, 4001]})
    print(cur.description[0][:2])    # ('id', 'UInt64')
    for id, px in cur:
        print(id, px)
```

`connect` takes the arguments of `Client`. A connection is one session: a `SET` and temporary
tables last until it is closed. `pandas.read_sql` works with it.

- Placeholders are `%(name)s` with a dict and `%s` with a sequence. Each becomes a server parameter
  with a type taken from the Python value; no value is ever put into the SQL text. For another type,
  write `{name:Type}` in the statement and pass a dict; both forms can be used together.
- After `IN`, pass a list or a tuple. For many items a list: a tuple of some 37,000 exceeds the
  server's `max_query_size`. For a `DateTime` or `Date` column pass datetimes as `IN %s`: many
  servers refuse `IN (%s, %s)`, fractions of a second, and a `None` in the list. With a `Date` column
  the server compares their day in UTC.
- A naive `datetime` is read as UTC, as in an insert. A `dict`, `timedelta` or `time` has no type of
  its own and is refused, and so is a list whose items have no common type.
- Servers before 26.8 may read a `Float64` parameter, like a number in the SQL, with
  an error in the last digit when it has many digits. A native insert, below, is always exact.
- The server names a column without an alias after its text, values included. So
  `SELECT hex(%s)` with `bytes` that are not UTF-8 raises `OperationalError`, as the name cannot be
  read, and the connection is closed. Give the column an alias: `SELECT hex(%s) AS h`.
- With parameters, `%%` is a `%`. Any other `%` stays as it is, so `7 % 4` and `LIKE 'a%'` need no
  doubling. Comments are not looked at. No placeholder works inside quotes: `'%s'` alone, or
  `'%(name)s'` with a name that was passed, raises. Without parameters the statement is sent as it is.
- `INSERT INTO t (a, b) VALUES (%s, %s)`, with only placeholders, is a native insert, and so is
  `INSERT INTO t VALUES (%s, %s)`, which asks the server for the columns first. `executemany` sends all
  rows as one, reading them from any iterable a part at a time. The values are those of
  `Client.insert`, and one that does not fit its column raises `DataError`.
- An `INSERT` with anything else in its `VALUES`, such as `upper(%s)`, goes to the server as text, once
  for each item, which is slow. The server then converts the values to the columns without our checks:
  300 in a `UInt8` is stored as 44, and `None` as 0.
- `fetchone`, `fetchmany` and `fetchall` read from the server as they go, and hold one block of rows
  at most. A new `execute` or `close()` cancels the rest. While a cursor has rows left, another cursor
  of the same connection cannot execute.
- `rowcount` is the number of rows of a native insert, and -1 for all else.
- The second item of a column in `description` is the ClickHouse type name. `STRING`, `BINARY`,
  `NUMBER` and `DATETIME` equal the names they stand for, also inside `Nullable` and `LowCardinality`.
- Inserts are saved at once. `commit()` does nothing, and `rollback()` raises `NotSupportedError`.
- Errors are the classes of PEP 249, with the `chconn` error as `__cause__` and the server's code in
  `.code`. On a connection that was lost, `execute` raises `OperationalError`: connect again. On one
  that you closed, it raises `InterfaceError`.

## Types

| ClickHouse | Arrow | Python row value |
| --- | --- | --- |
| Int8–Int64, UInt8–UInt64 | the same integer | `int` |
| Int128, UInt128, Int256, UInt256 | large_string, the decimal text | `int` |
| Float32, Float64 | float, double | `float` |
| BFloat16 | float | `float` |
| Bool | bool | `bool` |
| Decimal(P, S), P ≤ 38 | decimal128(P, S) | `decimal.Decimal` |
| Decimal(P, S), P > 38 | decimal256(P, S) | `decimal.Decimal` |
| String | large_string (string_view with `strings="view"`, large_binary with `strings="binary"`) | `str` |
| FixedString(N) | fixed_size_binary(N) | `bytes` (zero-padded) |
| Date, Date32 | date32 | `datetime.date` |
| DateTime, DateTime('tz') | timestamp[s, tz] | aware `datetime.datetime` |
| DateTime64(p[, 'tz']) | timestamp[s / ms / us / ns, tz], the unit that holds p | aware `datetime.datetime`, cut to µs |
| Time | duration[s] | `datetime.timedelta` |
| Time64(p) | duration[s / ms / us / ns], the unit that holds p | `datetime.timedelta`, cut to µs |
| IntervalSecond, IntervalDay, ... | int64, the count | `int`, the count |
| UUID | fixed_size_binary(16) | `uuid.UUID` |
| IPv4 | uint32 | `ipaddress.IPv4Address` |
| IPv6 | fixed_size_binary(16) | `ipaddress.IPv6Address` |
| Enum8, Enum16 | dictionary(int16 / int32 → string) | `str` (the name) |
| Nullable(T) | T, nullable | `None` for NULL |
| LowCardinality(T) of a String or FixedString | dictionary(int32 → T) (T with `low_cardinality="values"`) | the value |
| LowCardinality(T) of any other type | as T | as T |
| Array(T) | large_list(T) | `list` |
| Map(K, V) | map(K, V) | `dict` |
| Tuple(...) | struct, with the element names | `tuple` |
| Point, Ring, LineString, MultiLineString, Polygon, MultiPolygon | the Tuple and Array types they are made of | `tuple` of two `float`s, and `list`s of them |
| SimpleAggregateFunction(f, T) | as T | as T |
| Nothing (as in `SELECT NULL` or `[]`) | null | `None` |
| Variant(...) | large_string, JSON text | the member's value |
| Dynamic | large_string, JSON text | the value, as its type gives it |
| JSON | large_string, JSON text | `dict` |

- Every Arrow field carries the metadata `chconn:type`, the ClickHouse type name. List items and
  map values are always marked nullable on the Arrow side; the metadata keeps the exact type.
- UUID is a plain `fixed_size_binary(16)` in the byte order of its text form, with no Arrow
  extension type.
- Sub-microsecond `DateTime64` and `Time64` values survive on the Arrow path. Python's
  `datetime` and `timedelta` cannot hold them, so the row path cuts them to microseconds,
  towards the past.
- Arrow and NumPy hold `DateTime64(7)` and finer as nanoseconds, which only reach from 1677 to
  2262: a value outside raises `UnsupportedError`. Cast the column to `DateTime64(6)`, or select it
  as rows.
- No Arrow integer is 128 or 256 bits wide, so those types are decimal text in Arrow:
  `pl.col("x").cast(pl.Int128)` or `int(x)` turns it back. (ClickHouse's own Arrow output uses
  little-endian `fixed_size_binary`, which pandas cannot load inside a list.)
- `Decimal` with P > 38 is `decimal256`, which polars cannot load: `query_polars` raises
  `UnsupportedError` for such a column, before reading any rows. Use `query_arrow` or `query_df`,
  or cast it in the query.
- `Time` and `Time64` are Arrow durations, since they can be negative and past 24 hours
  (ClickHouse's own `time32`/`time64` cannot hold that). `BFloat16` widens exactly to `float`.
- On insert, values convert back from `int`, `float`, `str` or `bytes`, `date`, `datetime`,
  `timedelta`, `Decimal`, `UUID`, `IPv4Address` and `IPv6Address` (or their text), an enum's name
  or value, `list`, `tuple`, `dict`, and `None`. From Arrow: any integer width into any integer
  column (range-checked), and into a float or Decimal one; double into Float32 and BFloat16; any
  string or binary layout into String, FixedString, LowCardinality and Enum; timestamps of any unit
  and date32/date64 into the date and time types; durations, time32 and time64 into Time and
  Time64; decimals of any width, rescaled exactly; fixed_size_binary(16) into UUID and IPv6; uint32
  into IPv4; and lists of any layout (list, list_view, their large forms, fixed_size_list), maps
  and structs into Array, Map and Tuple. Each type's own Arrow form above goes back in unchanged.
- A float column takes an `int` or an Arrow integer only when it holds it exactly; a `float`, a
  `Decimal` or a NumPy `longdouble` is rounded to the nearest value the type has.
- An Int128 to UInt256 takes an `int` or its decimal text (from rows or Arrow strings), any Arrow
  integer, a decimal of scale 0, or ClickHouse's little-endian `fixed_size_binary`.
- A Date or Date32 column keeps the day of a `datetime` or an Arrow date64 and cuts the time of
  day; where the type is inferred (Dynamic, an untyped JSON path) such a value keeps its time, or is
  refused.
- A Date32 or DateTime64 outside the years 1900 to 2299 is stored right and reads back right, but
  before ClickHouse 26.7 the server's own text and date functions show it as another date
  (1899-12-31 as 2299-12-31 on 25.8, as 1900-01-01 on 26.3).
- `Time` takes a `timedelta` of whole seconds or an `int` of seconds; `Time64(p)` a `timedelta`
  that p digits of fraction hold, or an `int` of raw ticks. A finer value is refused, not cut, from
  rows and from Arrow durations alike. `Time` lies within ±999:59:59 and `Time64(p)` within
  ±999:59:59 and a fraction below the next second (999:59:59.999 for p = 3), the range the server
  keeps. An `Interval` takes its count as an `int`. `BFloat16` keeps the upper 16 bits of the
  float, as the server's `toBFloat16` does.
- A geo type takes what its Tuple and Array types take; a `SimpleAggregateFunction(f, T)` what T
  takes; `Nothing` only `None` (from Arrow, a null array).
- An Arrow struct fills a named Tuple by field name: every element's name, and no other. It fills
  by position when the Tuple has no names, or when the fields are named "1", "2", ... or "".
- Any other type raises `chconn.UnsupportedError` naming the column, as soon as the result's
  header arrives, even when the result has no rows. See [Not in 0.4](#not-in-04).

### JSON, Variant and Dynamic

- A `JSON` row is a `dict`, its dotted paths nested: `a.b` is `{"a": {"b": ...}}`. A path that is
  NULL or absent in the row is left out, except a typed path, which always has its value (`None`
  for a NULL). Paths kept in the column's shared data (past `max_dynamic_paths`) are read like the
  others. An array of objects, `Array(JSON)`, is a `list` of `dict`s.
- A path that has a value and paths below it (`a` and `a.b`, which JSON text such as
  `{"a": 1, "a.b": 2}` makes) keeps both: the value under its key and the paths below as dotted
  keys beside it, `{"a": 1, "a.b": 2}`, in rows and in Arrow text alike. Such a `dict` inserts back
  as the same paths. A path more than 1,000 levels deep comes back as one dotted key.
- With `json_type_escape_dots_in_keys=1` the server stores a dot inside a key as `%2E`, and
  chconn returns the path as stored (`{"a%2Eb": 1}`), as `toJSONString` does when the reading query
  does not set it. The client cannot always know the setting (a profile may set it), so it does
  not unescape; nor does it escape the dots of the keys it inserts.
- A `Variant` or `Dynamic` value is the plain Python value of its type, and `None` for NULL.
- In Arrow, all three are JSON text in a string column: polars cannot work with the
  `arrow.json` extension type, so the column has none. The text is what the server's
  `toJSONString` writes, but every 64-bit and wider integer and every decimal is a bare number,
  `DateTime` and `DateTime64` are ISO 8601 in UTC (`"2020-01-02T03:04:05.500Z"` for a
  `DateTime64(3)`), NaN and infinity
  are `null`, a Map is an object, and a Tuple is an object when all its elements are named.
- A `JSON` value to insert is a `dict` (nested, or with dotted keys) or a `str` of JSON text; from
  Arrow, a string column of JSON text or a struct column (into `Nullable(JSON)` too, a null as
  NULL). A typed path takes what its type takes. Any other path's type is inferred from the value:
  `str` String, `bool` Bool, `int` Int64 (UInt64 above the Int64 maximum), `float` Float64, a
  NumPy `float32` Float32, `datetime` DateTime64(6) (DateTime64(9) for a pandas `Timestamp` with
  nanoseconds), `date` Date32, `Decimal` the Decimal that holds it, `UUID`, `IPv4Address`,
  `IPv6Address`, a `list` an Array of its values' common type, and a `list` of `dict`s
  `Array(JSON(max_dynamic_types=16, max_dynamic_paths=256))`. The common type of `int`s and
  `float`s is Float64, and an `int` it cannot hold exactly is refused; of `Decimal`s, the Decimal
  that holds them all. An empty `list` is Array(String); from Arrow an empty list is an Array of
  the type its items would take (Array(Int64) for a list of int32). Lists nest at most 31 deep, as deep as a type may.
- `None` leaves the path out; at a typed path, the path then takes its type's default, as when the
  server reads JSON text without it. Paths a `SKIP` names are left out, and those a `SKIP REGEXP`
  matches as the connected server matches them: anywhere in the path (26.1 and newer, unless
  `type_json_use_partial_match_to_skip_paths_by_regexp` is 0 for the insert) or as a whole. A
  pattern that chconn cannot match as the server's RE2 does (one with `\pL`, say) is
  refused when a path has to be matched. Unlike the server, a typed path that a `SKIP REGEXP`
  matches keeps its value, a string that looks like a date stays a String, and an Array's items are
  not Nullable.
- JSON text is read as the server reads it: an object at the top, nested at most 1,000 deep, with
  no NaN, Infinity or number past Float64. A string at a typed path of a JSON type is refused,
  while a `str` there in a `dict` is JSON text. A key given twice in one object is refused (the
  server takes some such objects). A number at a typed path of a Decimal type is that decimal exactly
  (the server goes through Float64). At a DateTime64 path a number with a fraction is seconds
  since the epoch, and one with more decimals than the type holds is refused; an integer is read as
  the server reads it: seconds on 24.8 and on 26.8 and later, ticks from 25.8 to 26.7 or when the
  insert's `input_format_read_datetime_number_as_raw_value` is 1, and refused on a server between
  24.8 and 25.8, whose rule chconn does not know. A string at a Date path is `YYYY-MM-DD`, at a
  DateTime one ISO 8601 (`2020-01-02T03:04:05.5Z`, a space for the `T`, an offset `+01:00`; without
  one, a time in the column's zone, else the server's), at a Time one `[-]HH:MM:SS[.f]`: the forms
  that chconn and the server write. Any other string there is refused, as is one the type does not
  hold exactly, and `true` or `false` at a time, Decimal or Enum path. These rules are not for a
  typed path of a Variant: there a string goes only to an Enum or string member and a number only
  to a numeric one, where the server also tries dates and times. A `dict` or `list` nested deeper
  than 1,000, or one that holds itself, is refused too.
- An Arrow type nested more than 100 deep is refused.
- A `Dynamic` value is inferred the same way, and a `dict` becomes that same JSON type. From
  Arrow, each value takes its Arrow type's ClickHouse type: a struct is a named Tuple (a field
  named "" is refused), and a timestamp with a fixed offset is UTC.
- A `Variant` value goes into a member that holds it exactly, and is refused when none does: a
  `float` into Float32 only when the double is a float32, a `datetime` into a `DateTime64(p)` only
  when p digits hold its fraction (and never into a Date), a `timedelta` into `Time` only in whole
  seconds, a `str` into a FixedString only of its exact length, an `int` into a float type, an
  Interval or BFloat16 only when it is exact. A `list`, `tuple` or `dict` fits a member by all its
  items, and a named Tuple takes a `dict` by its keys. Of the members that hold a value, an `int`
  goes to the narrowest integer, then a Decimal, then a float type; a `str` to an Enum that has it
  as a name, then String, then FixedString (UUID and the IP types take only their Python objects);
  a `datetime` to the finest DateTime64, then DateTime. A `bool` goes to Bool, and to an integer
  member only when there is no Bool; an `int` 0 or 1 to Bool only when no other member holds it.
  From Arrow a value also goes only into a member that holds it exactly, but the member must take
  the Arrow type as a column of its own would, and the choice is by the Arrow type: an empty list,
  or a value that two members hold, may go to another member than from rows. A
  fixed_size_binary(16) goes to UUID, then IPv6, before String and the integers; a uint32, and no
  other integer, may go to IPv4: when no integer member is 32-bit, or none holds it, and inside a
  list, map or struct only when none holds it; a struct fills a named Tuple by field name.
- Nothing is guessed: a value that has no type to go into (a `None` inside a list, a list mixing
  `int` and `str`, an `int` beyond UInt64, an object of another class) raises `UsageError` naming
  the column, the row and the path, and no part of that row is written.
- A `JSON` row read as a `dict`, or as Arrow JSON text, inserts back as the same paths and values,
  but a dynamic path takes the type inferred anew: a `UInt8` path comes back as Int64. JSON text
  read from a `Variant` or `Dynamic` column does not insert back as the same types: a JSON number
  or string has lost its ClickHouse type. Insert the row values, or cast in SQL.

## Time zones

A `DateTime` is an instant, so chconn always returns it with a zone: a zoned Arrow timestamp, or
an aware `datetime`. The zone is the first of:

1. the column's own zone, as in `DateTime('Asia/Tokyo')`;
2. `session_timezone`, if the query's `settings=` or the client's settings set it;
3. the server's time zone, from its hello (`client.server_timezone`);
4. UTC, when the server sends none.

Only `settings=` count for rule 2: a `SET session_timezone` run inside `connection()` is not seen.

The row path finds zones with `zoneinfo`. Where the system has no zone database (Windows), it
uses the `tzdata` package, which chconn installs there; a zone it cannot find raises
`UnsupportedError` naming it.

## Errors

chconn's own errors are subclasses of `chconn.Error`. Python's also arrive as they are:
`KeyboardInterrupt` on Ctrl-C, `ImportError` when a method's pyarrow, pandas, polars or numpy is
missing (raised before the query is sent), and `TypeError` for an argument of the wrong type.

| Class | When |
| --- | --- |
| `ServerError` | the server returned an exception: `.code`, `.name` (the name the server sent), `.message`, `.stack_trace` |
| `NetworkError` | I/O, a broken connection, a protocol error, or over HTTP an answer that is not from ClickHouse |
| `TimeoutError` | a connect, pool or query timeout; also a builtin `TimeoutError` |
| `SchemaError` | columns that do not match |
| `UsageError` | a call that does not fit its arguments, a bad value, or a closed client |
| `UnsupportedError` | a type or mode this version does not handle |
| `LimitError` | a size or nesting depth beyond what is accepted |
| `InsertOutcomeUnknown` | an insert's end was sent but its reply was not read |

```python
try:
    client.query("SELECT * FROM no_such_table")
except chconn.ServerError as e:
    print(e.code, e.name, e.message)    # 60 = UNKNOWN_TABLE
```

## Threads, Ctrl-C and fork

- Waiting on the server releases the GIL, so other threads keep running during a query.
- Ctrl-C during a call raises `KeyboardInterrupt` within about 100 ms and cancels the query.
- chconn runs one background Rust runtime per process, with `min(4, cores)` threads. Set
  `CHCONN_THREADS` to change that.
- After `os.fork()`, the child can keep using a `Client` made in the parent: it opens connections
  of its own. A `Connection` made in the parent raises `UsageError` in the child.

```python
client.command("DROP TABLE trades")
client.close()
```

## Not in 0.4

- `AggregateFunction` states and the old `Object('json')`. A column of any of them raises
  `UnsupportedError`.
- From rows, a `Variant` member that itself holds a `Variant` or `Dynamic`, such as
  `Array(Dynamic)`, and from JSON text a number with a fraction for a Decimal member of a
  `Variant`: such a value goes to another member or is refused.
- In `chconn.dbapi`: `callproc`, `nextset` and an async version. There is no SQLAlchemy dialect.

## License

MIT


[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2Fchconn-drivers%2Fchconn-py.svg?type=large)](https://app.fossa.com/projects/git%2Bgithub.com%2Fchconn-drivers%2Fchconn-py?ref=badge_large)