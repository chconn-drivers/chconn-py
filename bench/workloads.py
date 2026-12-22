"""Workloads shared by every client and the runner: schema, SQL, the data an insert writes, and the
checksum every client computes over what it read or wrote. A port of chconn-rs
`bench/competitors/src/workload.rs`; the checksum format is the same, `u:f*4:sl:sc:nul:t`.
"""

import calendar
from dataclasses import dataclass

WORKLOADS = ["select", "wide-select", "insert", "wide-insert"]

# Rows per inserted block, where the client lets us choose.
BLOCK_ROWS = 65_536
# Rows per block of the wide select table's fill: one MergeTree granule, near what a MergeTree read
# of 200 columns gives.
WIDE_BLOCK_ROWS = 8_192
# DateTime values start here.
BASE = 1_000_000_000
WIDE_COLUMNS = 200

U64, F64, STR, NSTR, LCSTR, DT = "u64", "f64", "str", "nstr", "lcstr", "dt"
WIDE_KINDS = [U64, F64, STR, NSTR, LCSTR]
CH_TYPE = {U64: "UInt64", F64: "Float64", STR: "String", NSTR: "Nullable(String)",
           LCSTR: "LowCardinality(String)", DT: "DateTime('UTC')"}
STRS = (STR, NSTR, LCSTR)


def is_wide(workload):
    return workload.startswith("wide")


def is_insert(workload):
    return workload.endswith("insert")


def full_rows(workload):
    return 100_000 if is_wide(workload) else 5_000_000


def _text_sql(v):
    return f"if({v} % 10 = 3, concat(toString({v}), 'é'), toString({v}))"


def schema(workload):
    """`(name, kind, sql)` of each column of a workload's schema."""
    if not is_wide(workload):
        return [("id", U64, "number"), ("s", STR, _text_sql("number")), ("f", F64, "number / 4"),
                ("t", DT, f"toDateTime({BASE} + number, 'UTC')")]
    cols = []
    for k in range(WIDE_COLUMNS):
        kind = WIDE_KINDS[k % len(WIDE_KINDS)]
        v = f"(number + {k})"
        sql = {U64: v, F64: f"{v} / 4", STR: _text_sql(v),
               NSTR: f"if({v} % 10 = 0, NULL, {_text_sql(v)})",
               LCSTR: f"toLowCardinality({_text_sql(f'({v} % 100)')})"}[kind]
        cols.append((f"c{k}", kind, sql))
    return cols


def names(workload):
    return [n for n, _, _ in schema(workload)]


def kinds(workload):
    return [k for _, k, _ in schema(workload)]


def table_of(workload):
    return {"select": "chconn_bench_select", "insert": "chconn_bench_insert",
            "wide-insert": "chconn_bench_wide_insert", "wide-select": "chconn_bench_wide"}.get(workload)


def select_sql(workload):
    """The statement a select workload runs."""
    return f"SELECT {', '.join(names(workload))} FROM {table_of(workload)}"


def create_table_sql(table, workload):
    cols = ", ".join(f"{n} {CH_TYPE[k]}" for n, k, _ in schema(workload))
    return f"CREATE TABLE {table} ({cols}) ENGINE = Memory"


def fill_sql(table, workload, rows):
    """Fills a select workload's table. A Memory table returns the blocks it was filled with, so
    the fill sets their size: 65,536 rows for the narrow table, 8,192 for the wide one."""
    b = WIDE_BLOCK_ROWS if is_wide(workload) else BLOCK_ROWS
    return (f"INSERT INTO {table} {source_sql(workload, rows)} SETTINGS max_block_size = {b}, "
            f"max_insert_block_size = {b}, min_insert_block_size_rows = 0, min_insert_block_size_bytes = 0")


def source_sql(workload, rows):
    """The workload's data as a subquery over `numbers(rows)`."""
    return f"SELECT {', '.join(f'{sql} AS {n}' for n, _, sql in schema(workload))} FROM numbers({rows})"


def checksum_sql(source, workload):
    """`rows, u, f*4, sl, sc, nul, t` of `source` (a table or a subquery), computed by the server."""
    s = schema(workload)

    def total(ks, expr):
        parts = [f"sum({expr(n)})" for n, k, _ in s if k in ks]
        return f"coalesce({' + '.join(parts)}, 0)" if parts else "0"

    def last(n):
        # The last character's code point, decoded from its UTF-8 bytes (BMP only: up to 3 bytes).
        c = f"substringUTF8({n}, -1)"

        def b(i):
            return f"toUInt32(reinterpretAsUInt8(substring({c}, {i}, 1)))"

        return (f"multiIf(empty({n}), 0, length({c}) = 1, {b(1)}, length({c}) = 2, "
                f"bitAnd({b(1)}, 31) * 64 + bitAnd({b(2)}, 63), "
                f"bitAnd({b(1)}, 15) * 4096 + bitAnd({b(2)}, 63) * 64 + bitAnd({b(3)}, 63))")

    nulls = [f"countIf(isNull({n}))" for n, k, _ in s if k == NSTR]
    return (f"SELECT toUInt64(count()), toUInt64({total([U64], str)}), "
            f"toUInt64(({total([F64], str)}) * 4), toUInt64({total(STRS, lambda n: f'lengthUTF8({n})')}), "
            f"toUInt64({total(STRS, last)}), toUInt64({' + '.join(nulls) if nulls else '0'}), "
            f"toUInt64({total([DT], lambda n: f'toUInt32({n})')}) FROM ({source})")


def text(n):
    """The string of row value `n`: its number, with `é` appended when `n % 10 == 3`."""
    return f"{n}é" if n % 10 == 3 else str(n)


def narrow_rows(rows):
    """The insert workload's rows as tuples `(id, s, f, t)`; `t` is epoch seconds."""
    return [(i, f"{i}é" if i % 10 == 3 else str(i), i / 4, BASE + i) for i in range(rows)]


def _wide_value(kind, v):
    if kind == U64:
        return v
    if kind == F64:
        return v / 4
    if kind == STR:
        return text(v)
    if kind == NSTR:
        return None if v % 10 == 0 else text(v)
    return text(v % 100)


def wide_rows(rows):
    """The wide-insert workload's rows as tuples of 200 values, as the wide schema makes them."""
    ks = list(enumerate(kinds("wide-insert")))
    return [tuple(_wide_value(k, i + j) for j, k in ks) for i in range(rows)]


def insert_rows(workload, rows):
    return wide_rows(rows) if is_wide(workload) else narrow_rows(rows)


def columns(workload, rows):
    """The insert workload's data as a dict of columns: NumPy arrays for numbers and for DateTime
    (`int64` epoch seconds), lists of `str` for strings (None for NULL)."""
    import numpy as np

    n = np.arange(rows, dtype=np.uint64)
    out = {}
    for j, (name, kind, _) in enumerate(schema(workload)):
        k = j if is_wide(workload) else 0
        if kind == U64:
            out[name] = n + np.uint64(k)
        elif kind == F64:
            out[name] = (n + np.uint64(k)) / 4
        elif kind == DT:
            out[name] = np.arange(BASE, BASE + rows, dtype=np.int64)
        else:
            out[name] = [_wide_value(kind, i + k) for i in range(rows)]
    return out


def arrow_table(workload, rows):
    """The insert workload's data as a `pyarrow.Table`: DateTime as `timestamp[s, UTC]`, strings
    as `string`."""
    import pyarrow as pa

    arrays = {}
    for (name, kind, _), col in zip(schema(workload), columns(workload, rows).values()):
        if kind == DT:
            arrays[name] = pa.array(col, pa.int64()).cast(pa.timestamp("s", "UTC"))
        elif kind in STRS:
            arrays[name] = pa.array(col, pa.string())
        else:
            arrays[name] = pa.array(col)
    return pa.table(arrays)


@dataclass(frozen=True)
class Expected:
    rows: int
    checksum: str


class Sum:
    """All sums are exact: `f` values are multiples of 1/4 below 2^51, reported as `f * 4`."""

    def __init__(self):
        self.rows = self.u = self.sl = self.sc = self.nul = self.t = 0
        self.f = 0.0

    def str(self, s):
        # String lengths in characters; every test character is in the BMP.
        self.sl += len(s)
        if s:
            self.sc += ord(s[-1])

    def checksum(self):
        return f"{self.u}:{int(self.f * 4)}:{self.sl}:{self.sc}:{self.nul}:{self.t}"

    def expected(self):
        return Expected(self.rows, self.checksum())


def _epoch(v):
    if isinstance(v, int):
        return v
    if v.tzinfo is None:  # every DateTime here is UTC
        return calendar.timegm(v.timetuple())
    return int(v.timestamp())


def fold_rows(rows, workload):
    """Folds a list of row tuples. The same loop for every row client."""
    s = Sum()
    ks = list(enumerate(kinds(workload)))
    width = len(ks)
    for r in rows:
        if len(r) != width:
            raise ValueError(f"row {s.rows} has {len(r)} values, the schema has {width} columns")
        s.rows += 1
        for i, k in ks:
            v = r[i]
            if k == U64:
                s.u += v
            elif k == F64:
                s.f += v
            elif k == DT:
                s.t += _epoch(v)
            elif v is None:
                s.nul += 1
            else:
                s.str(v)
    return s.expected()


def _fold_strings(s, col):
    import pyarrow as pa
    import pyarrow.compute as pc

    if pa.types.is_dictionary(col.type):
        col = pa.chunked_array([c.dictionary.cast(pa.large_string()).take(c.indices) for c in col.chunks],
                               pa.large_string())
    if not (pa.types.is_large_string(col.type) or pa.types.is_string(col.type)):
        col = col.cast(pa.large_string())  # binary, string_view
    s.nul += col.null_count
    s.sl += pc.sum(pc.utf8_length(col)).as_py() or 0
    # Last character's code point: count each distinct last character.
    counts = pc.value_counts(pc.drop_null(pc.utf8_slice_codeunits(col, -1)))
    for ch, n in zip(counts.field("values").to_pylist(), counts.field("counts").to_pylist()):
        if ch:
            s.sc += ord(ch) * n


def fold_arrow(table, workload):
    """Folds a pyarrow.Table with pyarrow.compute. The same code for every columnar client."""
    import pyarrow as pa
    import pyarrow.compute as pc

    if table.num_columns != len(schema(workload)):
        raise ValueError(f"result has {table.num_columns} columns, the schema has {len(schema(workload))}")
    s = Sum()
    s.rows = table.num_rows
    for (name, k, _), col in zip(schema(workload), table.columns):
        if k == U64:
            s.u += pc.sum(col).as_py() or 0
        elif k == F64:
            s.f += pc.sum(col).as_py() or 0.0
        elif k == DT:
            if pa.types.is_timestamp(col.type):
                col = col.cast(pa.timestamp("s", col.type.tz)).cast(pa.int64())
            s.t += pc.sum(col.cast(pa.int64())).as_py() or 0
        else:
            _fold_strings(s, col)
    return s.expected()


def fold_pandas(df, workload):
    import pyarrow as pa

    return fold_arrow(pa.Table.from_pandas(df, preserve_index=False), workload)


def fold_polars(df, workload):
    return fold_arrow(df.to_arrow(), workload)


def fold_columns(cols, workload):
    """Folds a sequence of columns (lists, tuples or NumPy arrays), one per schema column."""
    import numpy as np
    import pyarrow as pa

    arrays = []
    for (_, k, _), c in zip(schema(workload), cols):
        if k == DT and not isinstance(c, np.ndarray):
            c = [_epoch(v) for v in c]
        elif isinstance(c, np.ndarray) and c.dtype == object:
            c = c.tolist()
        arrays.append(pa.array(c))
    return fold_arrow(pa.table(arrays, names=names(workload)[:len(arrays)]), workload)


def fold_np(arr, workload):
    """Folds a NumPy result: a structured array, or a 2-D object array of rows."""
    if arr.dtype.names:
        return fold_columns([arr[n] for n in arr.dtype.names], workload)
    return fold_columns([arr[:, i] for i in range(arr.shape[1])], workload)
