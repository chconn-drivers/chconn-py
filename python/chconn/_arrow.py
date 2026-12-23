"""Arrow, pandas and polars results from an `ArrowStream`. pyarrow, pandas
and polars are imported only by the function that needs them."""

import sys


def _reraise(stream, exc):
    """Raises the stream's own exception (a `chconn.Error`, or a
    `KeyboardInterrupt`) in place of `exc`, the consumer's text-only report
    of it."""
    err = stream._take_error()
    if err is None:
        raise exc
    raise err from None


def imports(then):
    """Imports what the function `then` needs, so that a missing package
    raises before the query is sent."""
    if then == "to_polars":
        import polars  # noqa: F401
        return
    import pyarrow  # noqa: F401
    if then == "to_pandas":
        import pandas  # noqa: F401


def read_all(stream):
    """The whole result as a `pyarrow.Table`."""
    import pyarrow as pa

    try:
        return pa.RecordBatchReader.from_stream(stream).read_all()
    except Exception as e:
        _reraise(stream, e)


def to_pandas(stream):
    """The whole result as a `pandas.DataFrame`."""
    return read_all(stream).to_pandas()


def to_polars(stream):
    """The whole result as a `polars.DataFrame`, imported without pyarrow."""
    import polars as pl

    try:
        return pl.DataFrame(stream)
    except Exception as e:
        _reraise(stream, e)


def batches(stream):
    """Each block as a `pyarrow.RecordBatch`."""
    import pyarrow as pa

    reader = pa.RecordBatchReader.from_stream(stream)
    while True:
        try:
            batch = reader.read_next_batch()
        except StopIteration:
            return
        except Exception as e:
            _reraise(stream, e)
        yield batch


class _Schema:
    """A schema capsule, for `pyarrow.schema`."""

    def __init__(self, capsule):
        self._capsule = capsule

    def __arrow_c_schema__(self):
        return self._capsule


def schema(capsule):
    """The `pyarrow.Schema` in an `arrow_schema` capsule."""
    import pyarrow as pa

    return pa.schema(_Schema(capsule))


def object_column(data):
    """The name of the first column of the polars `data` with an Object in
    it, which polars exports as the addresses of its Python objects, with
    nothing in the Arrow schema that says so; None if there is none."""
    pl = sys.modules.get("polars")
    if pl is None:
        return None
    if isinstance(data, pl.DataFrame):
        columns = data.schema.items()
    elif isinstance(data, pl.Series):
        columns = [(f.name, f.dtype) for f in getattr(data.dtype, "fields", ())]
    else:
        return None
    return next((name for name, t in columns if _has_object(t)), None)


def _has_object(t):
    """Whether the polars type `t` is Object, or has one inside."""
    if t.is_object():
        return True
    inner = [f.dtype for f in getattr(t, "fields", ())] + [getattr(t, "inner", None)]
    return any(_has_object(i) for i in inner if i is not None)


def from_df(df):
    """Arrow data for the pandas or polars DataFrame `df` (or a subclass),
    and whether it came from pandas; None for anything else. pandas and
    polars are only checked when already imported: `df` cannot be one of
    theirs otherwise."""
    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(df, pd.DataFrame):
        try:
            import pyarrow as pa
        except ImportError as e:
            raise ImportError(
                "inserting a pandas DataFrame needs pyarrow: pip install chconn[pandas]"
            ) from e
        return pa.Table.from_pandas(df, preserve_index=False), True
    pl = sys.modules.get("polars")
    if pl is not None and isinstance(df, pl.DataFrame):
        return df, False
    return None
