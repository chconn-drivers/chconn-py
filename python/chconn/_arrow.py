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
