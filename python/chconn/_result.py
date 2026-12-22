"""Row results: `QueryResult`, and iteration over a `RowStream`."""


class QueryResult:
    """A whole result as a list of tuples."""

    __slots__ = ("column_names", "column_types", "result_rows", "query_id")

    def __init__(self, column_names, column_types, result_rows, query_id):
        self.column_names = column_names
        self.column_types = column_types
        self.result_rows = result_rows
        self.query_id = query_id

    @property
    def row_count(self):
        return len(self.result_rows)

    @property
    def first_row(self):
        """The first row, or `None` when there are no rows."""
        return self.result_rows[0] if self.result_rows else None

    def named_results(self):
        """Each row as a `dict` of column name to value."""
        names = self.column_names
        for row in self.result_rows:
            yield dict(zip(names, row))


def blocks(stream):
    """Each block of `stream` as a list of tuples."""
    while (block := stream._next_block()) is not None:
        yield block


def rows(stream):
    """Each row of `stream` as a tuple."""
    for block in blocks(stream):
        yield from block
