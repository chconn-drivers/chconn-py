"""PEP 249 (DB-API 2.0) over a `Client` with one pinned connection.

ClickHouse has no transactions to speak of: `commit()` does nothing and
`rollback()` raises. A parameter is sent beside the query as a server parameter,
never put into its text.
"""

import re
import time
import weakref
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime, timezone
from datetime import time as _time
from decimal import Decimal
from ipaddress import IPv4Address, IPv6Address
from uuid import UUID

import chconn

from ._native import _is_insert
from ._params import _masked, _ns

apilevel = "2.0"
threadsafety = 1
paramstyle = "pyformat"


# Exceptions


class Warning(Exception):  # noqa: A001  PEP 249's name
    """Never raised: ClickHouse sends no warnings."""


class Error(Exception):
    """Base class of the errors; `code` is the server's error code, or `None`."""

    code = None


class InterfaceError(Error):
    """A cursor or a connection used after its `close()`."""


class DatabaseError(Error):
    """An error of the server or the connection that no other class names."""


class DataError(DatabaseError):
    """A value that does not fit."""


class OperationalError(DatabaseError):
    """The connection failed or was lost, or a limit or a timeout was reached."""


class IntegrityError(DatabaseError):
    """A row that a `CONSTRAINT` of the table refuses."""


class InternalError(DatabaseError):
    """A logical error of the server."""


class ProgrammingError(DatabaseError):
    """A wrong statement, or parameters that do not match it."""


class NotSupportedError(DatabaseError):
    """What ClickHouse or chconn does not do."""


# Server error codes; any other one is a DatabaseError.
_CODES = {
    ProgrammingError: {
        10, 16, 34, 35, 36, 42, 43, 44, 46, 47, 53, 57, 60, 62, 63, 80, 81, 82, 115, 179, 182, 184, 207,
        215, 352, 386, 456, 457},
    DataError: {6, 26, 27, 38, 41, 69, 70, 72, 131, 153, 190, 321, 349, 407, 441, 691},
    OperationalError: {
        3, 159, 160, 164, 192, 193, 194, 195, 201, 202, 209, 210, 236, 241, 242, 243, 279, 290, 307, 394,
        396, 497, 516, 999},
    NotSupportedError: {1, 48, 344},
    IntegrityError: {469},
    InternalError: {49},
}
_BY_CODE = {code: cls for cls, codes in _CODES.items() for code in codes}


def _translated(e, usage):
    """The error of this module for the `chconn.Error` `e`; a UsageError or
    SchemaError is a `usage`."""
    if isinstance(e, chconn.ServerError):
        cls = _BY_CODE.get(e.code, DatabaseError)
    elif isinstance(e, (chconn.NetworkError, chconn.TimeoutError, chconn.LimitError,
                        chconn.InsertOutcomeUnknown)):
        cls = OperationalError
    elif isinstance(e, chconn.UnsupportedError):
        cls = NotSupportedError
    elif isinstance(e, chconn.UsageError):
        if str(e).endswith("the connection is closed"):
            # By an error before: `Connection.close` lets no call get here.
            cls = OperationalError
        elif str(e).startswith(("a stream on this connection", "an insert on this connection")):
            cls = ProgrammingError    # by the rows of an insert, not a value of it
        else:
            cls = usage
    elif isinstance(e, chconn.SchemaError):
        cls = ProgrammingError
    else:
        cls = DatabaseError
    new = cls(str(e))
    new.code = getattr(e, "code", None)
    for note in getattr(e, "__notes__", ()):
        new.add_note(note)
    return new


@contextmanager
def _errors(usage=ProgrammingError):
    try:
        yield
    except chconn.Error as e:
        raise _translated(e, usage) from e


# Types


def _bare(name):
    """The type named `name` out of those that hold its values as they are, and
    whether it takes NULL."""
    null = False
    while True:
        outer, _, inner = name.partition("(")
        if outer in ("Nullable", "LowCardinality"):
            null = null or outer == "Nullable"
            name = inner[:-1]
        elif outer == "SimpleAggregateFunction":
            # Past the function, which may have arguments of its own.
            depth = 0
            for i, c in enumerate(inner):
                if c == "," and depth == 0:
                    break
                depth += (c == "(") - (c == ")")
            name = inner[i + 1:-1].strip()
        else:
            return name, null or outer in ("Variant", "Dynamic", "Nothing")


class _Type:
    """Equal to the names of the ClickHouse types it is made of, also inside
    Nullable, LowCardinality and SimpleAggregateFunction."""

    def __init__(self, name, pattern):
        self._name = name
        self._match = re.compile(pattern).fullmatch

    def __eq__(self, other):
        if isinstance(other, str):
            return self._match(_bare(other)[0].partition("(")[0]) is not None
        return self is other

    __hash__ = None

    def __repr__(self):
        return f"chconn.dbapi.{self._name}"


STRING = _Type("STRING", "String|Enum8|Enum16")
BINARY = _Type("BINARY", "FixedString")
NUMBER = _Type("NUMBER", r"U?Int\d+|B?Float\d+|Bool|Decimal\d*|Interval\w+")
DATETIME = _Type("DATETIME", "Date|Date32|DateTime|DateTime64|Time|Time64")
ROWID = _Type("ROWID", "(?!)")

Date = date
Time = _time
Timestamp = datetime
Binary = bytes


def DateFromTicks(ticks):  # noqa: N802
    """The local date at `ticks` seconds since the epoch."""
    return date.fromtimestamp(ticks)


def TimeFromTicks(ticks):  # noqa: N802
    """The local time of day at `ticks` seconds since the epoch."""
    return _time(*time.localtime(ticks)[3:6])


def TimestampFromTicks(ticks):  # noqa: N802
    """The instant `ticks` seconds since the epoch, in UTC."""
    return datetime.fromtimestamp(ticks, timezone.utc)


def _description(names, types):
    out = []
    for name, ty in zip(names, types):
        bare, null = _bare(ty)
        d = re.fullmatch(r"Decimal\((\d+), (\d+)\)", bare)
        precision, scale = map(int, d.groups()) if d else (None, None)
        out.append((name, ty, None, None, precision, scale, null))
    return out


# Parameters: the ClickHouse type of a Python value. A type is a tuple: its kind,
# and what `_common` needs to find the type of an Array's items.

_NONE = ("none",)
_INTS = [(f"{u}Int{bits}", 0 if u else -(1 << bits - 1), (1 << bits - (not u)) - 1)
         for bits in (64, 128, 256) for u in ("", "U")]


def _no_type(v, why="no ClickHouse type is chosen for it"):
    return ProgrammingError(f"a parameter of type {type(v).__qualname__}: {why}; write {{name:Type}} in "
                            "the statement, and pass a dict, to choose the type")


def _typed(v):
    """`v` as `chconn._params` formats it, and its type."""
    if _masked(v):
        v = None
    if getattr(v, "ndim", None) == 0 and v.dtype.kind in "biuf":  # a NumPy number
        v = v.item()
    if v is None:
        return v, _NONE
    if isinstance(v, bool):
        return v, ("Bool",)
    if isinstance(v, int):
        v = int(v)
        return v, ("int", v, v)
    if isinstance(v, float):
        return float(v), ("float",)
    if isinstance(v, str):
        return v, ("String",)
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v), ("String",)
    if isinstance(v, Decimal):
        _, digits, exp = v.as_tuple()
        if not isinstance(exp, int):
            raise _no_type(v, f"{v} is not a finite number")
        return v, ("decimal", max(len(digits) + exp, 0), max(-exp, 0))
    if isinstance(v, datetime):
        if v != v:
            raise _no_type(v, "NaT is no time; pass None for NULL")
        if v.utcoffset() is None:
            v = v.replace(tzinfo=timezone.utc)
        ns = _ns(v)
        if -1_000_000_000 < ns < 0:
            # As text in UTC, the zone of its type: `_params` refuses its epoch seconds.
            v = v.astimezone(timezone.utc).replace(tzinfo=None)
        whole = ns % 1_000_000_000 == 0 and 0 <= ns < 1_000_000_000 << 32
        return v, ("time", 0 if whole else 6 if ns % 1000 == 0 else 9)
    if isinstance(v, date):
        if not 1900 <= v.year <= 2299:
            raise DataError(f"{v} is out of range for a Date32 parameter, 1900-01-01 to 2299-12-31")
        return v, ("Date32",)
    for cls, name in ((UUID, "UUID"), (IPv4Address, "IPv4"), (IPv6Address, "IPv6")):
        if isinstance(v, cls):
            return v, (name,)
    if isinstance(v, list):
        items, types = _all(v)
        item = ("nothing",)
        for t in types:
            item = _common(item, t)
        return items, ("array", item)
    if isinstance(v, tuple):
        if not v:
            raise _no_type(v, "ClickHouse reads no empty tuple; an empty list is an empty Array")
        items, types = _all(v)
        return tuple(items), ("tuple", *types)
    raise _no_type(v)


def _all(values):
    pairs = [_typed(x) for x in values]
    return [x for x, _ in pairs], [t for _, t in pairs]


def _common(a, b):
    """The type of an Array's items that holds values of both types."""
    if a == b or b[0] == "nothing":
        return a
    if a[0] == "nothing":
        return b
    if _NONE in (a, b) or "null" in (a[0], b[0]):
        inner = [t[1] if t[0] == "null" else t for t in (a, b) if t != _NONE]
        t = inner[0] if len(inner) == 1 else _common(*inner)
        if t[0] not in ("array", "tuple"):
            return ("null", t)
    elif a[0] == b[0] == "int":
        return ("int", min(a[1], b[1]), max(a[2], b[2]))
    elif a[0] == b[0] == "decimal":
        return ("decimal", max(a[1], b[1]), max(a[2], b[2]))
    elif a[0] == b[0] == "time":
        return max(a, b)
    elif a[0] == b[0] == "array":
        return ("array", _common(a[1], b[1]))
    elif a[0] == b[0] == "tuple" and len(a) == len(b):
        return ("tuple", *map(_common, a[1:], b[1:]))
    elif {a[0], b[0]} == {"int", "float"}:
        i = a if a[0] == "int" else b
        if -(1 << 53) <= i[1] and i[2] <= 1 << 53:
            return ("float",)
    raise ProgrammingError("the items of a list parameter have no common type; write {name:Type} in the "
                           "statement, and pass a dict, to choose one")


def _name(t):
    """The ClickHouse name of a type."""
    kind = t[0]
    if kind == "none":
        return "Nullable(Nothing)"
    if kind == "null":
        return f"Nullable({_name(t[1])})"
    if kind == "nothing":
        return "Nothing"
    if kind == "int":
        for name, lo, hi in _INTS:
            if lo <= t[1] and t[2] <= hi:
                return name
        raise DataError("an int parameter is past 256 bits")
    if kind == "float":
        return "Float64"
    if kind == "decimal":
        if t[1] + t[2] > 76:
            raise DataError("a Decimal parameter has more than the 76 digits a Decimal holds")
        return f"Decimal({max(t[1] + t[2], 1)}, {t[2]})"
    if kind == "time":
        return f"DateTime64({t[1] or 6}, 'UTC')"
    if kind == "array":
        return f"Array({_item_name(t[1])})"
    if kind == "tuple":
        return f"Tuple({', '.join(map(_item_name, t[1:]))})"
    return kind


def _item_name(t):
    """The name of the type of an item. Datetimes that a `DateTime` holds are
    one: `IN` refuses to compare a `DateTime` or `Date` with a `DateTime64`.
    Not beside None: a `Date` is then `IN` nothing. Nor alone, where adding an
    interval could leave its range."""
    return "DateTime('UTC')" if t == ("time", 0) else _name(t)


# Statements

# What a statement is read as, to find its placeholders: quotes and comments first.
_TOKEN = re.compile(r"""
    (?P<quoted> '[^'\\]*(?:(?:\\.|'')[^'\\]*)*' | "[^"\\]*(?:(?:\\.|"")[^"\\]*)*" | `[^`\\]*(?:(?:\\.|``)[^`\\]*)*`
        | ‘[^’]*’ | “[^”]*” | (?<![\w$])\$(?P<tag>\w*)\$.*?\$(?P=tag)\$ )
    | (?P<comment> --[^\n]* | \#[ !][^\n]* | /\* )
    | (?P<percent> %% )
    | %(?: \((?P<key>[^)]*)\) )?s
    | \{\s*(?P<server>[A-Za-z_]\w*)\s*:
""", re.S | re.X)
_IN_QUOTES = re.compile(r"%%|%\(([^)]*)\)s", re.S)


def _comment_end(sql, at):
    """Where the `/*` comment ends whose text starts at `at`. Comments nest."""
    depth = 1
    for m in re.compile(r"/\*|\*/").finditer(sql, at):
        depth += 1 if m[0] == "/*" else -1
        if depth == 0:
            return m.end()
    return len(sql)


def _tokens(sql):
    """The matches of `_TOKEN` in `sql` that are not comments."""
    at = 0
    while m := _TOKEN.search(sql, at):
        at = _comment_end(sql, m.end()) if m[0] == "/*" else m.end()
        if not m["comment"]:
            yield m


def _bind(sql, parameters):
    """`sql` with a `{name:Type}` for each placeholder, and the values of the
    server parameters in it."""
    if parameters is None:
        return sql, None
    named = _is_named(parameters)
    values, names = {}, {}
    left = iter(() if named else parameters)
    explicit = {m["server"] for m in _tokens(sql) if m["server"]}

    def quoted(m):
        if m[1] is None:
            return "%"
        if named and m[1] in parameters:
            raise ProgrammingError(f"the placeholder {m[0]} is inside quotes, where no parameter goes: "
                                   f"take the quotes away, or write %{m[0]} for the text")
        return m[0]

    def replace(m):
        if m["quoted"]:
            if m[0][1:-1] == "%s":
                raise ProgrammingError("the placeholder %s is inside quotes, where no parameter goes: take "
                                       "the quotes away, or write %%s for the text")
            return _IN_QUOTES.sub(quoted, m[0])
        if m["percent"]:
            return "%"
        if m["server"]:
            if named and m["server"] in parameters:
                values[m["server"]] = parameters[m["server"]]
            return m[0]
        key = m["key"]
        if named != (key is not None):
            raise ProgrammingError("%(name)s takes a dict of parameters, and %s a sequence")
        if named:
            if key in names:
                return names[key]
            if key not in parameters:
                raise ProgrammingError(f"the parameters lack {key!r}")
            v = parameters[key]
        else:
            try:
                v = next(left)
            except StopIteration:
                raise ProgrammingError(
                    f"the statement has more placeholders than the {len(parameters)} parameters") from None
        v, t = _typed(v)
        name = f"p{len(values)}"
        while name in explicit or name in values:
            name = f"_{name}"
        values[name] = v
        text = f"{{{name}:{_name(t)}}}"
        if named:
            names[key] = text
        return text

    out, at = [], 0
    for m in _tokens(sql):
        out += sql[at:m.start()], replace(m)
        at = m.end()
    sql = "".join(out) + sql[at:]
    if (extra := sum(1 for _ in left)) > 0:
        raise ProgrammingError(f"{len(parameters)} parameters, but the statement has only "
                               f"{len(parameters) - extra} placeholders")
    return sql, values


def _is_named(parameters):
    if isinstance(parameters, Mapping):
        return True
    if isinstance(parameters, Sequence) and not isinstance(parameters, (str, bytes, bytearray)):
        return False
    raise ProgrammingError(f"parameters must be a sequence or a dict, not {type(parameters).__qualname__}")


_ID = r'(?:`[^`]+`|"[^"]+"|[A-Za-z_]\w*)'
_COLUMN = rf"{_ID}(?:\.{_ID})*"
_HOLDER = r"%(?:\([^)]*\))?s"
_INSERT = re.compile(
    rf"INSERT\s+INTO\s+(?:TABLE\s+)?(?:({_ID})\s*\.\s*)?({_ID})\s*"
    rf"(?:\(\s*({_COLUMN}(?:\s*,\s*{_COLUMN})*)\s*\)\s*|(?<!\w))"
    rf"VALUES\s*\(\s*({_HOLDER}(?:\s*,\s*{_HOLDER})*)\s*\)\s*;?\s*", re.I)


# Spaces and comments, up to a comment that may hold others.
_SPACE = re.compile(r"(?:\s|--[^\n]*|\#[ !][^\n]*)*(/\*)?")
_READS = re.compile(r"\(|(?:SELECT|WITH|FROM|VALUES|SHOW|DESC|DESCRIBE|EXPLAIN|EXISTS|CHECK|KILL)\b", re.I)


def _start(sql):
    """Where `sql` starts after spaces and comments."""
    at = 0
    while (m := _SPACE.match(sql, at))[1]:
        at = _comment_end(sql, m.end())
    return m.end()


def _reads(sql):
    """Whether `sql` is a statement with a result, by its first word."""
    return _READS.match(sql, _start(sql)) is not None


class _Insert:
    """An `INSERT INTO t (a, b) VALUES (%s, %s)`, also without the columns, for
    `Client.insert`."""

    def __init__(self, table, quoted, columns, keys):
        self.table = table
        self.quoted = quoted
        # None if the statement does not name them, until `ask`.
        self.columns = columns
        # The names of the placeholders; None for each %s.
        self.keys = keys

    @classmethod
    def of(cls, sql):
        """The insert `sql` is, or `None` when it is another statement."""
        m = _INSERT.fullmatch(sql, _start(sql))
        # The server reads the escapes in a quoted name.
        if m is None or "\\" in m[0]:
            return None
        db, table, columns, holders = m.groups()
        db, table = db and _plain(db), _plain(table)
        if columns is not None:
            columns = [".".join(map(_plain, re.findall(_ID, c))) for c in re.findall(_COLUMN, columns)]
        keys = [h[2:-2] if h != "%s" else None for h in re.findall(_HOLDER, holders)]
        # `Client.insert` splits the name at its first dot.
        if "." in (db or table) or columns is not None and len(columns) != len(keys):
            return None
        if None in keys and any(k is not None for k in keys):
            return None
        names = [db, table] if db else [table]
        return cls(".".join(names), ".".join("`" + n.replace("`", "\\`") + "`" for n in names), columns, keys)

    def ask(self, conn):
        """Gets the columns that an INSERT without them fills, if it is one."""
        if self.columns is not None:
            return
        # As text, `DESCRIBE` finds the table that the INSERT would: a temporary one first.
        r = conn.query(f"DESCRIBE TABLE {self.quoted}",
                       settings={"describe_compact_output": 0, "describe_include_subcolumns": 0})
        self.columns = [name for name, _, kind, *_ in r.result_rows if kind in ("", "DEFAULT")]
        if len(self.columns) != len(self.keys):
            raise ProgrammingError(f"{len(self.keys)} placeholders for the {len(self.columns)} columns of "
                                   f"{self.table} that an INSERT without a list of columns fills")

    def row(self, parameters):
        named = self.keys[0] is not None
        if _is_named(parameters) != named:
            raise ProgrammingError("%(name)s takes a dict of parameters, and %s a sequence")
        if not named:
            if len(parameters) != len(self.columns):
                raise ProgrammingError(f"{len(parameters)} parameters for {len(self.columns)} placeholders")
            return parameters
        try:
            return tuple([parameters[k] for k in self.keys])
        except KeyError as e:
            raise ProgrammingError(f"the parameters lack {e}") from None


def _plain(name):
    """The name `name` without its quotes."""
    if name[0] not in "`\"":
        return name
    return name[1:-1].replace("%%", "%")


# Connections and cursors


def connect(url=None, **options):
    """A `Connection`; the arguments are those of `chconn.Client`."""
    return Connection(url, **options)


class Connection:
    """One connection to the server, with its session: a `SET` and temporary
    tables last until it is closed."""

    Warning = Warning
    Error = Error
    InterfaceError = InterfaceError
    DatabaseError = DatabaseError
    DataError = DataError
    OperationalError = OperationalError
    IntegrityError = IntegrityError
    InternalError = InternalError
    ProgrammingError = ProgrammingError
    NotSupportedError = NotSupportedError

    def __init__(self, url=None, **options):
        self._conn = None
        # The cursor that executed last.
        self._last = None
        with _errors(), chconn.Client(url, **options) as client:
            self._conn = client.connection()

    def cursor(self):
        """A new `Cursor`."""
        self._open()
        return Cursor(self)

    def commit(self):
        """Does nothing: each insert is saved when it is done."""
        self._open()

    def rollback(self):
        """Raises `NotSupportedError`: there is nothing to undo inserts with."""
        self._open()
        raise NotSupportedError("ClickHouse cannot roll back: the inserts already made are saved")

    def close(self):
        """Closes the connection, cancelling a query whose rows are not all read."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, ty, value, tb):
        self.close()

    def _open(self):
        if self._conn is None:
            raise InterfaceError("the connection is closed")
        return self._conn

    def _lend(self, cursor):
        """The native connection, free for `cursor` to execute on."""
        conn = self._open()
        last = self._last and self._last()
        if last is not None and last is not cursor and last._unread():
            raise ProgrammingError(
                "another cursor of this connection has rows left to read, and a connection runs one query "
                "at a time: read them all, close that cursor, or use a second connection")
        self._last = weakref.ref(cursor)
        return conn


class Cursor:
    """Runs statements on its connection and reads their rows, a block at a time."""

    def __init__(self, connection):
        self.connection = connection
        self.arraysize = 1
        self._closed = False
        self._reset()

    def _reset(self):
        self.description = None
        self.rowcount = -1
        # The open stream; None after its last row.
        self._stream = None
        # A read of it was cut short, by Ctrl-C.
        self._interrupted = False
        # The rows of one block, and how many of them were given.
        self._rows, self._at = [], 0

    def execute(self, operation, parameters=None):
        """Runs `operation` with the values of its placeholders: a dict for
        `%(name)s`, a sequence for `%s`."""
        conn = self._start(operation)
        insert = parameters is not None and _Insert.of(operation)
        if insert:
            with _errors():
                insert.ask(conn)
            row = insert.row(parameters)
            with _errors(DataError):
                self.rowcount = conn.insert(insert.table, [row], column_names=insert.columns)
            return
        sql, values = _bind(operation, parameters)
        with _errors():
            try:
                if _is_insert(sql):
                    conn.command(sql, parameters=values)
                    return
                stream = conn.query_rows_stream(sql, parameters=values)
            except UnicodeEncodeError as e:
                raise DataError(str(e)) from e
            if stream.column_names:
                self._stream = stream
                self.description = _description(stream.column_names, stream.column_types)
                return
            with stream:
                for _ in stream:
                    pass
            if _reads(sql):  # over HTTP a result without rows has no columns
                self.description = []

    def executemany(self, operation, seq_of_parameters):
        """Runs `operation` for each item. An `INSERT INTO t (a, b) VALUES (%s, %s)`,
        with the columns or without, is one insert of all of them, read a block at a time; any other statement
        runs once for each, and its rows are not kept."""
        conn = self._start(operation)
        try:
            seq_of_parameters = iter(seq_of_parameters)
        except TypeError:
            raise ProgrammingError("the parameters of executemany must be an iterable, not "
                                   f"{type(seq_of_parameters).__qualname__}") from None
        insert = _Insert.of(operation)
        if insert:
            with _errors():
                insert.ask(conn)
            rows = (insert.row(p) for p in seq_of_parameters)
            with _errors(DataError):
                self.rowcount = conn.insert(insert.table, rows, column_names=insert.columns)
            return
        for p in seq_of_parameters:
            self.execute(operation, p)
            # To the end, not cancelled: the statement may do its work as it sends rows.
            while self._more():
                self._at = len(self._rows)
            self._reset()

    def fetchone(self):
        """The next row, or `None` after the last."""
        self._result()
        if not self._more():
            return None
        self._at += 1
        return self._rows[self._at - 1]

    def fetchmany(self, size=None):
        """The next `size` rows, or `arraysize`; fewer at the end."""
        self._result()
        size = self.arraysize if size is None else size
        out = []
        while len(out) < size and self._more():
            rows = self._rows[self._at:self._at + size - len(out)]
            self._at += len(rows)
            out += rows
        return out

    def fetchall(self):
        """All rows left."""
        self._result()
        out = []
        while self._more():
            out += self._rows[self._at:]
            self._at = len(self._rows)
        return out

    def __iter__(self):
        return self

    def __next__(self):
        row = self.fetchone()
        if row is None:
            raise StopIteration
        return row

    def close(self):
        """Cancels the query if rows are left; the cursor cannot be used again."""
        if not self._closed:
            self._closed = True
            self._cancel()

    def __enter__(self):
        return self

    def __exit__(self, ty, value, tb):
        self.close()

    def setinputsizes(self, sizes):
        """Does nothing, as PEP 249 allows."""

    def setoutputsize(self, size, column=None):
        """Does nothing, as PEP 249 allows."""

    def _open(self):
        if self._closed:
            raise InterfaceError("the cursor is closed")
        return self.connection._open()

    def _start(self, operation):
        """The native connection, once the rows of the last statement are gone."""
        self._open()
        if not isinstance(operation, str):
            raise ProgrammingError(f"the statement must be a str, not {type(operation).__qualname__}")
        conn = self.connection._lend(self)
        self._cancel()
        return conn

    def _cancel(self):
        stream = self._stream
        self._reset()
        if stream is not None:
            stream.close()

    def _result(self):
        self._open()
        if self.description is None:
            raise ProgrammingError("no statement with a result was executed")

    def _more(self):
        """Whether there is a next row; reads the next block when it is time."""
        if self._at == len(self._rows) and self._stream is not None:
            if self._interrupted:
                raise OperationalError("the last read of these rows was interrupted: execute again")
            try:
                self._rows, self._at = [], 0
                try:
                    with _errors():
                        rows = self._stream._next_block()
                except (ValueError, OverflowError) as e:
                    raise DataError(str(e)) from e    # a date, say, that Python cannot hold
                if rows is None:
                    self._stream = None
                else:
                    self._rows = rows
            except Error:
                raise    # and the stream raises it again
            except BaseException:
                # Its block may be lost: do not go on with the one after.
                self._rows, self._at = [], 0
                self._interrupted = True
                raise
        return self._at < len(self._rows)

    def _unread(self):
        """Whether rows are left, for another cursor that wants the connection."""
        if self._interrupted:
            # It still holds the connection.
            if self._stream is not None:
                self._stream.close()
            return False
        try:
            return self._more()
        except Error:
            # The stream has ended, and raises it again when it is read.
            return False
