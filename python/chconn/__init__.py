"""A ClickHouse client over the native protocol or HTTP."""

import atexit
import builtins
import os


class Error(Exception):
    """Base class of every chconn error."""


class ServerError(Error):
    """The server returned an exception."""

    def __init__(self, code: int, name: str, message: str, stack_trace: str = "") -> None:
        super().__init__(code, name, message, stack_trace)
        self.code = code
        self.name = name
        self.message = message
        self.stack_trace = stack_trace

    def __str__(self) -> str:
        return f"code {self.code}: {self.name}: {self.message}"


class NetworkError(Error):
    """The connection failed: I/O, a broken connection, or a protocol error."""


class TimeoutError(Error, builtins.TimeoutError):  # noqa: A001
    """A connect, pool acquire or query timeout elapsed."""


class SchemaError(Error):
    """Columns that do not match."""


class UsageError(Error):
    """A call that does not fit the arguments, the statement, or a closed client."""


class UnsupportedError(Error):
    """A ClickHouse type or mode this version cannot handle."""


class LimitError(Error):
    """A size or nesting depth beyond what is accepted."""


class InsertOutcomeUnknown(Error):
    """An insert's end was sent but its reply was not read; the rows may or may not be written."""


from ._native import (  # noqa: E402
    ArrowStream,
    Client,
    Connection,
    NativeData,
    Progress,
    RowStream,
    _after_fork_in_child,
    _at_exit,
)
from ._async import AsyncArrowStream, AsyncClient, AsyncConnection, AsyncRowStream  # noqa: E402
from ._result import QueryResult  # noqa: E402

atexit.register(_at_exit)
if hasattr(os, "register_at_fork"):  # not on Windows
    os.register_at_fork(after_in_child=_after_fork_in_child)
    os.register_at_fork(after_in_child=_async._wakers.clear)

__all__ = [
    "ArrowStream",
    "AsyncArrowStream",
    "AsyncClient",
    "AsyncConnection",
    "AsyncRowStream",
    "Client",
    "Connection",
    "Error",
    "InsertOutcomeUnknown",
    "LimitError",
    "NativeData",
    "NetworkError",
    "Progress",
    "QueryResult",
    "RowStream",
    "SchemaError",
    "ServerError",
    "TimeoutError",
    "UnsupportedError",
    "UsageError",
]
