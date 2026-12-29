import builtins
import sys
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from types import TracebackType
from typing import Any, Literal, Never, NoReturn, Self, final


# pyarrow, pandas, polars and numpy are optional, so their objects are typed `Any`.

_Strings = Literal["utf8", "view", "binary"]
_LowCardinality = Literal["dictionary", "values"]
_Params = Mapping[str, Any]
if sys.version_info >= (3, 12):
    from collections.abc import Buffer as _Buffer
else:
    _Buffer = bytes | bytearray | memoryview
_Settings = Mapping[str, Any]

class Error(Exception):
    """Base class of every chconn error."""

class ServerError(Error):
    code: int
    name: str
    message: str
    stack_trace: str
    def __init__(self, code: int, name: str, message: str, stack_trace: str = "") -> None: ...

class NetworkError(Error): ...
class TimeoutError(Error, builtins.TimeoutError): ...
class SchemaError(Error): ...
class UsageError(Error): ...
class UnsupportedError(Error): ...
class LimitError(Error): ...
class InsertOutcomeUnknown(Error): ...

@final
class Progress:
    @property
    def rows(self) -> int: ...
    @property
    def bytes(self) -> int: ...
    @property
    def total_rows(self) -> int: ...
    @property
    def written_rows(self) -> int: ...
    @property
    def written_bytes(self) -> int: ...
    @property
    def elapsed_ns(self) -> int: ...

_OnProgress = Callable[[Progress], object]

class NativeData:
    def __init__(self, data: _Buffer, *, timezone: str = "UTC") -> None: ...
    def rows(self) -> QueryResult: ...
    def arrow(
        self, *, strings: _Strings = "utf8", low_cardinality: _LowCardinality = "dictionary"
    ) -> Any: ...
    def df(
        self, *, strings: _Strings = "utf8", low_cardinality: _LowCardinality = "dictionary"
    ) -> Any: ...
    def polars(
        self, *, strings: _Strings = "view", low_cardinality: _LowCardinality = "dictionary"
    ) -> Any: ...
    def np(self) -> dict[str, Any]: ...

class QueryResult:
    column_names: tuple[str, ...]
    column_types: tuple[str, ...]
    result_rows: list[tuple[Any, ...]]
    query_id: str
    def __init__(
        self,
        column_names: tuple[str, ...],
        column_types: tuple[str, ...],
        result_rows: list[tuple[Any, ...]],
        query_id: str,
    ) -> None: ...
    @property
    def row_count(self) -> int: ...
    @property
    def first_row(self) -> tuple[Any, ...] | None: ...
    def named_results(self) -> Iterator[dict[str, Any]]: ...

@final
class RowStream:
    @property
    def column_names(self) -> tuple[str, ...]: ...
    @property
    def column_types(self) -> tuple[str, ...]: ...
    @property
    def query_id(self) -> str: ...
    def blocks(self) -> Iterator[list[tuple[Any, ...]]]: ...
    def __iter__(self) -> Iterator[tuple[Any, ...]]: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        ty: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
        /,
    ) -> None: ...

@final
class ArrowStream:
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...
    @property
    def schema(self) -> Any: ...
    def __iter__(self) -> Iterator[Any]: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        ty: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
        /,
    ) -> None: ...

class Client:
    def __new__(
        cls,
        url: str | None = None,
        *,
        host: str = "localhost",
        port: int | None = None,
        username: str = "default",
        password: str = "",
        database: str = "default",
        secure: bool | None = None,
        http: bool | None = None,
        http_path: str = "",
        ca_cert: str | None = None,
        server_name: str | None = None,
        compression: Literal["none", "lz4", "zstd"] | None = None,
        pool_size: int = 10,
        settings: _Settings | None = None,
        connect_timeout: float = 10,
        query_timeout: float | None = None,
    ) -> Self: ...
    @property
    def server_timezone(self) -> str: ...
    def ping(self) -> None: ...
    def command(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
    ) -> Any: ...
    def query(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
    ) -> QueryResult: ...
    def query_rows_stream(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
    ) -> RowStream: ...
    def query_arrow_stream(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
        strings: _Strings = "utf8",
        low_cardinality: _LowCardinality = "dictionary",
    ) -> ArrowStream: ...
    def query_arrow(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
        strings: _Strings = "utf8",
        low_cardinality: _LowCardinality = "dictionary",
    ) -> Any: ...
    def query_df(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
        strings: _Strings = "utf8",
        low_cardinality: _LowCardinality = "dictionary",
    ) -> Any: ...
    def query_polars(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
        strings: _Strings = "view",
        low_cardinality: _LowCardinality = "dictionary",
    ) -> Any: ...
    def query_np(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
    ) -> dict[str, Any]: ...
    def insert(
        self,
        table: str,
        data: dict[str, Iterable[Any]] | Iterable[dict[str, Any]] | Iterable[Sequence[Any]],
        *,
        column_names: Sequence[str] | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
    ) -> int: ...
    def insert_arrow(
        self,
        table: str,
        data: Any,
        *,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
    ) -> int: ...
    def insert_df(
        self,
        table: str,
        df: Any,
        *,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
    ) -> int: ...
    def connection(self) -> Connection: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        ty: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
        /,
    ) -> None: ...

@final
class Connection(Client):
    def __new__(cls, _: Never, /) -> NoReturn: ...

class AsyncRowStream:
    def __init__(self, stream: RowStream, /) -> None: ...
    @property
    def column_names(self) -> tuple[str, ...]: ...
    @property
    def column_types(self) -> tuple[str, ...]: ...
    @property
    def query_id(self) -> str: ...
    def blocks(self) -> AsyncIterator[list[tuple[Any, ...]]]: ...
    def __aiter__(self) -> AsyncIterator[tuple[Any, ...]]: ...
    async def close(self) -> None: ...

class AsyncArrowStream:
    def __init__(self, stream: ArrowStream, /) -> None: ...
    @property
    def schema(self) -> Any: ...
    def __aiter__(self) -> AsyncIterator[Any]: ...
    async def close(self) -> None: ...

class AsyncClient:
    def __init__(
        self,
        url: str | None = None,
        *,
        host: str = "localhost",
        port: int | None = None,
        username: str = "default",
        password: str = "",
        database: str = "default",
        secure: bool | None = None,
        http: bool | None = None,
        http_path: str = "",
        ca_cert: str | None = None,
        server_name: str | None = None,
        compression: Literal["none", "lz4", "zstd"] | None = None,
        pool_size: int = 10,
        settings: _Settings | None = None,
        connect_timeout: float = 10,
        query_timeout: float | None = None,
    ) -> None: ...
    async def server_timezone(self) -> str: ...
    async def ping(self) -> None: ...
    async def command(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
    ) -> Any: ...
    async def query(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
    ) -> QueryResult: ...
    def query_rows_stream(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
    ) -> AbstractAsyncContextManager[AsyncRowStream]: ...
    def query_arrow_stream(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
        strings: _Strings = "utf8",
        low_cardinality: _LowCardinality = "dictionary",
    ) -> AbstractAsyncContextManager[AsyncArrowStream]: ...
    async def query_arrow(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
        strings: _Strings = "utf8",
        low_cardinality: _LowCardinality = "dictionary",
    ) -> Any: ...
    async def query_df(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
        strings: _Strings = "utf8",
        low_cardinality: _LowCardinality = "dictionary",
    ) -> Any: ...
    async def query_polars(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
        strings: _Strings = "view",
        low_cardinality: _LowCardinality = "dictionary",
    ) -> Any: ...
    async def query_np(
        self,
        sql: str,
        *,
        parameters: _Params | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
        on_progress: _OnProgress | None = None,
    ) -> dict[str, Any]: ...
    async def insert(
        self,
        table: str,
        data: dict[str, Iterable[Any]] | Iterable[dict[str, Any]] | Iterable[Sequence[Any]],
        *,
        column_names: Sequence[str] | None = None,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
    ) -> int: ...
    async def insert_arrow(
        self,
        table: str,
        data: Any,
        *,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
    ) -> int: ...
    async def insert_df(
        self,
        table: str,
        df: Any,
        *,
        settings: _Settings | None = None,
        timeout: float | None = None,
        query_id: str | None = None,
    ) -> int: ...
    def connection(self) -> AbstractAsyncContextManager[AsyncConnection]: ...
    async def close(self) -> None: ...
    async def __aenter__(self) -> Self: ...
    async def __aexit__(
        self,
        ty: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...

class AsyncConnection(AsyncClient):
    def __init__(self, connection: Connection, /) -> None: ...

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
