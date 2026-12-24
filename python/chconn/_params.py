"""Query parameter values as the ClickHouse text the server binds."""

import sys
from collections.abc import Mapping
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from ipaddress import IPv4Address, IPv6Address
from uuid import UUID

import chconn

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# The days of a DateTime, but for its last, which is not whole.
_FIRST, _END = date(1970, 1, 1), date(2106, 2, 7)
_ESCAPES = str.maketrans({"\\": "\\\\", "\t": "\\t", "\n": "\\n", "\r": "\\r", "\0": "\\0",
                          "\b": "\\b", "\f": "\\f"})
_NUMBERS = ((int, int.__repr__), (float, float.__repr__), (Decimal, Decimal.__str__))


def format_param(v) -> str:
    """`v` as ClickHouse text: strings and bytes escaped (the server
    unescapes them), `None` and a masked item of a NumPy array as NULL, bools
    as true/false, dates and naive datetimes in ISO form with a space
    separator, aware datetimes as epoch seconds (see `_datetime`), lists as `[a, b]`, tuples
    as `(a, b)` and dicts as `{k: v}` with their strings quoted, anything else through `str`. A
    subclass of a string or number goes as the value it holds, whatever its
    own `__str__` gives."""
    if v is None or _masked(v):
        return "\\N"
    if isinstance(v, str):
        return str.__str__(v).translate(_ESCAPES)
    if isinstance(v, (bytes, bytearray)):
        return _bytes(v)
    return _text(v)


def _masked(v) -> bool:
    """Whether `v` is `numpy.ma.masked`, or a masked array of no dimensions."""
    ma = sys.modules.get("numpy.ma")    # not loaded, nothing is masked
    cls = getattr(ma, "MaskedArray", None)
    return cls is not None and isinstance(v, cls) and v.ndim == 0 and bool(v.mask)


def _text(v) -> str:
    """A value other than a string, bytes or `None`, as text."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, datetime):
        return _datetime(v)
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, list):
        return "[" + ", ".join(_element(x) for x in v) + "]"
    if isinstance(v, tuple):
        return "(" + ", ".join(_element(x) for x in v) + ")"
    if isinstance(v, Mapping):
        return "{" + ", ".join(f"{_element(k)}: {_element(x)}" for k, x in v.items()) + "}"
    for cls, text in _NUMBERS:
        if isinstance(v, cls):
            return text(v)
    return str(v)


def _ns(v) -> int:
    """The nanoseconds since 1970 of an aware datetime."""
    d = v - _EPOCH
    # A pandas Timestamp has nanoseconds too.
    return ((d.days * 86400 + d.seconds) * 1_000_000 + d.microseconds) * 1000 + getattr(v, "nanosecond", 0)


def _datetime(v) -> str:
    """A datetime as text that every `DateTime` and `DateTime64` reads as `v`,
    or refuses. With a fraction, be it zero, a `DateTime` refuses it: one out
    of its range would be read as another time."""
    if v.utcoffset() is None:
        # Servers before 26.8 read the text of another year as 1900 or 2299.
        if not 1900 <= v.year <= 2299:
            raise chconn.UsageError(f"{v} has no time zone, and is not between 1900 and 2299: some servers "
                                    "read its text as another time; give it a tzinfo")
        text = v.isoformat(sep=" ")
        if not _FIRST <= v.date() < _END and "." not in text:
            text += ".000000"
        return text
    ns = _ns(v)
    if -1_000_000_000 < ns < 0:
        raise chconn.UsageError(f"{v} is in the last second before 1970, which the server reads as after it; "
                                "for a type with a time zone, pass the time in that zone without a tzinfo")
    s, frac = divmod(abs(ns), 1_000_000_000)
    # 10 digits: fewer may be read as a year, and more, without a fraction, as
    # the ticks of a DateTime64.
    text = f"{'-' if ns < 0 else ''}{s:010d}"
    if frac or ns < 0 or s >= 1 << 32:
        text += f".{f'{frac:09d}'[:6 if frac % 1000 == 0 else 9]}"
    return text


def _bytes(b) -> str:
    """`b` byte for byte: printable ASCII as is, other bytes as `\\xHH`."""
    b = b"".join((b,))    # the bytes held, whatever a subclass gives as its items
    return "".join("\\\\" if x == 0x5C else chr(x) if 0x20 <= x < 0x7F else f"\\x{x:02x}" for x in b)


def _element(v) -> str:
    """An element of a list, tuple or dict: strings, bytes, dates, times,
    UUIDs and IP addresses quoted, `None` as NULL."""
    if v is None or _masked(v):
        return "NULL"
    if isinstance(v, (bytes, bytearray)):
        return "'" + _bytes(v).replace("'", "\\'") + "'"
    if isinstance(v, (str, date, time, timedelta, UUID, IPv4Address, IPv6Address)):
        text = str.__str__(v) if isinstance(v, str) else _text(v)
        text = text.replace("\\", "\\\\").replace("'", "\\'")
        return f"'{text}'"
    return _text(v)
