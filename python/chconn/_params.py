"""Query parameter values as the ClickHouse text the server binds."""

from datetime import date, datetime, timezone
from ipaddress import IPv4Address, IPv6Address
from uuid import UUID

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ESCAPES = str.maketrans({"\\": "\\\\", "\t": "\\t", "\n": "\\n", "\r": "\\r", "\0": "\\0",
                          "\b": "\\b", "\f": "\\f"})


def format_param(v) -> str:
    """`v` as ClickHouse text: strings and bytes escaped (the server
    unescapes them), `None` as NULL, bools as true/false, dates and naive
    datetimes in ISO form with a space separator, aware datetimes as epoch
    seconds, lists as `[a, b]` and tuples as `(a, b)` with their strings
    quoted, anything else through `str`."""
    if v is None:
        return "\\N"
    if isinstance(v, str):
        return v.translate(_ESCAPES)
    if isinstance(v, (bytes, bytearray)):
        return _bytes(v)
    return _text(v)


def _text(v) -> str:
    """A value other than a string, bytes or `None`, as text."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, datetime):
        if v.utcoffset() is None:
            return v.isoformat(sep=" ")
        d = v - _EPOCH
        # A pandas Timestamp has nanoseconds too.
        ns = ((d.days * 86400 + d.seconds) * 1_000_000 + d.microseconds) * 1000 + getattr(v, "nanosecond", 0)
        s, frac = divmod(abs(ns), 1_000_000_000)
        sign = "-" if ns < 0 else ""
        return f"{sign}{s}.{f'{frac:09d}'[:6 if frac % 1000 == 0 else 9]}" if frac else f"{sign}{s}"
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, list):
        return "[" + ", ".join(_element(x) for x in v) + "]"
    if isinstance(v, tuple):
        return "(" + ", ".join(_element(x) for x in v) + ")"
    return str(v)


def _bytes(b) -> str:
    """`b` byte for byte: printable ASCII as is, other bytes as `\\xHH`."""
    return "".join("\\\\" if x == 0x5C else chr(x) if 0x20 <= x < 0x7F else f"\\x{x:02x}" for x in b)


def _element(v) -> str:
    """An element of a list or tuple: strings, bytes, dates, UUIDs and
    IP addresses quoted, `None` as NULL."""
    if v is None:
        return "NULL"
    if isinstance(v, (bytes, bytearray)):
        return "'" + _bytes(v).replace("'", "\\'") + "'"
    if isinstance(v, (str, date, UUID, IPv4Address, IPv6Address)):
        text = v if isinstance(v, str) else _text(v)
        text = text.replace("\\", "\\\\").replace("'", "\\'")
        return f"'{text}'"
    return _text(v)
