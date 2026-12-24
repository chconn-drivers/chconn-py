import datetime as dt
import enum
from decimal import Decimal

import pytest


@pytest.mark.parametrize("s", ["C:\\temp\\new", "a\\nb", "a\tb", "a\nb", "a\\", "\\N", "a\rb\0c\bd\fe",
                               "it's", ""])
def test_string_param_round_trips(client, s):
    assert client.command("SELECT {x:String}", parameters={"x": s}) == s


def test_none_param_is_null(client):
    assert client.command("SELECT {x:Nullable(String)}", parameters={"x": None}) is None
    assert client.command("SELECT {x:Nullable(Int32)}", parameters={"x": None}) is None
    assert client.command("SELECT {x:Array(Nullable(Int32))}", parameters={"x": [1, None]}) == [1, None]


def test_masked_param_is_null(client):
    np = pytest.importorskip("numpy")
    a = np.ma.MaskedArray([1, 2], mask=[False, True])
    for m in np.ma.masked, a[1], np.ma.array(7, mask=True):
        assert client.command("SELECT {x:Nullable(String)}", parameters={"x": m}) is None
        assert client.command("SELECT {x:Array(Nullable(Int32))}", parameters={"x": [1, m]}) == [1, None]
        assert client.command("SELECT {x:Tuple(Int8, Nullable(Int32))}", parameters={"x": (1, m)}) == (1, None)
    assert client.command("SELECT {x:Nullable(Int32)}", parameters={"x": np.ma.array(7, mask=False)}) == 7


def test_bytes_param_is_exact(client):
    b = b"a\\b\xff\x00\t'z"
    assert client.command("SELECT hex({x:String}) AS h", parameters={"x": b}) == b.hex().upper()
    assert client.command("SELECT hex(arrayJoin({x:Array(String)})) AS h",
                          parameters={"x": [b]}) == b.hex().upper()


def test_aware_datetime_param_is_its_instant(client):
    at = dt.datetime(2026, 1, 1, 12, tzinfo=dt.timezone(dt.timedelta(hours=3)))
    utc = dt.datetime(2026, 1, 1, 9, tzinfo=dt.timezone.utc)
    assert client.command("SELECT {x:DateTime('UTC')}", parameters={"x": at}) == utc
    assert client.command("SELECT {x:DateTime('Asia/Tokyo')} = toDateTime('2026-01-01 09:00:00', 'UTC')",
                          parameters={"x": at}) == 1
    us = at.replace(microsecond=5)
    assert client.command("SELECT {x:DateTime64(6, 'UTC')}", parameters={"x": us}) == utc.replace(microsecond=5)
    before = dt.datetime(1969, 12, 31, 23, 59, 58, 500000, tzinfo=dt.timezone.utc)
    assert client.command("SELECT {x:DateTime64(6, 'UTC')}", parameters={"x": before}) == before
    assert client.command("SELECT {x:Array(DateTime('UTC'))}", parameters={"x": [at]}) == [utc]


def lies(cls):
    """A subclass of `cls` whose text and items are not its value's."""
    def text(self, *_):
        return "7"
    names = ["__str__", "__repr__", "__format__", "__iter__", "__bytes__", "translate", "replace", "hex"]
    return type(f"My{cls.__name__}", (cls,), dict.fromkeys(names, text))


@pytest.mark.parametrize("v, ty", [(5, "Int64"), (2**200, "UInt256"), (Decimal("5.25"), "Decimal(9, 2)"), (5.25, "Float64"),
                                   ("a\\'b\n", "String"), (b"ab\\'\n", "String"), (bytearray(b"ab"), "String")])
def test_a_subclass_goes_as_its_value(client, v, ty):
    want = v if isinstance(v, (str, int, float, Decimal)) else v.decode()
    mine = lies(type(v))(v)
    assert client.command(f"SELECT {{x:{ty}}} AS x", parameters={"x": mine}) == want
    assert client.command(f"SELECT {{x:Array({ty})}} AS x", parameters={"x": [mine]}) == [want]


def test_an_enum_of_numbers_goes_as_its_value(client):
    class Color(int, enum.Enum):
        RED = 5

    class Name(str, enum.Enum):
        RED = "red"

    assert client.command("SELECT {x:Int64}", parameters={"x": Color.RED}) == 5
    assert client.command("SELECT {x:String}", parameters={"x": Name.RED}) == "red"
    assert client.command("SELECT {x:Array(String)}", parameters={"x": [Name.RED]}) == ["red"]


def test_tuple_param_is_a_tuple(client):
    assert client.command("SELECT {x:Tuple(Int32, String)}", parameters={"x": (1, "a'b")}) == (1, "a'b")
    assert client.command("SELECT {x:Tuple(Int32, Array(Nullable(String)))}",
                          parameters={"x": (1, ["a", None])}) == (1, ["a", None])
    assert client.command("SELECT {x:Array(Tuple(UInt8, String))}",
                          parameters={"x": [(1, "a")]}) == [(1, "a")]
