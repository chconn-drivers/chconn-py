import datetime as dt
import enum
from decimal import Decimal
from ipaddress import ip_address
from uuid import UUID

import pytest

import chconn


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


UTC = dt.timezone.utc
EPOCH = dt.datetime(1970, 1, 1, tzinfo=UTC)
SECOND = dt.timedelta(seconds=1)
# Whole seconds since 1970 of each number of digits, some of which read as a year or a date.
WHOLE = [0, 5, 99, 999, 1000, 1970, 2020, 9999, 10000, 123456, 20200101, 99999999, 999999999, 1577934245, 2**32 - 1]


def in_every_place(client, ty, v, value, want):
    """`value` of the parameter `v`, given alone, as Nullable, in a list and in a tuple."""
    for t, x, item in [(ty, v, "{x}"), (f"Nullable({ty})", v, "assumeNotNull({x})"), (f"Array({ty})", [v], "{x}[1]"),
                       (f"Tuple({ty}, UInt8)", (v, 1), "tupleElement({x}, 1)")]:
        sql = "SELECT " + value.format(item.replace("{x}", f"{{x:{t}}}"))
        assert client.command(sql, parameters={"x": x}) == want, (t, v)


@pytest.mark.parametrize("zone", ["", "'UTC'", "'Asia/Tokyo'"])
def test_an_aware_datetime_near_1970_or_far_from_it(client, zone):
    for s in WHOLE:
        in_every_place(client, f"DateTime({zone})" if zone else "DateTime", EPOCH + s * SECOND, "toUnixTimestamp({})", s)
    for p in 0, 3, 6:
        ty = f"DateTime64({p}{zone and ', ' + zone})"
        for s in [*WHOLE, 2**32, 16725225600, 253402300799 - 86400, -1, -5, -999, -2020, -10000, -20200101, -62135596800]:
            in_every_place(client, ty, EPOCH + s * SECOND, f"toInt64(toDecimal64({{}}, {p}))", s)
    for s in [*WHOLE, 2**32, 16725225600, -2, -2020, -20200101, -11676096000]:
        v = EPOCH + (s + 0.5) * SECOND
        in_every_place(client, f"DateTime64(6{zone and ', ' + zone})", v, "toUnixTimestamp64Micro({})", s * 10**6 + 500000)


@pytest.mark.parametrize("us", [1, 500000, 999999])
def test_the_second_before_1970_is_refused(client, us):
    """The server reads "-0.5" as 0.5."""
    v = EPOCH - us * SECOND / 10**6
    for ty, x in ("DateTime64(6)", v), ("Array(DateTime64(6))", [v]), ("Tuple(DateTime64(6))", (v,)):
        with pytest.raises(chconn.UsageError, match="in the last second before 1970"):
            client.command(f"SELECT {{x:{ty}}}", parameters={"x": x})
    assert client.command("SELECT toUnixTimestamp64Micro({x:DateTime64(6, 'UTC')})",
                          parameters={"x": v.replace(tzinfo=None)}) == -us


@pytest.mark.parametrize("v", [dt.datetime(1950, 1, 1), dt.datetime(2150, 1, 1), dt.datetime(2106, 2, 8)])
def test_a_datetime_out_of_the_range_of_datetime_is_refused(client, v):
    """The server would store another time."""
    for x in v, v.replace(tzinfo=UTC):
        for ty, y in ("DateTime('UTC')", x), ("Array(DateTime('UTC'))", [x]):
            with pytest.raises(chconn.ServerError):
                client.command(f"SELECT {{x:{ty}}}", parameters={"x": y})
        assert client.command("SELECT {x:DateTime64(3, 'UTC')}", parameters={"x": x}) == v.replace(tzinfo=UTC)


@pytest.mark.parametrize("year", [1, 1899, 2300, 9999])
def test_a_naive_datetime_of_a_far_year_is_refused(client, year):
    """Servers before 26.8 read its text as 1900 or 2299."""
    with pytest.raises(chconn.UsageError, match="has no time zone, and is not between 1900 and 2299"):
        client.command("SELECT {x:DateTime64(3)}", parameters={"x": dt.datetime(year, 1, 1)})


@pytest.mark.parametrize("s", ["b", "it's", "a\"b'", "a\\b\n", "a\xa0b", "\x80", "a\u2028b", "a\u200db", "\U000e0001", "é"])
def test_a_dict_param_is_a_map(client, s):
    for ty, v in [("Map(String, String)", {s: s, "k": ""}), ("Map(String, Nullable(String))", {s: None}),
                  ("Map(String, Array(String))", {"k": [s]}), ("Array(Map(String, String))", [{"k": s}]),
                  ("Map(String, Map(String, String))", {"k": {s: s}}), ("Tuple(Map(String, String), UInt8)", ({s: s}, 1))]:
        assert client.command(f"SELECT {{x:{ty}}} AS x", parameters={"x": v}) == v


def test_the_values_of_a_dict_param(client):
    at = dt.datetime(2020, 1, 2, tzinfo=UTC)
    for ty, v in [("Map(UInt8, Decimal(5, 1))", {1: Decimal("1.5")}), ("Map(Date, Bool)", {dt.date(2020, 1, 2): True}),
                  ("Map(UUID, IPv4)", {UUID(int=5): ip_address("1.2.3.4")}), ("Map(String, DateTime('UTC'))", {"a": at}), ("Map(String, UInt8)", {})]:
        assert client.command(f"SELECT {{x:{ty}}} AS x", parameters={"x": v}) == v


def test_a_time_param_in_a_list(tclient, need):
    need(25, 6, "Time")
    t = dt.timedelta(hours=1, minutes=2, seconds=3)
    for x in t, dt.time(1, 2, 3):
        assert tclient.command("SELECT {x:Array(Time)}", parameters={"x": [x]}) == [t]
        assert tclient.command("SELECT {x:Map(String, Time)}", parameters={"x": {"a": x}}) == {"a": t}
    for far in dt.timedelta(days=1, hours=1), -t:
        with pytest.raises(chconn.ServerError):
            tclient.command("SELECT {x:Array(Time)}", parameters={"x": [far]})
