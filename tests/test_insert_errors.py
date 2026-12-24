"""Errors from the values given: a Python error raised while a value is
converted is raised as it is, or as the cause of the UsageError."""

from datetime import datetime, tzinfo
from decimal import Decimal

import pytest

import chconn


class Raises:
    """A value whose `__index__`, `__float__` and `__iter__` raise `exc`."""

    def __init__(self, exc):
        self.exc = exc

    def __index__(self):
        raise self.exc

    def __float__(self):
        raise self.exc

    def __iter__(self):
        raise self.exc


class Mine(Exception):
    pass


TYPES = ["Int64", "Nullable(Int64)", "Array(Int64)", "Variant(Int64, String)", "Dynamic",
         "JSON", "Tuple(Int64, String)", "Map(String, Array(Int64))"]


def value(ty, x):
    """`x` where a value of `ty` goes."""
    return {"JSON": {"a": [x]}, "Tuple(Int64, String)": (x, "s"),
            "Map(String, Array(Int64))": {"k": x}}.get(ty, x)


@pytest.mark.parametrize("ty", TYPES)
@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit, MemoryError, Mine])
def test_other_errors_are_raised_as_they_are(tclient, table_name, ty, exc):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v {ty}) ENGINE = Memory")
    with pytest.raises(exc) as e:
        tclient.insert(table_name, [{"k": 0, "v": value(ty, Raises(exc("boom")))}])
    assert "column `v`, row 0" in "".join(getattr(e.value, "__notes__", []))
    assert tclient.command(f"SELECT count() FROM {table_name}") == 0


@pytest.mark.parametrize("ty", TYPES)
@pytest.mark.parametrize("exc", [TypeError, ValueError, OverflowError])
def test_value_errors_are_the_cause(tclient, table_name, ty, exc):
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v {ty}) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="column `v`, row 0") as e:
        tclient.insert(table_name, [{"k": 0, "v": value(ty, Raises(exc("boom")))}])
    cause = e.value.__cause__
    while not isinstance(cause, exc) and cause is not None:
        cause = cause.__cause__
    assert isinstance(cause, exc) and str(cause) == "boom"


def test_interrupt_stops_the_variant_members(tclient, table_name):
    """A member that raises an interrupt is not taken as one that refuses
    the value: the next member is not tried."""
    tclient.command(f"CREATE TABLE {table_name} (v Variant(Int64, Float64, String)) "
                    "ENGINE = Memory")
    with pytest.raises(KeyboardInterrupt):
        tclient.insert(table_name, [(Raises(KeyboardInterrupt()),)], column_names=["v"])


def test_a_dict_changed_while_read_keeps_what_it_held(tclient, table_name):
    """A dict that grows while its values are converted gives the items it
    held when it was first read."""
    tclient.command(f"CREATE TABLE {table_name} (m Map(String, UInt8), j JSON) ENGINE = Memory")

    class Grows:
        def __init__(self, d):
            self.d = d

        def __index__(self):
            self.d[f"x{len(self.d)}"] = 1
            return 1

    m = {"a": 0}
    m["a"] = Grows(m)
    j = {"a": 0}
    j["a"] = [Grows(j)]
    tclient.insert(table_name, [{"m": m, "j": j}])
    assert tclient.query(f"SELECT m, toJSONString(j) FROM {table_name}",
                         settings={"output_format_json_quote_64bit_integers": 0}).result_rows == \
        [({"a": 1}, '{"a":[1]}')]


def test_an_iterator_in_a_variant_is_read_once(tclient, table_name):
    """A member that fails part-way through an iterator must not leave the
    next member the rest of it."""
    tclient.command(f"CREATE TABLE {table_name} (k UInt8, v Variant(Array(UInt8), Array(UInt16))) "
                    "ENGINE = Memory")
    tclient.insert(table_name, [(0, iter([1, 300])), (1, (x for x in [2, 3]))],
                   column_names=["k", "v"])
    rows = tclient.query(f"SELECT toString(v), variantType(v) FROM {table_name} ORDER BY k")
    assert rows.result_rows == [("[1,300]", "Array(UInt16)"), ("[2,3]", "Array(UInt8)")]


@pytest.mark.parametrize("ty", ["DateTime", "DateTime64(3)", "Date", "Dynamic",
                                "Variant(DateTime, String)"])
@pytest.mark.parametrize("exc", [KeyboardInterrupt, Mine, ValueError, TypeError])
def test_an_error_of_a_tzinfo_is_not_swallowed(tclient, table_name, ty, exc):
    class Zone(tzinfo):
        def utcoffset(self, dt):
            raise exc("boom")

    tclient.command(f"CREATE TABLE {table_name} (v {ty}) ENGINE = Memory")
    given = exc if exc in (KeyboardInterrupt, Mine) else chconn.UsageError
    with pytest.raises(given) as e:
        tclient.insert(table_name, [{"v": datetime(2020, 1, 1, tzinfo=Zone())}])
    if given is chconn.UsageError and "Variant" not in ty:
        assert str(e.value.__cause__) == "boom"


@pytest.mark.parametrize("ty", ["DateTime64(9)", "DateTime64(3)", "Dynamic",
                                "Variant(DateTime64(9), String)"])
@pytest.mark.parametrize("exc", [KeyboardInterrupt, MemoryError, Mine, ValueError])
def test_an_error_of_nanosecond_is_not_swallowed(tclient, table_name, ty, exc):
    class Stamp(datetime):
        @property
        def nanosecond(self):
            raise exc("boom")

    tclient.command(f"CREATE TABLE {table_name} (v {ty}) ENGINE = Memory")
    with pytest.raises(chconn.UsageError if exc is ValueError else exc):
        tclient.insert(table_name, [{"v": Stamp(2020, 1, 1)}])
    assert tclient.command(f"SELECT count() FROM {table_name}") == 0


def test_a_nanosecond_that_is_no_int_is_refused(tclient, table_name):
    class Stamp(datetime):
        nanosecond = "5"

    class Plain(datetime):
        pass

    tclient.command(f"CREATE TABLE {table_name} (v DateTime64(9, 'UTC')) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match="column `v`, row 0"):
        tclient.insert(table_name, [{"v": Stamp(2020, 1, 1)}])
    tclient.insert(table_name, [{"v": Plain(2020, 1, 1)}])
    assert tclient.command(f"SELECT toString(v) FROM {table_name}") == \
        "2020-01-01 00:00:00.000000000"


@pytest.mark.parametrize("ty", ["Int256", "UInt256", "Decimal(76, 0)", "Variant(Int256, String)"])
def test_an_int_subclass_goes_as_its_number(tclient, table_name, ty):
    """Its own `to_bytes` is not asked, whatever it raises or gives."""
    class Fails(int):
        def to_bytes(self, *a, **kw):
            raise KeyboardInterrupt

    class Lies(int):
        def to_bytes(self, *a, **kw):
            return bytes(32)

    tclient.command(f"CREATE TABLE {table_name} (v {ty}) ENGINE = Memory")
    tclient.insert(table_name, [{"v": Fails(5)}, {"v": Lies(5)}])
    assert tclient.query(f"SELECT toString(v) FROM {table_name}").result_rows == [("5",), ("5",)]


def _wrong(self, *_):
    return 7


class MyInt(int):
    """A number whose operators all say 7."""

    __mul__ = __rmul__ = __rshift__ = __and__ = __abs__ = __neg__ = __add__ = __sub__ = _wrong
    __index__ = __int__ = __trunc__ = bit_length = __float__ = _wrong


class MyFloat(float):
    """The same of a float."""

    __mul__ = __rmul__ = __abs__ = __neg__ = __int__ = __trunc__ = __float__ = _wrong


class MyDecimal(Decimal):
    """The same of a Decimal."""

    __mul__ = __rmul__ = __abs__ = __neg__ = __int__ = __trunc__ = scaleb = _wrong
    __gt__ = __lt__ = __eq__ = lambda self, other: True
    __hash__ = Decimal.__hash__

    def __float__(self):
        return 7.0

    def as_tuple(self):
        return Decimal(7).as_tuple()


@pytest.mark.parametrize("ty, v", [
    *((t, MyInt(5)) for t in ["Int8", "UInt64", "Decimal(9, 2)", "Decimal(38, 2)", "Decimal(76, 2)", "Dynamic",
                              "Variant(Int128, String)", "Variant(Decimal(76, 2), String)", "Float64"]),
    *((t, MyInt(2**70)) for t in ["Int128", "UInt128", "Int256", "UInt256", "Decimal(38, 2)", "Decimal(76, 2)",
                                  "Variant(Int128, String)", "Variant(Decimal(76, 2), String)", "Float32",
                                  "Float64", "BFloat16"]),
    *((t, MyDecimal("5.25")) for t in ["Float32", "Float64", "BFloat16"]),
    *((t, MyFloat(5.25)) for t in ["Float32", "Float64", "BFloat16", "Dynamic", "Variant(Float64, String)"]),
    *((t, MyDecimal("5.25")) for t in ["Decimal(9, 2)", "Decimal(38, 2)", "Decimal(76, 2)", "Dynamic",
                                       "Variant(Decimal(38, 2), String)", "Variant(Decimal(76, 2), String)"]),
])
def test_the_operators_of_a_number_are_not_asked(tclient, table_name, ty, v):
    tclient.command(f"CREATE TABLE {table_name} (v {ty}) ENGINE = Memory")
    tclient.insert(table_name, [(v,)], column_names=["v"])
    want = Decimal(v)
    assert Decimal(tclient.command(f"SELECT v FROM {table_name}")) == want


@pytest.mark.parametrize("ty", ["Float64", "Float32", "Variant(Float64, String)", "JSON(a Float64)"])
def test_the_float_of_a_number_is_not_asked(tclient, table_name, ty):
    class Big(int):
        def __float__(self):
            raise KeyboardInterrupt

    v = {"a": Big(2**70)} if ty.startswith("JSON") else Big(2**70)
    tclient.command(f"CREATE TABLE {table_name} (v {ty}) ENGINE = Memory")
    tclient.insert(table_name, [(v,)], column_names=["v"])
    assert tclient.command(f"SELECT {'v.a' if ty.startswith('JSON') else 'v'} FROM {table_name}") == 2.0**70


def test_a_list_that_shrinks_while_read_is_refused(client, table_name):
    class Clears:
        def __index__(self):
            v.clear()
            return 7

    client.command(f"CREATE TABLE {table_name} (k UInt8, v Array(Int8)) ENGINE = Memory")
    v = [Clears(), 2, 3]
    with pytest.raises(chconn.UsageError, match="column `v`, row 0: the list changed"):
        client.insert(table_name, [{"k": 0, "v": v}])
    assert client.command(f"SELECT count() FROM {table_name}") == 0


class Key(str):
    """A `str` whose `__eq__`, `__repr__` or `__str__` raises `exc`."""

    exc: BaseException
    where: str

    def __new__(cls, s, where, exc):
        k = super().__new__(cls, s)
        k.where, k.exc = where, exc
        return k

    __hash__ = str.__hash__

    def __eq__(self, other):
        if self.where == "eq":
            raise self.exc
        return str.__eq__(self, other)

    def __repr__(self):
        if self.where == "repr":
            raise self.exc
        return "Key"

    def __str__(self):
        if self.where == "str":
            raise self.exc
        return "Key"


@pytest.mark.parametrize("exc", [KeyboardInterrupt, Mine])
def test_an_error_of_a_key_is_not_swallowed(tclient, table_name, exc):
    tclient.command(f"CREATE TABLE {table_name} (v Int64, t Tuple(a Int64), d Dynamic, "
                    "w Variant(Int64, Bool)) ENGINE = Memory")
    for where in ("eq", "str"):
        with pytest.raises(exc):
            tclient.insert(table_name, [{"v": 1}, {"v": 2, Key("z", where, exc()): 1}])
    k = Key("z", "repr", exc())
    for col, x in [("t", {"a": 1, k: 2}), ("d", [k, None]), ("d", [k, 1]), ("d", [k, {}]), ("w", k)]:
        with pytest.raises(exc):
            tclient.insert(table_name, [{col: x}])
    assert tclient.command(f"SELECT count() FROM {table_name}") == 0


def test_a_value_without_a_text_is_still_refused(client, table_name):
    client.command(f"CREATE TABLE {table_name} (t Tuple(a Int64)) ENGINE = Memory")
    with pytest.raises(chconn.UsageError, match=r"has no element \?"):
        client.insert(table_name, [{"t": {"a": 1, Key("z", "repr", ValueError()): 2}}])
