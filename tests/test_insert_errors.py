"""Errors from the values given: a Python error raised while a value is
converted is raised as it is, or as the cause of the UsageError."""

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
    assert tclient.query(f"SELECT m, toJSONString(j) FROM {table_name}").result_rows == \
        [({"a": 1}, '{"a":[1]}')]

