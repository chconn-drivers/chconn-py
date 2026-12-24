"""Deeply nested values: refused on insert past a depth limit, read without
nesting past it; never a crash. Each case runs in a subprocess, in a thread
with a small stack."""

import os
import subprocess
import sys
import textwrap

import pytest

RUN = """
import os, sys, threading
import pyarrow as pa
import chconn
url = os.environ["URL"]
c = chconn.Client(url + ("&" if "?" in url else "?") + "allow_experimental_json_type=1"
                  "&allow_experimental_dynamic_type=1&allow_experimental_variant_type=1")
def deep_dict(n):
    d = {"x": 1}
    for _ in range(n):
        d = {"a": d}
    return d
def deep_list(n):
    d = [1]
    for _ in range(n):
        d = [d]
    return d
def deep_arrow(n, struct=True):
    a = pa.array([1])
    for _ in range(n):
        a = (pa.StructArray.from_arrays([a], ["a"]) if struct
             else pa.LargeListArray.from_arrays([0, 1], a))
    return a
def walk(d):
    n = 0
    while isinstance(d, dict):
        n, [(key, d)] = n + 1, d.items()
    return n, key, d
def insert(ty, v, arrow=False):
    t = "chpy_depth_" + str(os.getpid())
    c.command(f"DROP TABLE IF EXISTS {t}")
    c.command(f"CREATE TABLE {t} (v {ty}) ENGINE = Memory")
    try:
        if arrow:
            v = v if isinstance(v, pa.Array) else pa.array([v])
            c.insert_arrow(t, pa.table({"v": v}))
        else:
            c.insert(t, [(v,)], column_names=["v"])
        return "stored " + str(c.command(f"SELECT length(toJSONString(v)) FROM {t}"))
    except chconn.UsageError as e:
        return "refused " + str(e)
    finally:
        c.command(f"DROP TABLE {t}")
class OnlyArray:
    def __init__(self, a):
        self.a = a
    def __arrow_c_array__(self, requested_schema=None):
        return self.a.__arrow_c_array__(requested_schema)
def insert_whole(a):
    try:
        return "stored " + str(c.insert_arrow("chpy_depth_none", a))
    except chconn.UsageError as e:
        return "refused " + str(e)
def deep_dictionary(n):
    return pa.DictionaryArray.from_arrays(pa.array([0]), deep_arrow(n))
def path(n):
    return "concat('{\\"', arrayStringConcat(arrayMap(x -> 'a', range(%d)), '.'), '\\":1}')" % n
out = []
def main():
    try:
        out.append(CASE)
    except BaseException as e:
        out.append(f"raised {type(e).__name__}: {e}")
threading.stack_size(512 * 1024)
t = threading.Thread(target=main)
t.start()
t.join()
print(out[0])
"""


def run(url, case):
    code = textwrap.dedent(RUN).replace("CASE", case)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "URL": url}, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout.strip()


SELF_DICT = "(lambda d: (d.__setitem__('a', d), d)[1])({})"
SELF_LIST = "(lambda l: (l.append(l), l)[1])([])"


@pytest.mark.parametrize("case", [
    "insert('JSON', deep_dict(15000))",
    "insert('JSON', " + SELF_DICT + ")",
    "insert('JSON', {'a': " + SELF_LIST + "})",
    "insert('Dynamic', " + SELF_LIST + ")",
    "insert('Dynamic', deep_list(15000))",
    "insert('Dynamic', deep_list(998))",
    "insert('JSON', {'a': deep_list(998)})",
    "insert('JSON', '{\"a\":' + '[' * 999 + '1' + ']' * 999 + '}')",
    "insert('Variant(String, Array(String))', " + SELF_LIST + ")",
    "insert('JSON', '{\"a\":' * 15000 + '1' + '}' * 15000)",
    "insert('JSON', '{\"a\":' + '[' * 15000 + '1' + ']' * 15000 + '}')",
    "insert('JSON', '{\"a\":' * 15000 + '1' + '}' * 15000, arrow=True)",
    "insert('JSON', deep_arrow(101), arrow=True)",
    "insert('JSON', deep_arrow(900), arrow=True)",
    "insert('Dynamic', deep_arrow(900), arrow=True)",
    "insert('Dynamic', deep_arrow(900, struct=False), arrow=True)",
    "insert('Variant(JSON, String)', deep_arrow(900), arrow=True)",
    "insert('String', deep_arrow(900), arrow=True)",
])
def test_too_deep_is_refused(url, case):
    out = run(url, case)
    assert out.startswith("refused") and "deeper than" in out, out


@pytest.mark.parametrize("case", [
    "insert_whole(OnlyArray(deep_dictionary(300)))",
    "insert_whole(pa.chunked_array([deep_dictionary(300)]))",
])
def test_a_whole_array_too_deep_is_refused(url, case):
    out = run(url, case)
    assert out.startswith("refused") and "deeper than" in out, out


def test_a_deep_column_is_named(url):
    out = run(url, "insert_whole(pa.table({'ok': [1], 'bad': deep_dictionary(300)}))")
    assert out.startswith("refused column `bad`: ") and "deeper than" in out, out


@pytest.mark.parametrize("case", [
    "insert('JSON', deep_dict(900))",
    "insert('JSON', '{\"a\":' * 900 + '1' + '}' * 900)",
    "insert('JSON', '{\"a\":' * 900 + '1' + '}' * 900, arrow=True)",
    "insert('JSON', deep_arrow(100), arrow=True)",
    "insert('Dynamic', deep_arrow(30, struct=False), arrow=True)",
    "insert('Dynamic', deep_list(30))",
    "insert('JSON', {'a': deep_list(30)})",
])
def test_deep_within_the_limit_is_stored(url, case):
    assert run(url, case).startswith("stored"), case


@pytest.mark.parametrize("n", [999, 1000, 1001, 32000])
def test_reading_a_long_path(url, n):
    q = f"c.query('SELECT CAST(' + path({n}) + ' AS JSON) j').first_row[0]"
    # Python 3.11 cannot give the repr of a dict this deep.
    out = run(url, f"walk({q})")
    assert out == repr((n, "a", 1) if n <= 1000 else (1, ".".join(["a"] * n), 1))
    text = run(url, f"c.query_arrow('SELECT CAST(' + path({n}) + ' AS JSON) j').column(0)[0].as_py()")
    if n <= 1000:
        assert text == '{"a":' * n + "1" + "}" * n
    else:
        assert text == '{"' + ".".join(["a"] * n) + '":1}'
