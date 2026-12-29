"""Runs the README's Python examples, in order, in one namespace, against CHCONN_TEST_URL."""

import os
import re
import uuid
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit

import pytest

import chconn

README = Path(__file__).resolve().parent.parent / "README.md"
DEFAULT = "clickhouse://default@127.0.0.1:29500/default"


def blocks():
    found = re.findall(r"^```python\n(.*?)^```", README.read_text(), re.S | re.M)
    # chDB is half a gigabyte: its example runs only where it is installed.
    return [b for b in found if "import chdb" not in b or find_spec("chdb")]


def test_readme_examples_run():
    pytest.importorskip("pandas")
    pytest.importorskip("polars")
    url = os.environ.get("CHCONN_TEST_URL", DEFAULT)
    u = urlsplit(url)
    table = f"chpy_{uuid.uuid4().hex[:12]}"
    code = "\n".join(blocks())
    code = code.replace('"clickhouse://default@localhost:9000/default"', repr(url))
    code = code.replace('host="localhost", port=9000, username="default", password="", database="default"',
                        f"host={u.hostname!r}, port={u.port or 9000}, username={u.username or 'default'!r}, "
                        f"password={u.password or ''!r}, database={u.path.lstrip('/') or 'default'!r}")
    code = re.sub(r"\btrades\b", table, code)
    assert url in code
    try:
        exec(compile(code, str(README), "exec"), {"__name__": "readme"})
    finally:
        with chconn.Client(url) as c:
            c.command(f"DROP TABLE IF EXISTS {table}")
