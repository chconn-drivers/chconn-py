import os
import uuid

import pytest

import chconn

DEFAULT = "clickhouse://default@127.0.0.1:29500/default"


@pytest.fixture
def url():
    return os.environ.get("CHCONN_TEST_URL", DEFAULT)


@pytest.fixture
def client(url):
    with chconn.Client(url) as c:
        yield c


@pytest.fixture
def table_name(client):
    name = f"chpy_{uuid.uuid4().hex[:12]}"
    yield name
    client.command(f"DROP TABLE IF EXISTS {name}")


@pytest.fixture
def received_bytes(client):
    """The bytes the server read for a query, by its id, from its query log."""
    def received(qid):
        client.command("SYSTEM FLUSH LOGS")
        return client.command("SELECT ProfileEvents['NetworkReceiveBytes'] FROM system.query_log "
                              "WHERE query_id = {q:String} AND type = 'QueryFinish'",
                              parameters={"q": qid})
    return received


# Settings that allow the newer types, sent only where the server has them.
TYPE_SETTINGS = ["allow_experimental_variant_type", "allow_experimental_dynamic_type",
                 "allow_experimental_json_type", "allow_experimental_bfloat16_type",
                 "allow_experimental_time_time64_type", "enable_time_time64_type",
                 "allow_suspicious_variant_types", "allow_suspicious_low_cardinality_types"]


@pytest.fixture
def server_version(client):
    return tuple(int(x) for x in client.command("SELECT version()").split(".")[:2])


@pytest.fixture
def need(server_version):
    """Skips the test on a server older than `major.minor`."""
    def need(major, minor, what):
        if server_version < (major, minor):
            pytest.skip(f"{what} needs ClickHouse {major}.{minor}")
    return need


@pytest.fixture
def tclient(url, client):
    """A client whose settings allow every newer type the server has."""
    names = [r[0] for r in client.query(
        "SELECT name FROM system.settings WHERE name IN {n:Array(String)}",
        parameters={"n": TYPE_SETTINGS}).result_rows]
    sep = "&" if "?" in url else "?"
    with chconn.Client(url + sep + "&".join(f"{n}=1" for n in names)) as c:
        yield c
