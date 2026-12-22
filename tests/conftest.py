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
