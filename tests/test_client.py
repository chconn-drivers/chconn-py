import concurrent.futures
import gc
import os

import pytest

import chconn


def test_command_returns_first_value(client):
    assert client.command("SELECT 42") == 42
    assert client.command("SELECT 'x'") == "x"
    assert client.command("CREATE TEMPORARY TABLE IF NOT EXISTS t1 (a UInt8)") is None


def test_command_runs_inserts(client, table_name):
    client.command(f"CREATE TABLE {table_name} (a UInt32, s String) ENGINE = MergeTree ORDER BY a")
    assert client.command(f"INSERT INTO {table_name} SELECT number, toString(number) FROM numbers(3)") is None
    assert client.command(f"  /* c */ -- d\n insert into {table_name} VALUES (10, 'x'), (11, 'y')") is None
    assert client.command(
        f"INSERT INTO {table_name} SELECT {{v:UInt32}}, 'p'", parameters={"v": 20},
        settings={"async_insert": 0}, query_id="chpy-insert-qid") is None
    assert client.query(f"SELECT a, s FROM {table_name} ORDER BY a").result_rows == [
        (0, "0"), (1, "1"), (2, "2"), (10, "x"), (11, "y"), (20, "p")]
    with client.connection() as conn:
        conn.command("CREATE TEMPORARY TABLE tmp_ins (a UInt8)")
        assert conn.command("INSERT INTO tmp_ins VALUES (1), (2)") is None
        assert conn.command("INSERT INTO tmp_ins SELECT 3") is None
        assert conn.command("SELECT sum(a) FROM tmp_ins") == 6
    with pytest.raises(chconn.ServerError) as e:
        client.command("INSERT INTO no_such_table_chpy VALUES (1)")
    assert "use insert() or exec()" not in str(e.value)
    assert client.command("SELECT 1") == 1


def test_parameters_and_settings(client):
    assert client.command("SELECT {v:UInt32} + 1", parameters={"v": 41}) == 42
    assert client.command("SELECT getSetting('max_threads')", settings={"max_threads": 3}) == 3


def test_server_error_fields(client):
    with pytest.raises(chconn.ServerError) as e:
        client.command("SELECT * FROM no_such_table_chpy")
    assert e.value.code == 60 and e.value.message


def test_bad_port_is_network_error():
    with pytest.raises(chconn.NetworkError):
        chconn.Client(host="127.0.0.1", port=1).ping()


def test_timeout_is_builtin_timeout(client):
    with pytest.raises(TimeoutError):
        client.command("SELECT sleep(2)", timeout=0.5)
    assert client.command("SELECT 1") == 1  # the pool still works


def test_url_and_kwargs_conflict():
    with pytest.raises(chconn.UsageError):
        chconn.Client("clickhouse://localhost:9000", host="x")


def test_shared_across_threads(client):
    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        assert sorted(ex.map(lambda i: client.command(f"SELECT {i}"), range(64))) == list(range(64))


def test_context_manager_closes(url):
    with chconn.Client(url) as c:
        c.ping()
    with pytest.raises(chconn.UsageError):
        c.ping()


def test_missing_ca_cert_is_usage_error(tmp_path):
    path = tmp_path / "no-such-ca.pem"
    with pytest.raises(chconn.UsageError, match="no-such-ca.pem"):
        chconn.Client(secure=True, ca_cert=str(path))


def test_server_timezone(client, url):
    tz = client.server_timezone
    assert isinstance(tz, str) and tz
    assert tz == client.command("SELECT serverTimezone()")
    with client.connection() as conn:
        assert conn.server_timezone == tz
    with chconn.Client(url) as fresh:
        assert fresh.server_timezone == tz  # asked before any query


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_client_dropped_in_fork_child_spares_parent(url):
    client = chconn.Client(url)
    assert client.command("SELECT 1") == 1  # leaves an idle connection
    pid = os.fork()
    if pid == 0:
        # The child never uses the client; dropping it must not touch the
        # parent's pool (its sockets share the parent's epoll instance).
        del client
        gc.collect()
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert client.command("SELECT 2", timeout=5) == 2
    client.close()


@pytest.mark.parametrize("size", [0, -1])
def test_pool_size_below_one_is_usage_error(url, size):
    with pytest.raises(chconn.UsageError, match="pool"):
        chconn.Client(url, pool_size=size)


@pytest.mark.parametrize("method,missing", [("query_arrow", "pyarrow"), ("query_df", "pyarrow"),
                                            ("query_df", "pandas"), ("query_polars", "polars")])
def test_missing_dependency_raises_before_the_query(client, monkeypatch, method, missing):
    import sys
    import uuid

    monkeypatch.setitem(sys.modules, missing, None)
    qid = f"chpy-{uuid.uuid4()}"
    with pytest.raises(ImportError):
        getattr(client, method)("SELECT 1", query_id=qid)
    monkeypatch.undo()
    client.command("SYSTEM FLUSH LOGS")
    assert client.command("SELECT count() FROM system.query_log WHERE query_id = {q:String}",
                          parameters={"q": qid}) == 0


def test_closed_connection_says_connection(client):
    with client.connection() as conn:
        pass
    with pytest.raises(chconn.UsageError, match="the connection is closed"):
        conn.query("SELECT 1")
    with pytest.raises(chconn.UsageError, match="the connection is closed"):
        conn.server_timezone
    client.close()
    with pytest.raises(chconn.UsageError, match="the client is closed"):
        client.query("SELECT 1")


def test_parameters_and_settings_take_any_mapping(client):
    from types import MappingProxyType

    chconn.Client(settings=MappingProxyType({"max_threads": 2})).close()
    assert client.command("SELECT {v:UInt32} + 1", parameters=MappingProxyType({"v": 41})) == 42
    assert client.command("SELECT getSetting('max_threads')",
                          settings=MappingProxyType({"max_threads": 3})) == 3
