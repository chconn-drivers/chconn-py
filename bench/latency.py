"""`python latency.py <client> <n>`: n x `SELECT 1` on one client (one connection reused where the
client allows), after 20 untimed queries. Prints one JSON line."""

import json
import statistics
import sys
import time

from clients import CHCONN_URL, HOST, HTTP, TCP


def main():
    client, n = sys.argv[1], int(sys.argv[2])
    if client == "chconn-rows":
        import chconn

        c = chconn.Client(CHCONN_URL)

        def q():
            return c.query("SELECT 1").result_rows
    elif client == "driver-rows":
        import clickhouse_driver

        c = clickhouse_driver.Client(HOST, port=TCP, user="default", compression=False)

        def q():
            return c.execute("SELECT 1")
    elif client == "connect-rows":
        import clickhouse_connect

        c = clickhouse_connect.get_client(host=HOST, port=HTTP, username="default", compress=False)

        def q():
            return c.query("SELECT 1").result_rows
    else:
        raise SystemExit(f"unknown client {client}")
    for _ in range(20):
        q()
    lat = []
    for _ in range(n):
        s = time.perf_counter()
        r = q()
        lat.append((time.perf_counter() - s) * 1e6)
        if list(r) != [(1,)]:
            raise SystemExit(f"{client} returned {r!r}")
    lat.sort()
    print(json.dumps({"client": client, "n": n, "mean_us": statistics.mean(lat), "median_us": lat[n // 2],
                      "p99_us": lat[int(n * 0.99)], "max_us": lat[-1]}))


if __name__ == "__main__":
    main()
