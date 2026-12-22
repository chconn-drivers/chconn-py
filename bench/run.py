"""`python bench/run.py [--workload=a,b] [--clients=a,b] [--runs=5] [--rows=N] [--latency=N]
[--client-cpus=0-3] [--no-build] [--out=PATH]`

Builds the chconn wheel and installs it into its own venv (`.venv-bench`, which also holds the
other clients; never the editable source tree), starts the `chconnpy-bench` ClickHouse container,
runs every client x workload (each run its own process, pinned with taskset; one warm-up round,
then --runs timed rounds, round-robin), then the one-row latency check, removes the container,
and writes a Markdown table to --out and the per-round timings next to it as JSON.

Every run's rows and checksum must match the server's checksum of the workload's data; after an
insert the table's checksum must match too, or the runner stops. Exit 0 when every run matched.
A port of chconn-rs bench/competitors (runner.rs, run.sh).
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import time
import uuid
from importlib import metadata
from pathlib import Path

import urllib3

import clients as cl
import workloads as w

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
CONTAINER = "chconnpy-bench"
IMAGE = "clickhouse/clickhouse-server:26.8"
TCP_PORT, HTTP_PORT = 29600, 29623
SERVER_CPUS = "4-11"
CLIENT_CPUS = "0-3"  # default; --client-cpus overrides
VENV = ROOT / ".venv-bench"
PY = VENV / "bin" / "python"
LATENCY_CLIENTS = ["chconn-rows", "driver-rows", "connect-rows"]

http = urllib3.PoolManager()


def sh(*cmd, **kw):
    print("+", " ".join(map(str, cmd)), file=sys.stderr)
    return subprocess.run(list(map(str, cmd)), check=True, **kw)


# ---- build ----------------------------------------------------------------------------------

def build():
    """Builds the release wheel with the bench venv's Python and installs it there."""
    out = ROOT / "target" / "wheels" / "bench"
    shutil.rmtree(out, ignore_errors=True)
    maturin = shutil.which("maturin") or str(ROOT / ".venv" / "bin" / "maturin")
    sh(maturin, "build", "--release", "-i", PY, "-o", out, cwd=ROOT)
    (wheel,) = out.glob("*.whl")
    sh("uv", "pip", "install", "--python", PY, "--force-reinstall", "--no-deps", wheel)
    return wheel.name


def check_installed():
    """The bench venv imports chconn from its installed wheel, not from the source tree."""
    f = subprocess.run([PY, "-c", "import chconn; print(chconn._native.__file__)"],
                       cwd=BENCH, check=True, capture_output=True, text=True).stdout.strip()
    if "site-packages" not in f or str(ROOT / "python") in f:
        raise SystemExit(f"chconn is imported from {f}, not an installed wheel")
    return f


def wheel_tag():
    out = subprocess.run([PY, "-c", "from importlib import metadata as m; "
                          "d=m.distribution('chconn'); print([f for f in d.files if f.name=='WHEEL'][0].locate())"],
                         cwd=BENCH, check=True, capture_output=True, text=True).stdout.strip()
    return ", ".join(line.split(": ", 1)[1] for line in Path(out).read_text().splitlines()
                     if line.startswith("Tag:"))


def venv_versions():
    code = ("import json, platform; from importlib import metadata as m; print(json.dumps({'python': "
            "platform.python_version(), **{p: m.version(p) for p in ('pyarrow', 'pandas', 'polars', 'numpy', "
            "'clickhouse-connect', 'clickhouse-driver', 'urllib3')}}))")
    return json.loads(subprocess.run([PY, "-c", code], cwd=BENCH, check=True, capture_output=True,
                                     text=True).stdout)


# ---- server ---------------------------------------------------------------------------------

def start_server():
    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    sh("docker", "run", "-d", "--name", CONTAINER, "--cpus=4", "--memory=4g", f"--cpuset-cpus={SERVER_CPUS}",
       "-p", f"127.0.0.1:{TCP_PORT}:9000", "-p", f"127.0.0.1:{HTTP_PORT}:8123",
       "--ulimit", "nofile=262144:262144", "-e", "CLICKHOUSE_SKIP_USER_SETUP=1", IMAGE, stdout=subprocess.DEVNULL)
    for _ in range(120):
        try:
            if http.request("GET", f"http://127.0.0.1:{HTTP_PORT}/ping", retries=False).status == 200:
                return
        except urllib3.exceptions.HTTPError:
            pass
        time.sleep(0.5)
    raise SystemExit("ClickHouse did not answer /ping")


def stop_server():
    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)


def ch(sql):
    r = http.request("POST", f"http://127.0.0.1:{HTTP_PORT}/", body=sql.encode())
    if r.status != 200:
        raise RuntimeError(f"{sql[:200]}: HTTP {r.status}: {r.data.decode()[:500]}")
    return r.data.decode().strip()


def server_checksum(sql):
    rows, u, f4, sl, sc, nul, t = ch(sql).split("\t")
    return w.Expected(int(rows), f"{u}:{f4}:{sl}:{sc}:{nul}:{t}")


def server_cpu_ms(tag):
    """User + system CPU the server spent on the run's query, from system.query_log."""
    ch("SYSTEM FLUSH LOGS")
    # concat() keeps the tag itself out of this query's text.
    out = ch("SELECT ProfileEvents['UserTimeMicroseconds'] + ProfileEvents['SystemTimeMicroseconds'] "
             f"FROM system.query_log WHERE type = 'QueryFinish' AND position(query, concat('run-', '{tag}')) > 0")
    vals = out.split()
    return int(vals[0]) / 1000 if len(vals) == 1 else None


def load():
    return " / ".join(f"{x:.2f}" for x in os.getloadavg())


# ---- runs -----------------------------------------------------------------------------------

def client_env():
    return {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "CHCONN_BENCH_HOST": "127.0.0.1",
            "CHCONN_BENCH_TCP_PORT": str(TCP_PORT), "CHCONN_BENCH_HTTP_PORT": str(HTTP_PORT)}


def gen_ms(wl, rows):
    """Time to generate a row insert's input alone (w.insert_rows), once, in a pinned process."""
    code = ("import time, workloads as w; s = time.perf_counter(); w.insert_rows(%r, %d); "
            "print((time.perf_counter() - s) * 1000)" % (wl, rows))
    out = subprocess.run(["taskset", "-c", CLIENT_CPUS, str(PY), "-c", code],
                         cwd=BENCH, env=client_env(), check=True, capture_output=True, text=True)
    return float(out.stdout.strip())


def run_py(script, *args):
    cmd = ["taskset", "-c", CLIENT_CPUS, PY, BENCH / script, *args]
    out = subprocess.run(list(map(str, cmd)), cwd=BENCH, env=client_env(), capture_output=True, text=True)
    if out.returncode != 0:
        tail = " | ".join(out.stderr.strip().splitlines()[-5:])
        raise RuntimeError(f"exit {out.returncode}: {tail}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def fmt_table(workloads, clients, results, errors):
    lines = ["| Workload | Client | Median ms | Range ms | Median client CPU ms | Median peak RSS (MiB) "
             "| Median server CPU ms | Rows | Checksum match |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for wl in workloads:
        for c in clients:
            if not cl.supports(c, wl):
                continue
            if (wl, c) in errors:
                lines.append(f"| {wl} | {c} | failed (see below) | | | | | | |")
                continue
            v = results[(wl, c)]
            ms = statistics.median(r["ms"] for r in v)
            client_cpu = statistics.median(r["cpu_ms"] for r in v)
            rss = statistics.median(r["peak_rss_bytes"] for r in v) / 1048576
            cpus = [r["server_cpu_ms"] for r in v if r.get("server_cpu_ms") is not None]
            cpu = f"{statistics.median(cpus):.0f}" if cpus and len(cpus) == len(v) else (
                "—" if w.is_insert(wl) else "n/a")
            lines.append(f"| {wl} | {c} | {ms:.0f} | {min(r['ms'] for r in v):.0f}–{max(r['ms'] for r in v):.0f} "
                         f"| {client_cpu:.0f} | {rss:.1f} | {cpu} | {v[0]['rows']} | yes |")
    return "\n".join(lines)


def fmt_latency(lat):
    lines = ["| Client | Median of round medians µs | Range of round medians µs | Mean µs (median round) "
             "| p99 µs (median round) |", "| --- | ---: | ---: | ---: | ---: |"]
    for c, v in lat.items():
        med = sorted(v, key=lambda r: r["median_us"])[len(v) // 2]
        lines.append(f"| {c} | {med['median_us']:.0f} | {min(r['median_us'] for r in v):.0f}–"
                     f"{max(r['median_us'] for r in v):.0f} | {med['mean_us']:.0f} | {med['p99_us']:.0f} |")
    return "\n".join(lines)


def header(args, version, wheel, tag, lib, vers, expected, gen, loads):
    pkgs = ", ".join(f"{p} {v}" for p, v in vers.items() if p != "python")
    exp = "\n".join(f"  - {wl}: {e.rows} rows, `{e.checksum}`" for wl, e in expected.items())
    gen_lines = "\n".join(f"  - {wl}: {ms:.0f} ms" for wl, ms in gen.items()) or "  - (no insert workload run)"
    return f"""# chconn: Python ClickHouse clients, measured

Generated by `python bench/run.py {' '.join(sys.argv[1:])}` on {time.strftime('%Y-%m-%d %H:%M')}.
Rows per workload: {args.rows if args.rows else 'full (select/insert 5,000,000; wide-select/wide-insert 100,000)'}.

## Setup

- Python {vers['python']} ({platform.machine()}) for every client; {pkgs}
- chconn wheel `{wheel or '(not rebuilt: --no-build)'}` (tags {tag}), installed into its own venv
  `{VENV.name}` and imported from `{Path(lib).relative_to(VENV)}` in it
- ClickHouse {version} (`{IMAGE}`) in Docker container `{CONTAINER}`, `--cpus=4 --memory=4g
  --cpuset-cpus={SERVER_CPUS}`, over loopback (native {TCP_PORT}, HTTP {HTTP_PORT})
- Each client run is its own process, pinned with `taskset -c {CLIENT_CPUS}`,
  apart from the server's cores
- 1 warm-up round, then {args.runs} timed round(s); clients run round-robin within each round
- Load average (1/5/15 min) at start: {loads[0]}; at end: {loads[1]}. The machine was not idle.
- No transport compression (chconn sends none, clickhouse-connect `compress=False`, clickhouse-driver
  `compression=False`, raw HTTP without `enable_http_compression`). ClickHouse 26.8 also compresses
  Arrow/ArrowStream output with LZ4 frames by default; every Arrow client sets
  `output_format_arrow_compression_method=none`.
- `-dict` variants also set `output_format_arrow_low_cardinality_as_dictionary=1`, so LowCardinality
  arrives as an Arrow dictionary, as chconn returns it.

## Method

- **Time** runs from before the client (or connection) is created until the result is fully
  materialised in the form the client returns, or, for inserts, until the insert call has
  returned. Imports are done before the clock starts.
- **Insert input.** Row inserts (`-rows`) generate their input tuples inside the timed region, as
  in chconn-rs. Columnar inserts get their input (a `pyarrow.Table`, a pandas or polars DataFrame,
  or a dict of NumPy arrays and lists) built before the clock starts, since each client takes a
  different form. Generating the row input alone (timed once per workload in its own pinned
  process, no client) took:
{gen_lines}
- **Checksum:** every value the client returned (select) or was given (insert) is folded into the
  chconn-rs checksum `u:f*4:sl:sc:nul:t` *after* the clock stops: per-kind sums over all columns of
  a kind (integer sum, float sum x 4, total string length in characters, sum of each string's last
  code point, null count, DateTime epoch seconds), plus the row count and the result's width. It is
  order-insensitive and checks strings only by character length and last code point. Columnar
  results are folded with `pyarrow.compute`, row results with one Python loop shared by every row
  client. Each is compared with the server's checksum of the workload's data; after each insert run
  the table's checksum is compared too.
- **Tables.** Every table is `ENGINE = Memory`. Each select reads a table filled once before its
  runs; a Memory table returns the blocks it was filled with, so the fill uses {w.BLOCK_ROWS:,}-row
  blocks for the narrow table and {w.WIDE_BLOCK_ROWS:,}-row blocks for the 200-column one, near what
  a MergeTree read gives. Inserts write into Memory tables: no compression, sorting or disk writes.
- **Client CPU** is the run's process user + system CPU time (`time.process_time()`, every thread)
  over the same timed part as the wall time. A client that decodes on several threads can use more
  CPU than wall time.
- **Peak RSS** is `ru_maxrss` of the run's process, read right after the clock stops.
- **Server CPU** (selects): `ProfileEvents['UserTimeMicroseconds'] + ProfileEvents['SystemTimeMicroseconds']`
  of the run's query in `system.query_log`, found by a unique `/* run-<uuid> */` comment.
- Insert blocks: chconn 65,536 rows; clickhouse-driver `insert_block_size=65536`; raw HTTP writes
  65,536-row record batches; clickhouse-connect chooses its own.
- **Return shapes are each client's defaults**: chconn returns LowCardinality as an Arrow
  dictionary and DateTime as `timestamp[s, UTC]`; connect-arrow and http-arrowstream return
  LowCardinality as plain strings and DateTime as `uint32`; connect-df returns naive `datetime64`;
  driver-np returns LowCardinality as pandas `category`.
- Expected checksums:
{exp}

## Results
"""


def main():
    global CLIENT_CPUS
    p = argparse.ArgumentParser()
    p.add_argument("--workload", default=",".join(w.WORKLOADS))
    p.add_argument("--clients", default=",".join(cl.CLIENTS))
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--rows", type=int)
    p.add_argument("--latency", type=int, default=10_000, help="SELECT 1 per latency round; 0 skips it")
    p.add_argument("--no-build", action="store_true")
    p.add_argument("--out", default=str(BENCH / "results" / "run.md"))
    p.add_argument("--client-cpus", default=CLIENT_CPUS, help="taskset CPU list for client runs")
    args = p.parse_args()
    CLIENT_CPUS = args.client_cpus
    workloads = [x for x in args.workload.split(",") if x]
    clients = args.clients.split(",")
    for c in clients:
        if c not in cl.CLIENTS:
            raise SystemExit(f"unknown client {c}")

    wheel = None if args.no_build else build()
    lib = check_installed()
    tag = wheel_tag()
    vers = venv_versions()
    loads = [load()]

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    start_server()
    try:
        version = ch("SELECT version()")
        results, errors, expected, gen, lat = {}, {}, {}, {}, {}
        mismatch = None
        for wl in workloads:
            rows = args.rows or w.full_rows(wl)
            table = w.table_of(wl)
            if table:
                ch(f"DROP TABLE IF EXISTS {table}")
                ch(w.create_table_sql(table, wl))
                if not w.is_insert(wl):
                    ch(w.fill_sql(table, wl, rows))
            if w.is_insert(wl):
                gen[wl] = gen_ms(wl, rows)
                print(f"{wl}: generating the row input alone took {gen[wl]:.0f} ms", file=sys.stderr)
            exp = expected[wl] = server_checksum(w.checksum_sql(w.source_sql(wl, rows), wl))
            print(f"{wl}: expected {exp.rows} rows, checksum {exp.checksum}", file=sys.stderr)
            for rnd in range(args.runs + 1):
                for c in clients:
                    if not cl.supports(c, wl) or (wl, c) in errors:
                        continue
                    if w.is_insert(wl):
                        ch(f"TRUNCATE TABLE {table}")
                    tag_ = uuid.uuid4().hex
                    try:
                        r = run_py("clients.py", c, wl, rows, tag_)
                    except Exception as e:  # noqa: BLE001
                        print(f"{wl} {c}: FAILED: {e}", file=sys.stderr)
                        errors[(wl, c)] = str(e)
                        continue
                    problems = []
                    if w.Expected(r["rows"], r["checksum"]) != exp:
                        problems.append(f"reported {r['rows']} rows, checksum {r['checksum']}")
                    if w.is_insert(wl):
                        got = server_checksum(w.checksum_sql(f"SELECT * FROM {table}", wl))
                        if got != exp:
                            problems.append(f"table holds {got.rows} rows, checksum {got.checksum}")
                    else:
                        r["server_cpu_ms"] = server_cpu_ms(tag_)
                    if problems:
                        mismatch = (f"CHECKSUM MISMATCH: {c} {wl}: {'; '.join(problems)}; "
                                    f"expected {exp.rows} rows, checksum {exp.checksum}")
                        break
                    label = "warm-up" if rnd == 0 else f"run {rnd}"
                    print(f"{wl} {c} {label}: {r['ms']:.1f} ms, client CPU {r['cpu_ms']:.1f} ms, "
                          f"{r['peak_rss_bytes'] / 1048576:.1f} MiB, "
                          f"server CPU {r.get('server_cpu_ms')} ms", file=sys.stderr)
                    if rnd > 0:
                        results.setdefault((wl, c), []).append(r)
                if mismatch:
                    break
            if table:
                ch(f"DROP TABLE IF EXISTS {table}")
            if mismatch:
                break
        if args.latency and not mismatch:
            for rnd in range(args.runs + 1):
                for c in LATENCY_CLIENTS:
                    r = run_py("latency.py", c, args.latency)
                    print(f"latency {c} {'warm-up' if rnd == 0 else f'run {rnd}'}: median "
                          f"{r['median_us']:.0f} µs", file=sys.stderr)
                    if rnd > 0:
                        lat.setdefault(c, []).append(r)
    finally:
        stop_server()
    loads.append(load())

    if mismatch:
        print(mismatch, file=sys.stderr)
        sys.exit(1)
    table_md = fmt_table(workloads, clients, results, errors)
    notes = [f"- {wl} / {c} failed: {e}" for (wl, c), e in errors.items()]
    body = header(args, version, wheel, tag, lib, vers, expected, gen, loads) + "\n" + table_md + "\n"
    body += ("\n" + "\n".join(notes) + "\n") if notes else ""
    body += ("\n\"Checksum match\" means every run, warm-up included, matched the server's checksum of the "
             "data; for inserts, the table's checksum after the insert matched too.\n")
    if lat:
        body += (f"\n## One-row latency\n\n{args.latency:,} x `SELECT 1` per round on one client (one "
                 "connection reused), after 20 untimed queries; 1 warm-up round, then "
                 f"{args.runs} rounds, round-robin.\n\n" + fmt_latency(lat) + "\n")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body)
    runs = [{"workload": wl, "client": c, "round": i + 1, **r} for (wl, c), v in results.items()
            for i, r in enumerate(v)]
    out.with_suffix(".json").write_text(json.dumps(
        {"command": " ".join(sys.argv), "client_cpus": CLIENT_CPUS, "load": loads, "versions": vers,
         "insert_input_generation_ms": gen, "errors": {f"{wl}/{c}": e for (wl, c), e in errors.items()},
         "runs": runs, "latency": lat}, indent=1) + "\n")
    print(table_md)
    if notes:
        print("\n".join(notes))
    print(f"wrote {out}; chconn _native sha256 {hashlib.sha256(Path(lib).read_bytes()).hexdigest()[:12]}",
          file=sys.stderr)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
