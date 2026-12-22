"""`python bench/compare.py RESULTS.json`: chconn against each library, from one run of `run.py`,
as a Markdown table.

chconn is compared with a library's best (lowest-median) mode. It counts as faster when its median
is lower *and* it was faster in at least 4 of 5 rounds (round i against round i).

- Columnar: every chconn columnar mode against the best clickhouse-connect mode and the best
  clickhouse-driver mode, on all four workloads, and `query_arrow`/`insert_arrow` against raw HTTP
  ArrowStream.
- Rows: chconn rows against clickhouse-driver rows and clickhouse-connect rows.
- One-row latency: chconn against clickhouse-driver.

The comparison is on wall time. The median client CPU time (user + system, every thread) of each
side is printed beside it; runs from before it was recorded show "—".
"""

import json
import statistics
import sys

COLUMNAR = {
    "select": (["chconn-arrow", "chconn-df", "chconn-polars"],
               ["connect-arrow", "connect-arrow-dict", "connect-df", "connect-np"], ["driver-cols", "driver-np"]),
    "insert": (["chconn-arrow", "chconn-df", "chconn-polars", "chconn-cols"],
               ["connect-arrow", "connect-df"], ["driver-np"]),
}
WORKLOADS = ["select", "wide-select", "insert", "wide-insert"]


def kind(wl):
    return "insert" if wl.endswith("insert") else "select"


def compare(runs, wl, a, others):
    """`a` against the lowest-median client of `others` (those that ran)."""
    sel = {c: [r for r in runs if r["workload"] == wl and r["client"] == c] for c in [a, *others]}
    ms = {c: [r["ms"] for r in v] for c, v in sel.items() if v}
    if a not in ms or len(ms) < 2:
        return None
    best = min((c for c in ms if c != a), key=lambda c: statistics.median(ms[c]))
    mine, theirs = ms[a], ms[best]
    faster = sum(x < y for x, y in zip(mine, theirs))
    m, t = statistics.median(mine), statistics.median(theirs)
    ok = m < t and faster >= 4

    def cpu(c):
        v = [r.get("cpu_ms") for r in sel[c]]
        return statistics.median(v) if None not in v else None

    return {"chconn": a, "other": best, "m": m, "t": t, "cpu_m": cpu(a), "cpu_t": cpu(best), "range_m": (min(mine), max(mine)),
            "range_t": (min(theirs), max(theirs)), "faster": f"{faster}/{len(mine)}", "faster_overall": ok}


def row(what, wl, r):
    if r is None:
        return f"| {what} | {wl} | — | — | | | | | | | not run |"
    verdict = "faster" if r["faster_overall"] else "slower" if r["m"] > r["t"] else "level"

    def cpu(v):
        return "—" if v is None else f"{v:.0f}"

    return (f"| {what} | {wl} | {r['chconn']} | {r['other']} | {r['m']:.0f} ({r['range_m'][0]:.0f}–{r['range_m'][1]:.0f}) "
            f"| {r['t']:.0f} ({r['range_t'][0]:.0f}–{r['range_t'][1]:.0f}) | {r['m'] / r['t']:.2f}× | {r['faster']} "
            f"| {cpu(r['cpu_m'])} | {cpu(r['cpu_t'])} | {verdict} |")


def main():
    data = json.load(open(sys.argv[1]))
    runs = data["runs"]
    out = ["| Comparison | Workload | chconn | Best competitor mode | chconn ms (range) | Competitor ms (range) "
           "| Ratio | Rounds chconn faster | chconn client CPU ms | Competitor client CPU ms | chconn is |",
           "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for wl in WORKLOADS:
        mine, connect, driver = COLUMNAR[kind(wl)]
        for c in mine:
            out.append(row("Columnar vs clickhouse-connect", wl, compare(runs, wl, c, connect)))
            out.append(row("Columnar vs clickhouse-driver", wl, compare(runs, wl, c, driver)))
    for wl in WORKLOADS:
        out.append(row("Rows vs clickhouse-driver", wl, compare(runs, wl, "chconn-rows", ["driver-rows"])))
        if kind(wl) == "select":
            out.append(row("Rows vs clickhouse-driver", wl,
                           compare(runs, wl, "chconn-rows-stream", ["driver-rows"])))
    for wl in WORKLOADS:
        out.append(row("Rows vs clickhouse-connect", wl,
                       compare(runs, wl, "chconn-rows", ["connect-rows"])))
    for wl in WORKLOADS:
        others = ["http-arrowstream", "http-arrowstream-dict"] if kind(wl) == "select" else ["http-arrowstream"]
        out.append(row("Raw HTTP ArrowStream", wl, compare(runs, wl, "chconn-arrow", others)))
    lat = data.get("latency") or {}
    if "chconn-rows" in lat and "driver-rows" in lat:
        mine = [r["median_us"] for r in lat["chconn-rows"]]
        theirs = [r["median_us"] for r in lat["driver-rows"]]
        m, t = statistics.median(mine), statistics.median(theirs)
        faster = sum(x <= y for x, y in zip(mine, theirs))
        out.append(f"| One-row latency (µs) | SELECT 1 | chconn-rows | driver-rows | {m:.0f} ({min(mine):.0f}–"
                   f"{max(mine):.0f}) | {t:.0f} ({min(theirs):.0f}–{max(theirs):.0f}) | {m / t:.2f}× "
                   f"| {faster}/{len(mine)} not slower | | | {'faster' if m < t else 'slower'} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
