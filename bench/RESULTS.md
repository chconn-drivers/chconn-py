# chconn benchmarks

Every number here comes from two runs of `bench/run.py`, each over all clients and workloads. The
full per-client tables, with client CPU, peak RSS and server CPU, are in
[`results/cpus-0-3.md`](results/cpus-0-3.md) (clients on 4 cpus) and
[`results/cpu-2.md`](results/cpu-2.md) (one client core). The per-round timings are in the `.json`
files beside them, and `python bench/compare.py bench/results/<run>.json` rebuilds each comparison
table.

## Summary

Times are medians; unless a line says otherwise, from the 4-cpu run.

- **Rows:** `query`, `query_rows_stream` and `insert` with tuples beat clickhouse-driver on all four
  workloads, in 5 of 5 rounds: 0.24× to 0.69× of its time. They beat clickhouse-connect too.
- **One-row latency:** 10,000 × `SELECT 1`: chconn 498 µs median, clickhouse-driver 592 µs.
- **Columnar:** `query_arrow`, `query_df`, `query_polars`, `insert_arrow`, `insert_df`
  (pandas and polars) and `insert` with a dict of NumPy arrays (`chconn-cols`) beat the best
  clickhouse-connect mode and the best clickhouse-driver mode on all four workloads, in 5 of 5
  rounds. The closest is `chconn-cols`, at 0.59× on both inserts.
- **Raw HTTP ArrowStream: chconn loses both selects on one client core.**
  There `query_arrow` takes 135 against 83 ms on the narrow select (1.63×) and 172 against 137 ms
  on the wide one (1.25×), and is slower in every round. With 4 client cpus it is faster on the wide
  select (99 against 145 ms) and about level on the narrow one (79 against 84 ms, 4 of 5 rounds,
  overlapping ranges). `insert_arrow` is faster on both inserts in both runs.
- **`query_arrow` uses more client CPU than raw HTTP ArrowStream** on every select: 256 against
  118 ms (narrow) and 316 against 164 ms (wide) with 4 cpus, 133 against 80 ms and 165 against
  125 ms on one core. With 4 cpus it spreads that work over several threads; with one it cannot,
  and the extra CPU shows as wall time.

## Setup

- Python 3.12.16 for every client, in one venv (`.venv-bench`): pyarrow 27.0.0, pandas 3.1.2,
  polars 2.2.0, numpy 2.5.5, clickhouse-connect 1.14.0, clickhouse-driver 0.2.11 (with its NumPy
  extra), urllib3 2.8.1.
- chconn built with `maturin build --release` as `chconn-0.1.0-cp311-abi3-manylinux_2_38_x86_64.whl`
  and installed into that venv; the runner checks it is imported from `site-packages`, not from
  the source tree.
- ClickHouse 26.8.47.5 (`clickhouse/clickhouse-server:26.8`) in its own Docker container,
  `--cpus=4 --memory=4g --cpuset-cpus=4-11`, over loopback through Docker's port proxy.
- Clients run pinned with `taskset -c 0-3` (4 threads on 2 cores), or `taskset -c 2` for the
  one-core run, apart from the server's cpus.
- Workloads:
  - **select**: 5,000,000 rows × (UInt64, String, Float64, DateTime('UTC'));
  - **wide-select**: 100,000 rows × 200 columns (UInt64, Float64, String, Nullable(String),
    LowCardinality(String), 40 of each);
  - **insert**: the select's 5,000,000 rows;
  - **wide-insert**: the wide-select's 100,000 × 200.
- Every table is `ENGINE = Memory`, to keep the server's share of the timings small. Each select
  reads a table filled once before its runs, so no rows are generated in the timed query; inserts
  involve no table compression, sorting or disk writes. A Memory table returns the blocks it was
  filled with, so the fill uses 65,536-row blocks for the narrow table and 8,192-row blocks for the
  200-column one, near what a MergeTree read gives.
- Each run is its own process. 1 warm-up round, then 5 timed rounds, round-robin over clients.
  Median and range of the 5 rounds.
- Checksums: every value each client returned or was given is folded into a checksum
  after the clock stops, and compared with the server's checksum of the same data; after every
  insert the table's checksum is compared too. **Every run matched**, warm-up rounds included.
- **Client CPU** is the process's user plus system time (`time.process_time()`, every thread) over
  the same timed part as the wall time. A client that works on several threads can use more CPU than
  wall time. The comparisons are on wall time; the tables
  print the median client CPU of both sides.
- No compression anywhere. Every Arrow client over HTTP sets
  `output_format_arrow_compression_method=none` (ClickHouse 26.8 defaults to LZ4 frames); the
  `-dict` variants also set `output_format_arrow_low_cardinality_as_dictionary=1`.

### Clients

| Client | Select | Insert |
| --- | --- | --- |
| chconn-arrow | `query_arrow` | `insert_arrow(pyarrow.Table)` |
| chconn-df | `query_df` | `insert_df(pandas.DataFrame)` |
| chconn-polars | `query_polars` | `insert_df(polars.DataFrame)` |
| chconn-cols | — | `insert(dict of columns)`: NumPy arrays for numbers and DateTime (epoch seconds), lists for strings |
| chconn-rows | `query().result_rows` | `insert(list of tuples)` |
| chconn-rows-stream | `query_rows_stream`, all blocks into one list | — |
| connect-arrow, connect-arrow-dict | `query_arrow` | `insert_arrow` |
| connect-df | `query_df` | `insert_df` |
| connect-np | `query_np` | — |
| connect-rows | `query().result_rows` | `insert(list of tuples)` |
| http-arrowstream, http-arrowstream-dict | `POST ... FORMAT ArrowStream`, `pyarrow.ipc` | `INSERT ... FORMAT ArrowStream`, 65,536-row batches |
| driver-rows | `execute` | `execute("INSERT ... VALUES", rows)`, `insert_block_size=65536` |
| driver-cols | `execute(columnar=True)` | — |
| driver-np | `query_dataframe` (`use_numpy=True`) | `insert_dataframe` (`use_numpy=True`) |

## Clients on cpus 0-3

chconn is compared with each library's best (lowest-median) mode. It counts as faster when its
median is lower and it was faster in at least 4 of 5 rounds (round i against round i). Every chconn
columnar mode is compared, not only the matching one.

| Comparison | Workload | chconn | Best competitor mode | chconn ms (range) | Competitor ms (range) | Ratio | Rounds chconn faster | chconn client CPU ms | Competitor client CPU ms | chconn is |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Columnar vs clickhouse-connect | select | chconn-arrow | connect-arrow-dict | 79 (76–91) | 455 (439–609) | 0.17× | 5/5 | 256 | 279 | faster |
| Columnar vs clickhouse-driver | select | chconn-arrow | driver-np | 79 (76–91) | 2690 (1575–3522) | 0.03× | 5/5 | 256 | 2687 | faster |
| Columnar vs clickhouse-connect | select | chconn-df | connect-arrow-dict | 175 (157–340) | 455 (439–609) | 0.38× | 5/5 | 390 | 279 | faster |
| Columnar vs clickhouse-driver | select | chconn-df | driver-np | 175 (157–340) | 2690 (1575–3522) | 0.07× | 5/5 | 390 | 2687 | faster |
| Columnar vs clickhouse-connect | select | chconn-polars | connect-arrow-dict | 81 (78–92) | 455 (439–609) | 0.18× | 5/5 | 180 | 279 | faster |
| Columnar vs clickhouse-driver | select | chconn-polars | driver-np | 81 (78–92) | 2690 (1575–3522) | 0.03× | 5/5 | 180 | 2687 | faster |
| Columnar vs clickhouse-connect | wide-select | chconn-arrow | connect-arrow-dict | 99 (95–104) | 414 (407–429) | 0.24× | 5/5 | 316 | 274 | faster |
| Columnar vs clickhouse-driver | wide-select | chconn-arrow | driver-cols | 99 (95–104) | 1264 (1239–1289) | 0.08× | 5/5 | 316 | 1387 | faster |
| Columnar vs clickhouse-connect | wide-select | chconn-df | connect-arrow-dict | 124 (117–128) | 414 (407–429) | 0.30× | 5/5 | 300 | 274 | faster |
| Columnar vs clickhouse-driver | wide-select | chconn-df | driver-cols | 124 (117–128) | 1264 (1239–1289) | 0.10× | 5/5 | 300 | 1387 | faster |
| Columnar vs clickhouse-connect | wide-select | chconn-polars | connect-arrow-dict | 102 (101–107) | 414 (407–429) | 0.25× | 5/5 | 219 | 274 | faster |
| Columnar vs clickhouse-driver | wide-select | chconn-polars | driver-cols | 102 (101–107) | 1264 (1239–1289) | 0.08× | 5/5 | 219 | 1387 | faster |
| Columnar vs clickhouse-connect | insert | chconn-arrow | connect-df | 91 (89–158) | 888 (805–1207) | 0.10× | 5/5 | 89 | 880 | faster |
| Columnar vs clickhouse-driver | insert | chconn-arrow | driver-np | 91 (89–158) | 623 (596–641) | 0.15× | 5/5 | 89 | 588 | faster |
| Columnar vs clickhouse-connect | insert | chconn-df | connect-df | 112 (101–122) | 888 (805–1207) | 0.13× | 5/5 | 122 | 880 | faster |
| Columnar vs clickhouse-driver | insert | chconn-df | driver-np | 112 (101–122) | 623 (596–641) | 0.18× | 5/5 | 122 | 588 | faster |
| Columnar vs clickhouse-connect | insert | chconn-polars | connect-df | 92 (90–97) | 888 (805–1207) | 0.10× | 5/5 | 89 | 880 | faster |
| Columnar vs clickhouse-driver | insert | chconn-polars | driver-np | 92 (90–97) | 623 (596–641) | 0.15× | 5/5 | 89 | 588 | faster |
| Columnar vs clickhouse-connect | insert | chconn-cols | connect-df | 367 (361–379) | 888 (805–1207) | 0.41× | 5/5 | 367 | 880 | faster |
| Columnar vs clickhouse-driver | insert | chconn-cols | driver-np | 367 (361–379) | 623 (596–641) | 0.59× | 5/5 | 367 | 588 | faster |
| Columnar vs clickhouse-connect | wide-insert | chconn-arrow | connect-df | 230 (223–257) | 1317 (1294–1343) | 0.17× | 5/5 | 168 | 1289 | faster |
| Columnar vs clickhouse-driver | wide-insert | chconn-arrow | driver-np | 230 (223–257) | 1330 (1325–1347) | 0.17× | 5/5 | 168 | 1325 | faster |
| Columnar vs clickhouse-connect | wide-insert | chconn-df | connect-df | 223 (214–233) | 1317 (1294–1343) | 0.17× | 5/5 | 171 | 1289 | faster |
| Columnar vs clickhouse-driver | wide-insert | chconn-df | driver-np | 223 (214–233) | 1330 (1325–1347) | 0.17× | 5/5 | 171 | 1325 | faster |
| Columnar vs clickhouse-connect | wide-insert | chconn-polars | connect-df | 224 (204–247) | 1317 (1294–1343) | 0.17× | 5/5 | 161 | 1289 | faster |
| Columnar vs clickhouse-driver | wide-insert | chconn-polars | driver-np | 224 (204–247) | 1330 (1325–1347) | 0.17× | 5/5 | 161 | 1325 | faster |
| Columnar vs clickhouse-connect | wide-insert | chconn-cols | connect-df | 778 (766–844) | 1317 (1294–1343) | 0.59× | 5/5 | 738 | 1289 | faster |
| Columnar vs clickhouse-driver | wide-insert | chconn-cols | driver-np | 778 (766–844) | 1330 (1325–1347) | 0.58× | 5/5 | 738 | 1325 | faster |
| Rows vs clickhouse-driver | select | chconn-rows | driver-rows | 986 (982–1017) | 4153 (4069–4225) | 0.24× | 5/5 | 1155 | 4247 | faster |
| Rows vs clickhouse-driver | select | chconn-rows-stream | driver-rows | 1047 (1042–1067) | 4153 (4069–4225) | 0.25× | 5/5 | 1216 | 4247 | faster |
| Rows vs clickhouse-driver | wide-select | chconn-rows | driver-rows | 743 (740–774) | 1457 (1397–1541) | 0.51× | 5/5 | 912 | 1585 | faster |
| Rows vs clickhouse-driver | wide-select | chconn-rows-stream | driver-rows | 726 (696–798) | 1457 (1397–1541) | 0.50× | 5/5 | 891 | 1585 | faster |
| Rows vs clickhouse-driver | insert | chconn-rows | driver-rows | 1422 (1416–1486) | 2097 (2051–2143) | 0.68× | 5/5 | 1521 | 2198 | faster |
| Rows vs clickhouse-driver | wide-insert | chconn-rows | driver-rows | 3261 (3245–3591) | 4697 (4678–4757) | 0.69× | 5/5 | 3339 | 4826 | faster |
| Rows vs clickhouse-connect | select | chconn-rows | connect-rows | 986 (982–1017) | 1410 (1374–1603) | 0.70× | 5/5 | 1155 | 1290 | faster |
| Rows vs clickhouse-connect | wide-select | chconn-rows | connect-rows | 743 (740–774) | 1302 (1298–1312) | 0.57× | 5/5 | 912 | 1194 | faster |
| Rows vs clickhouse-connect | insert | chconn-rows | connect-rows | 1422 (1416–1486) | 2073 (2023–3462) | 0.69× | 5/5 | 1521 | 2204 | faster |
| Rows vs clickhouse-connect | wide-insert | chconn-rows | connect-rows | 3261 (3245–3591) | 4085 (4062–4288) | 0.80× | 5/5 | 3339 | 4191 | faster |
| Raw HTTP ArrowStream | select | chconn-arrow | http-arrowstream-dict | 79 (76–91) | 84 (82–108) | 0.94× | 4/5 | 256 | 118 | faster |
| Raw HTTP ArrowStream | wide-select | chconn-arrow | http-arrowstream | 99 (95–104) | 145 (143–176) | 0.69× | 5/5 | 316 | 164 | faster |
| Raw HTTP ArrowStream | insert | chconn-arrow | http-arrowstream | 91 (89–158) | 1362 (826–1694) | 0.07× | 5/5 | 89 | 1195 | faster |
| Raw HTTP ArrowStream | wide-insert | chconn-arrow | http-arrowstream | 230 (223–257) | 1392 (1032–1877) | 0.17× | 5/5 | 168 | 1143 | faster |
| One-row latency (µs) | SELECT 1 | chconn-rows | driver-rows | 498 (496–504) | 592 (583–609) | 0.84× | 5/5 not slower | | | faster |

## One client core (cpu 2)

The same wheel, to see what the worker threads contribute. chconn's runtime gets one worker on the
same core as Python.

| Comparison | Workload | chconn | Best competitor mode | chconn ms (range) | Competitor ms (range) | Ratio | Rounds chconn faster | chconn client CPU ms | Competitor client CPU ms | chconn is |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Columnar vs clickhouse-connect | select | chconn-arrow | connect-arrow-dict | 135 (132–146) | 446 (426–505) | 0.30× | 5/5 | 133 | 137 | faster |
| Columnar vs clickhouse-driver | select | chconn-arrow | driver-np | 135 (132–146) | 2049 (1897–3279) | 0.07× | 5/5 | 133 | 2047 | faster |
| Columnar vs clickhouse-connect | select | chconn-df | connect-arrow-dict | 238 (205–278) | 446 (426–505) | 0.53× | 5/5 | 231 | 137 | faster |
| Columnar vs clickhouse-driver | select | chconn-df | driver-np | 238 (205–278) | 2049 (1897–3279) | 0.12× | 5/5 | 231 | 2047 | faster |
| Columnar vs clickhouse-connect | select | chconn-polars | connect-arrow-dict | 153 (150–165) | 446 (426–505) | 0.34× | 5/5 | 149 | 137 | faster |
| Columnar vs clickhouse-driver | select | chconn-polars | driver-np | 153 (150–165) | 2049 (1897–3279) | 0.07× | 5/5 | 149 | 2047 | faster |
| Columnar vs clickhouse-connect | wide-select | chconn-arrow | connect-arrow-dict | 172 (167–175) | 462 (413–529) | 0.37× | 5/5 | 165 | 135 | faster |
| Columnar vs clickhouse-driver | wide-select | chconn-arrow | driver-cols | 172 (167–175) | 1231 (1222–1249) | 0.14× | 5/5 | 165 | 1224 | faster |
| Columnar vs clickhouse-connect | wide-select | chconn-df | connect-arrow-dict | 243 (236–280) | 462 (413–529) | 0.53× | 5/5 | 235 | 135 | faster |
| Columnar vs clickhouse-driver | wide-select | chconn-df | driver-cols | 243 (236–280) | 1231 (1222–1249) | 0.20× | 5/5 | 235 | 1224 | faster |
| Columnar vs clickhouse-connect | wide-select | chconn-polars | connect-arrow-dict | 189 (186–191) | 462 (413–529) | 0.41× | 5/5 | 180 | 135 | faster |
| Columnar vs clickhouse-driver | wide-select | chconn-polars | driver-cols | 189 (186–191) | 1231 (1222–1249) | 0.15× | 5/5 | 180 | 1224 | faster |
| Columnar vs clickhouse-connect | insert | chconn-arrow | connect-df | 91 (88–92) | 847 (823–867) | 0.11× | 5/5 | 87 | 841 | faster |
| Columnar vs clickhouse-driver | insert | chconn-arrow | driver-np | 91 (88–92) | 630 (625–658) | 0.14× | 5/5 | 87 | 592 | faster |
| Columnar vs clickhouse-connect | insert | chconn-df | connect-df | 106 (105–108) | 847 (823–867) | 0.13× | 5/5 | 104 | 841 | faster |
| Columnar vs clickhouse-driver | insert | chconn-df | driver-np | 106 (105–108) | 630 (625–658) | 0.17× | 5/5 | 104 | 592 | faster |
| Columnar vs clickhouse-connect | insert | chconn-polars | connect-df | 90 (90–94) | 847 (823–867) | 0.11× | 5/5 | 88 | 841 | faster |
| Columnar vs clickhouse-driver | insert | chconn-polars | driver-np | 90 (90–94) | 630 (625–658) | 0.14× | 5/5 | 88 | 592 | faster |
| Columnar vs clickhouse-connect | insert | chconn-cols | connect-df | 360 (358–361) | 847 (823–867) | 0.43× | 5/5 | 358 | 841 | faster |
| Columnar vs clickhouse-driver | insert | chconn-cols | driver-np | 360 (358–361) | 630 (625–658) | 0.57× | 5/5 | 358 | 592 | faster |
| Columnar vs clickhouse-connect | wide-insert | chconn-arrow | connect-df | 239 (199–249) | 1365 (1300–1472) | 0.18× | 5/5 | 172 | 1315 | faster |
| Columnar vs clickhouse-driver | wide-insert | chconn-arrow | driver-np | 239 (199–249) | 1348 (1336–1456) | 0.18× | 5/5 | 172 | 1342 | faster |
| Columnar vs clickhouse-connect | wide-insert | chconn-df | connect-df | 227 (194–230) | 1365 (1300–1472) | 0.17× | 5/5 | 160 | 1315 | faster |
| Columnar vs clickhouse-driver | wide-insert | chconn-df | driver-np | 227 (194–230) | 1348 (1336–1456) | 0.17× | 5/5 | 160 | 1342 | faster |
| Columnar vs clickhouse-connect | wide-insert | chconn-polars | connect-df | 230 (215–243) | 1365 (1300–1472) | 0.17× | 5/5 | 161 | 1315 | faster |
| Columnar vs clickhouse-driver | wide-insert | chconn-polars | driver-np | 230 (215–243) | 1348 (1336–1456) | 0.17× | 5/5 | 161 | 1342 | faster |
| Columnar vs clickhouse-connect | wide-insert | chconn-cols | connect-df | 780 (767–812) | 1365 (1300–1472) | 0.57× | 5/5 | 747 | 1315 | faster |
| Columnar vs clickhouse-driver | wide-insert | chconn-cols | driver-np | 780 (767–812) | 1348 (1336–1456) | 0.58× | 5/5 | 747 | 1342 | faster |
| Rows vs clickhouse-driver | select | chconn-rows | driver-rows | 1002 (998–1022) | 4051 (3987–4230) | 0.25× | 5/5 | 1000 | 4045 | faster |
| Rows vs clickhouse-driver | select | chconn-rows-stream | driver-rows | 1078 (1063–1080) | 4051 (3987–4230) | 0.27× | 5/5 | 1077 | 4045 | faster |
| Rows vs clickhouse-driver | wide-select | chconn-rows | driver-rows | 775 (760–810) | 1436 (1380–1768) | 0.54× | 5/5 | 768 | 1428 | faster |
| Rows vs clickhouse-driver | wide-select | chconn-rows-stream | driver-rows | 806 (757–862) | 1436 (1380–1768) | 0.56× | 5/5 | 800 | 1428 | faster |
| Rows vs clickhouse-driver | insert | chconn-rows | driver-rows | 1400 (1393–1400) | 2107 (2066–2116) | 0.66× | 5/5 | 1397 | 2066 | faster |
| Rows vs clickhouse-driver | wide-insert | chconn-rows | driver-rows | 3334 (3205–3385) | 4991 (4682–7824) | 0.67× | 5/5 | 3309 | 4977 | faster |
| Rows vs clickhouse-connect | select | chconn-rows | connect-rows | 1002 (998–1022) | 1396 (1376–1442) | 0.72× | 5/5 | 1000 | 1149 | faster |
| Rows vs clickhouse-connect | wide-select | chconn-rows | connect-rows | 775 (760–810) | 1323 (1299–1352) | 0.59× | 5/5 | 768 | 1078 | faster |
| Rows vs clickhouse-connect | insert | chconn-rows | connect-rows | 1400 (1393–1400) | 2025 (2014–2044) | 0.69× | 5/5 | 1397 | 2018 | faster |
| Rows vs clickhouse-connect | wide-insert | chconn-rows | connect-rows | 3334 (3205–3385) | 4110 (4001–4649) | 0.81× | 5/5 | 3309 | 4082 | faster |
| Raw HTTP ArrowStream | select | chconn-arrow | http-arrowstream | 135 (132–146) | 83 (81–105) | 1.63× | 0/5 | 133 | 80 | slower |
| Raw HTTP ArrowStream | wide-select | chconn-arrow | http-arrowstream-dict | 172 (167–175) | 137 (136–139) | 1.25× | 0/5 | 165 | 125 | slower |
| Raw HTTP ArrowStream | insert | chconn-arrow | http-arrowstream | 91 (88–92) | 1079 (730–1499) | 0.08× | 5/5 | 87 | 911 | faster |
| Raw HTTP ArrowStream | wide-insert | chconn-arrow | http-arrowstream | 239 (199–249) | 1175 (995–1892) | 0.20× | 5/5 | 172 | 906 | faster |
| One-row latency (µs) | SELECT 1 | chconn-rows | driver-rows | 499 (495–507) | 597 (580–600) | 0.84× | 5/5 not slower | | | faster |

The only results that change sides are the selects against raw HTTP ArrowStream, which is faster than
`query_arrow` on both here.

## One-row latency

10,000 × `SELECT 1` per round on one reused connection (clickhouse-connect: one HTTP client),
after 20 untimed queries; 1 warm-up round, then 5 rounds, round-robin. Medians of the 5 round
medians, in µs:

| Client | cpus 0-3 | range | p99 (median round) | cpu 2 | range | p99 (median round) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chconn (`query`) | 498 | 496–504 | 658 | 499 | 495–507 | 1002 |
| clickhouse-driver (`execute`) | 592 | 583–609 | 1039 | 597 | 580–600 | 1073 |
| clickhouse-connect (`query`) | 1022 | 982–1095 | 1457 | 1031 | 996–1077 | 2405 |

## Notes

- **The machine was not idle** during the runs, so treat small gaps as noise. The load averages are in
  the per-run files.
- **Each configuration was run once** (5 timed rounds each).
- **Part of clickhouse-connect's select time is the server's.** The server spent 338 to 460 ms of
  CPU on each of its selects in the 4-cpu run, against 51 to 94 ms for raw HTTP ArrowStream and 61 to
  84 ms for chconn. clickhouse-connect sends `wait_end_of_query=1` with its queries, which makes the
  server buffer the whole result before it answers. In a separate check on the narrow select, adding
  that setting to a raw HTTP ArrowStream query raised its server CPU from 62 to 489 ms (median of 3).
  The benchmark leaves it on, as that is how the client works. Its fastest select mode, `connect-arrow-dict`,
  used less client CPU than chconn's `query_df` on both selects and less than chconn's `query_arrow`
  on the wide one.
- **Insert input.** Row inserts generate their 5,000,000 (or 100,000 × 200) input tuples inside
  the timed region. That generation, measured alone, took 1,081 ms and 2,711 ms in
  the 4-cpu run (1,080 and 2,955 ms in the one-core run): most of `chconn-rows`'s insert times, and a
  cost every `-rows` insert shares. Columnar inserts get their input built before the clock, since
  each client takes a different form.
- **ClickHouse 26.8 defaults to `async_insert = 1`**, with `wait_for_async_insert = 1`. Every
  client ran with that server default; its effect on these inserts was not measured.
- **Some clients were noisy.** Raw HTTP ArrowStream inserts ranged over 826–1,694 and
  1,032–1,877 ms in the 4-cpu run, and clickhouse-connect `insert_arrow` over 1,181–3,816 ms on the
  one-core wide-insert. clickhouse-driver `query_dataframe` and clickhouse-connect `query_df` had
  lower medians on one core than on four on the narrow select, with overlapping ranges. The causes
  were not investigated.
- **Return shapes are each client's defaults**, so clients do different amounts of work: chconn
  returns LowCardinality as an Arrow dictionary and DateTime as `timestamp[s, UTC]`; clickhouse-connect
  and raw HTTP Arrow return plain strings (dictionaries in the `-dict` variants) and DateTime as
  `uint32`; connect-df returns naive `datetime64`; driver-np returns LowCardinality as `category`.
- **Timing starts before the client is created**, so it includes connecting (and
  clickhouse-connect's setup queries). Peak RSS includes each client's imports.
- **Memory.** `query_arrow` peaks higher than raw HTTP ArrowStream on both selects: 253 against
  207 MiB, and 259 against 212 to 220 MiB (4-cpu run).
- **Not measured**: a second table with each client's own defaults (compression on);
  server CPU for inserts.
- Traffic goes over loopback through Docker's userland port proxy, not a real network.
