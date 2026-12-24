# Blood benchmark

These [Blood observations](../results/blood.json) and the [parent implementation](../results/python.json) come from independent private PostgreSQL 16 clusters with the same fixture and indexes. See the [benchmark design](../RESULTS.md), [build instructions](README.md) and [operating limits](../README.md). The machine was an Apple M4 Pro running arm64 macOS and Python 3.12.11. Chromium 160.0.8195.19 ran headless on loopback. The trial used synthetic data only.

The Blood 0.0.20 release build was 334,957 bytes. SHA-256 was `422ddd55c84649e9f1435c02a73f6d04e34bb12cf9027840a8ffaf666267cffc`. Loading the module and checking its ABI took **207.8 ms** in the measurement process. This happens once per process on first use and is **excluded** from the server and browser steady-state measurements. The two-worker tests also include lazy loading in each worker unless its warm-up has already loaded the module.

## What Blood changed

**The strongest case for Blood is frequent large history requests.** It saved a median of 10.83 ms per bulk history and 3.16 ms per 25,000-point history across the paired trials. A short history and a projected overview cost about 0.16 ms more each. For an installation primarily serving the browser, start with the parent implementation and compare both on an isolated copy before enabling the module.

For one worker, dividing the observed module load times by the median time saved per request gives about 20 to 24 bulk calls or 66 to 81 long-history calls to recover the initial cost. This estimate assumes sequential requests, stable savings and no other work using the module. Short requests can increase the break-even count.

Use the paired trials to judge the incremental gain from this PR. Python and Blood alternated on one server with the same connection pool. This includes the host-side preparation of inputs for Blood. The comparison excludes initial compilation and checks that every response has the same normalized content. Both implementations use the parent's indexes, HTTP compression and batched UI. The host switched from battery to AC power during the first full Blood run. The separate 50-pair browser test ran before the switch. Treat independent run-to-run differences as descriptive. They include changes in system load and scheduling.

The table combines two sets of 25 matched pairs. Positive savings mean faster responses with Blood. Each percentage compares one pair before taking the median. The HTTP workload used 16,312 runs. The separate Chromium workload used 510 runs with the same 625,000 chart inputs and no concurrent writer.

| Workload                       | Median time saved (ms) | Median reduction | Faster with Blood |
| ------------------------------ | ---------------------: | ---------------: | ----------------: |
| Experiment search              |                  +1.45 |           +33.6% |          50 of 50 |
| Run search                     |                  +1.13 |           +13.3% |          50 of 50 |
| Runs filtered by status        |                  +1.23 |           +14.1% |          49 of 50 |
| Runs sorted by validation loss |                  +1.19 |            +9.0% |          50 of 50 |
| Full run with 9,615 keys       |                  +0.94 |            +8.3% |          49 of 50 |
| Projected overview             |                  -0.16 |            -7.6% |           5 of 50 |
| History, 115 points            |                  -0.16 |           -17.1% |           3 of 50 |
| History, 25,000 points         |                  +3.16 |           +21.7% |          50 of 50 |
| Bulk history                   |                 +10.83 |           +40.5% |          50 of 50 |
| 10-run interval                |                  +3.65 |            +5.3% |          50 of 50 |
| Server chart batch, rows       |                 +13.29 |            +7.9% |          49 of 50 |
| Server chart batch, columns    |                  +8.19 |            +5.0% |          50 of 50 |
| Server step zoom               |                  +1.02 |            +7.1% |          50 of 50 |
| Browser chart request          |                  +6.70 |            +3.8% |          45 of 50 |
| Browser chart paint            |                  +7.75 |            +2.4% |          38 of 50 |
| Browser step zoom              |                  +0.05 |            +0.1% |          25 of 50 |

A faster HTTP response only accounts for part of a painted chart. The first same-server comparison with empty caches had a chart p95 of 351.6 ms with Python and 355.2 ms with Blood. Reversing the trial order gave 348.5 and 343.4 ms. A median improvement of 7.75 ms does not establish a consistent tail improvement. The Blood module took 207.8 and 254.6 ms to load in the two full runs.

With [identical chart traffic](#logging-with-the-same-chart-traffic), Blood had lower logging p95 in four of eight pairs of blocks. The median change in batch p95 was +0.54 ms. No consistent reduction in logging latency emerged.

In the separate two-worker browser trials with a concurrent SDK writer, the complete accelerated stack had chart p95 of 267.20 / 300.10 ms and logging p95 of 13.69 / 13.53 ms. The same package with accelerated reads disabled had 468.60 / 467.50 ms and 11.98 / 12.68 ms respectively. These last comparisons include the whole read path and cannot isolate the effect of Blood alone.

## Verification

The clean build passed 223 Python tests and 235 Jest tests. All seven native Blood tests passed in both guarded and release builds. The [recording tests](../../../tests/fast_mlflow/test_recorded.py) add one check of the committed observations and 37 cases that change one value at a time in memory. The checker rejected each altered record. Run `python -B -S -m dev.fast_mlflow.recorded --targets` to check the published results from the repository root without starting any services. Passing this check covers the main latency targets. The stricter `--all-views` also includes the misses on active and first views reported below.

## Server results

Milliseconds are from 25 measured HTTP calls after an initial call. The last column divides Python p95 by Blood p95. Values below 1 indicate slower requests with Blood. These ratios include SQL, encoding, compression and loopback transfer. The following two tables compare independent first runs. PostgreSQL and operating-system caches contribute to both implementations. In particular, the cost of checking verified snapshots can change substantially when the database visibility boundary changes. Use [the alternating comparison](#alternating-python-and-blood) for the incremental cost of each HTTP route.

### SQL reads

| Operation                      | Python p50 | Blood p50 | Python p95 | Blood p95 | p95 ratio |
| ------------------------------ | ---------: | --------: | ---------: | --------: | --------: |
| Experiments, limit 300         |       4.62 |      2.71 |       5.42 |      3.26 |     1.66x |
| Runs, limit 100                |       8.96 |      7.24 |       9.87 |      8.19 |     1.20x |
| Runs by status                 |       9.34 |      7.46 |      10.39 |      7.74 |     1.34x |
| Runs sorted by validation loss |      12.76 |     10.51 |      13.22 |     11.04 |     1.20x |
| Run with 9,615 keys            |      11.72 |      9.87 |      12.47 |     10.45 |     1.19x |
| Overview projection            |       2.15 |      2.17 |       2.67 |      2.68 |     1.00x |
| History, 115 points            |       0.90 |      1.02 |       1.23 |      1.22 |     1.01x |
| History, 25,000 points         |      14.68 |     10.62 |      15.19 |     10.95 |     1.39x |
| Bulk history, 25,000 total     |      26.77 |     14.75 |      27.99 |     15.07 |     1.86x |
| 10 runs, 2,500 samples each    |      43.86 |     38.78 |      46.46 |     39.99 |     1.16x |
| 5 charts across 5 runs         |       8.55 |      5.40 |       9.36 |      5.67 |     1.65x |

### Verified snapshots and active runs

| Operation                   | Python p50 | Blood p50 | Python p95 | Blood p95 | p95 ratio |
| --------------------------- | ---------: | --------: | ---------: | --------: | --------: |
| History, 115 points         |       3.94 |      2.48 |       4.61 |      3.29 |     1.40x |
| History, 25,000 points      |      15.75 |      7.49 |      33.31 |      7.92 |     4.20x |
| Bulk history, 25,000 total  |      24.08 |      9.91 |      28.28 |     10.66 |     2.65x |
| 10 runs, 2,500 samples each |      16.18 |      9.79 |      81.02 |     10.83 |     7.48x |
| 5 charts across 5 runs      |      15.10 |      7.95 |      85.87 |      8.59 |     9.99x |
| Active charts               |      86.15 |     80.50 |      96.89 |     84.83 |     1.14x |

The raw history checks require the same steps, timestamps, values and gaps. Normalized run, experiment, interval and chart responses also have to agree. The batch chart endpoint uses a flat JSON response here and parallel arrays in the browser.

## Alternating Python and Blood

A second comparison uses the same server, database and HTTP connection pool in one process. It warms each engine once per route, clears the in-process chart caches before every request, then alternates which engine goes first. SQL and OS caches remain warm. These chart timings include reading and sampling 625,000 source points on every request. The test checks the result digest on every pair and confirms which engine serialized the response. There is no concurrent writer during this comparison.

| Operation                             | Python p50 | Blood p50 | Python p95 | Blood p95 | p95 ratio |
| ------------------------------------- | ---------: | --------: | ---------: | --------: | --------: |
| Experiments, limit 300                |       4.18 |      2.75 |       4.40 |      3.01 |     1.46x |
| Runs, limit 100                       |       8.35 |      7.27 |       8.74 |      7.61 |     1.15x |
| Runs by status                        |       8.65 |      7.49 |       9.15 |      7.95 |     1.15x |
| Runs sorted by validation loss        |      11.73 |     10.63 |      12.97 |     10.95 |     1.18x |
| Run with 9,615 keys                   |      11.02 |     10.08 |      11.31 |     10.41 |     1.09x |
| Overview projection                   |       2.11 |      2.25 |       2.30 |      2.46 |     0.93x |
| History, 115 points                   |       0.89 |      1.02 |       1.02 |      1.43 |     0.71x |
| History, 25,000 points                |      14.05 |     10.94 |      14.45 |     11.68 |     1.24x |
| Bulk history, 25,000 total            |      26.02 |     15.19 |      26.46 |     15.93 |     1.66x |
| 10 runs, 2,500 samples each           |      65.69 |     61.98 |      67.29 |     64.74 |     1.04x |
| 5 charts across 5 runs                |     169.55 |    154.44 |     173.19 |    159.40 |     1.09x |
| 5 charts across 5 runs, column arrays |     162.57 |    154.44 |     165.07 |    158.77 |     1.04x |
| Raw step zoom, 33,620 points          |      14.22 |     13.11 |      14.54 |     13.62 |     1.07x |

## Browser results

Each navigation waits for five populated Plotly charts and two animation frames. The first chart starts with empty server chart caches and a warm database. The warm p95 excludes this first view. Timings are in milliseconds. Each later view changes the selected run combination.

| Chart view                                             | Python first | Blood first | Python p50 | Blood p50 | Python p95 | Blood p95 |
| ------------------------------------------------------ | -----------: | ----------: | ---------: | --------: | ---------: | --------: |
| Flags off                                              |        422.9 |       426.8 |      432.9 |     412.5 |      493.1 |     476.9 |
| Settled SQL                                            |        299.8 |       270.2 |      120.4 |     143.4 |      150.6 |     167.5 |
| Verified snapshots                                     |        204.8 |       210.4 |      132.5 |     142.9 |      186.5 |     172.6 |
| Verified snapshots, new context and empty chart caches |        326.4 |       246.8 |      273.4 |     256.1 |      326.3 |     282.7 |
| Running with a separate writer                         |        311.5 |       300.3 |      194.1 |     206.6 |      244.8 |     210.1 |
| Each plotted series updated                            |        258.9 |       253.8 |      197.3 |     184.6 |      222.3 |     221.6 |

### Zoom and fresh-page timings

| Operation                                                    | Python p50 | Blood p50 | Python p95 | Blood p95 | p95 ratio |
| ------------------------------------------------------------ | ---------: | --------: | ---------: | --------: | --------: |
| Zoom, settled sql                                            |      65.20 |    130.30 |      81.50 |    131.90 |     0.62x |
| Zoom, verified snapshots                                     |      81.00 |    130.60 |      81.80 |    132.90 |     0.62x |
| Zoom, verified snapshots, new context and empty chart caches |      81.40 |     81.50 |      97.80 |     82.30 |     1.19x |
| Zoom, running with a separate writer                         |      65.20 |    130.90 |      81.20 |    132.20 |     0.61x |
| Zoom, each plotted series updated                            |      81.20 |     81.30 |      82.10 |     81.90 |     1.00x |
| Run overview                                                 |     353.70 |    346.70 |     434.00 |    366.20 |     1.19x |
| System metrics                                               |     488.20 |    468.50 |     577.30 |    527.80 |     1.09x |

The Blood run met the 300 ms p95 target for all five accelerated scenarios in the table. The first active view with a separate writer took 300.3 ms and missed the stricter first-view target. The replay met both limits in the main benchmark. See the [separate empty-cache browser comparison](#same-server-browser-comparison) and [installed-worker trials](#installed-ui-with-concurrent-logging) for other conditions.

The test compares every plotted step, timestamp and value with the API response and checks each measurement against the generator. All selected-point digests in all accelerated views matched the Python run. Raw zoom returned 6,724 steps per run for the first selection. System metrics fetches the previously excluded keys and paints a known label. The browser does not render all off-screen telemetry plots in this measurement.

## Logging under load

The SDK and write handlers are unchanged. Each fixed-rate test below uses two Gunicorn workers and offers two chart groups and twenty ten-point batches per second. Gthread uses eight threads per worker. Time to acknowledgment includes scheduling delay. Values in the last column were checked with acceleration off after stopping the workers.

| Worker, implementation           | Write p95 (ms) | Scheduled to acknowledgment p95 (ms) | Charts p95 (ms) | Values checked |
| -------------------------------- | -------------: | -----------------------------------: | --------------: | -------------: |
| Sync, Flags off in parent run    |         159.75 |                               164.76 |          276.11 |          2,500 |
| Sync, Python                     |          19.44 |                                24.33 |          118.44 |          2,500 |
| Sync, Flags off in Blood run     |         153.61 |                               156.65 |          263.19 |          2,500 |
| Sync, Blood                      |          11.88 |                                16.63 |          107.45 |          2,500 |
| Gthread, Flags off in parent run |         162.93 |                               190.39 |          263.32 |          2,500 |
| Gthread, Python                  |          18.57 |                                23.26 |          122.10 |          2,500 |
| Gthread, Flags off in Blood run  |          60.44 |                                65.51 |          189.34 |          2,500 |
| Gthread, Blood                   |          16.22 |                                21.03 |          118.71 |          2,500 |

The empty-cache Flask test clears settled SQL samples and active prefixes before every chart group. It offers the same fixed read and write schedule.

| Mode   | SDK p95 (ms) | Scheduled to acknowledgment p95 (ms) | Chart p95 (ms) | Values checked |
| ------ | -----------: | -----------------------------------: | -------------: | -------------: |
| Python |        16.84 |                                21.43 |         213.53 |          2,500 |
| Blood  |         8.38 |                                13.32 |         186.19 |          2,500 |

In the separate Flask stress test, a reader starts another group as soon as the previous group finishes. Faster readers can submit more work, so the load varies. Each row verifies 1,000 values at idle and another 1,000 under chart traffic.

| Mode              | Idle p95 (ms) | Busy p95 (ms) | Completed chart groups |
| ----------------- | ------------: | ------------: | ---------------------: |
| SQL, Python       |          3.22 |          4.36 |                      4 |
| SQL, Blood        |          3.11 |          3.98 |                      4 |
| Snapshots, Python |          6.80 |         12.86 |                      6 |
| Snapshots, Blood  |          3.44 |          4.28 |                      4 |

A continuous writer added 210 points during the Blood active test. A further 1,170 updates changed every plotted series before each view. All writes were read back, including every timestamp and value. The tests cannot guarantee zero overhead under a different workload.

## Logging with the same chart traffic

The [first schedule](../results/blood-writes.json) and [reverse schedule](../results/blood-writes-replay.json) compare the separately installed parent and Blood wheels, both with accelerated reads. Each package had two Gunicorn workers with eight threads each on its own loopback port. Both used the same private database during a schedule. The fixture started with 510 runs, including the same 625,000 input points on the active chart curves. The mirror was off.

Each schedule had four adjacent pairs of blocks. The first schedule started with Python, Blood, Blood and Python respectively in those pairs. The replay used the opposite order and a new database. Only one package received traffic in each block. One warm-up chart preceded 25 measured chart requests at two per second and 250 SDK log batches at twenty per second on a separate run. Each batch contained ten points. The workers stayed alive across blocks and could reuse chart prefixes after checking them. The chart column measures HTTP, excluding browser time. The table pools observations within each schedule before computing percentiles.

| Schedule | Package | Log p50 (ms) | Log p95 (ms) | Log p99 (ms) | Scheduled to ack p95 (ms) | Chart p95 (ms) |
| -------- | ------- | -----------: | -----------: | -----------: | ------------------------: | -------------: |
| First    | Python  |         6.39 |        18.06 |        20.65 |                     22.69 |         114.33 |
| First    | Blood   |         6.42 |        17.32 |        19.53 |                     21.64 |         112.30 |
| Reverse  | Python  |         6.77 |        18.68 |        22.09 |                     23.51 |         117.18 |
| Reverse  | Blood   |         7.16 |        19.57 |        22.22 |                     24.52 |         113.61 |

**There was no consistent logging benefit.** Across eight pairs of blocks, Blood had lower SDK batch p95 in four pairs. The median change was +0.54 ms, ranging from -5.11 to +6.24 ms. For chart HTTP requests, Blood had lower p95 in five pairs. The median change was -0.85 ms, ranging from -5.62 to +2.64 ms.

Each chart response, including the warm-up in every block, had to match the full benchmark's normalized digest. Worker exit counters confirmed 104 Blood renders per schedule and no recorded fallback. The parent workers had no Blood module. After all workers stopped, the original read path verified every step, timestamp and value of 40,000 logged measurements. This test measures contention with a particular read schedule. Tail latency can vary even at the same offered rate.

### Block p95 values

| Schedule | Block | Package | Log batch (ms) | Scheduled to ack (ms) | Chart (ms) |
| -------- | ----: | ------- | -------------: | --------------------: | ---------: |
| First    |     1 | Python  |          17.56 |                 21.74 |     114.74 |
| First    |     2 | Blood   |          17.36 |                 20.86 |     113.53 |
| First    |     3 | Blood   |          16.59 |                 20.77 |     111.69 |
| First    |     4 | Python  |          10.34 |                 14.94 |     109.05 |
| First    |     5 | Blood   |          14.10 |                 18.95 |     108.30 |
| First    |     6 | Python  |          19.20 |                 24.27 |     113.91 |
| First    |     7 | Python  |          18.77 |                 23.83 |     111.00 |
| First    |     8 | Blood   |          18.61 |                 23.63 |     112.84 |
| Reverse  |     1 | Blood   |          18.85 |                 23.99 |     118.14 |
| Reverse  |     2 | Python  |          18.86 |                 23.66 |     118.62 |
| Reverse  |     3 | Python  |          18.71 |                 23.88 |     115.10 |
| Reverse  |     4 | Blood   |          19.79 |                 24.61 |     111.08 |
| Reverse  |     5 | Python  |          18.00 |                 23.05 |     117.18 |
| Reverse  |     6 | Blood   |          19.75 |                 24.81 |     118.86 |
| Reverse  |     7 | Blood   |          20.16 |                 24.69 |     110.78 |
| Reverse  |     8 | Python  |          18.39 |                 22.93 |     116.21 |

## Offline work and compatibility

| Operation                       | Python seconds | Blood seconds |
| ------------------------------- | -------------: | ------------: |
| Export metric generations       |          3.383 |         2.728 |
| Independent metric verification |          2.687 |         2.375 |
| Export artifact copies          |          0.126 |         0.038 |

The two implementations produced byte-identical copies of all 20 Parquet files. The verifier checked 1,259,724 original rows and their sampled levels. All nine expanded files matched their sources byte for byte. Eight identical arrays and one high-entropy file produced two compressed objects. This workload favors whole-file deduplication. Pre-hashing can add overhead on unique inputs. All original rows and files remain in place. The optional indexes and copies cost additional space.

### Module coverage

These are completed calls in the main benchmark process. They exclude independent Gunicorn workers. The check requires a successful call to every operation and rejects failure or oversize counts. Busy workers can use Python if no invocation slot is available.

| Operation       | Count |
| --------------- | ----: |
| `catalog`       |   821 |
| `chronological` |   104 |
| `gather`        | 3,003 |
| `objects`       |     1 |
| `page`          |   480 |
| `render`        |   840 |
| `select`        |   250 |

Both implementations retain the same SQL authorization and workspace checks, training SDK, React UI and storage adapters. A WebAssembly module is selected locally by path and digest. Unsetting both variables on an isolated test server restores the parent implementation. The full server's schema restriction for MLflow 3.1.0 applies to both versions. No rollout or database upgrade is part of these measurements on any existing installation.

## Second run

A [second set of observations](../results/blood-replay.json) came from a fresh database and the same workload. The comparison checks the original fixture, normalized response digests, every accelerated chart selection and step, wall-clock and elapsed-time zoom, the 20 Parquet files and the nine expanded artifacts. Both runs passed those comparisons. The two builds also matched byte for byte, including the wheel and all packaged UI files. Use `--against` and `--same-build` for this stricter comparison. The table keeps timing results separate. Elapsed times and process-local call counts are not required to match.

| Operation                                       | Clean build p95 (ms) | Second run p95 (ms) |
| ----------------------------------------------- | -------------------: | ------------------: |
| Experiments                                     |                 3.26 |                3.30 |
| Runs                                            |                 8.19 |                7.99 |
| Filtered runs                                   |                 7.74 |                8.46 |
| Sorted runs                                     |                11.04 |               13.73 |
| Full run                                        |                10.45 |               10.68 |
| 115 points                                      |                 1.22 |                1.19 |
| 25,000 points                                   |                10.95 |               11.74 |
| 10 runs, 2,500 samples each                     |                39.99 |               42.66 |
| 25,000 points from verified copies              |                 7.92 |                8.76 |
| 3.1.0 in a fresh browser context                |              5713.80 |             5911.60 |
| Verified snapshots in a fresh browser context   |               282.70 |              268.00 |
| Charts with flags off                           |               476.90 |              478.10 |
| Settled SQL charts                              |               167.50 |              142.80 |
| Verified snapshot charts                        |               172.60 |              139.60 |
| Running charts                                  |               210.10 |              215.50 |
| Changing curves                                 |               221.60 |              202.50 |
| Raw zoom on the snapshot server                 |               132.90 |               65.90 |
| Run overview                                    |               366.20 |              358.70 |
| System metrics                                  |               527.80 |              543.50 |
| Empty chart caches, flags off, log batch        |               163.66 |              169.22 |
| Empty chart caches, SQL, log batch              |                 8.38 |               18.73 |
| Two synchronous workers, flags off, log batch   |               153.61 |              159.24 |
| Two synchronous workers, SQL, log batch         |                11.88 |               19.52 |
| Two gthread workers, flags off, log batch       |                60.44 |              161.97 |
| Two gthread workers, SQL, log batch             |                16.22 |               18.62 |
| Gthread, flags off, scheduled to acknowledgment |                65.51 |              191.43 |
| Gthread, SQL, scheduled to acknowledgment       |                21.03 |               23.37 |
| Gthread, flags off, chart group                 |               189.34 |              254.09 |
| Gthread, SQL, chart group                       |               118.71 |              112.19 |
| Paired Python, runs                             |                 8.74 |                9.30 |
| Paired Blood, runs                              |                 7.61 |                8.19 |
| Paired Python, 25,000 points                    |                14.45 |               16.71 |
| Paired Blood, 25,000 points                     |                11.68 |               13.21 |
| Paired Python, bulk history                     |                26.46 |               30.30 |
| Paired Blood, bulk history                      |                15.93 |               18.97 |
| Paired Python, sampled interval                 |                67.29 |               71.59 |
| Paired Blood, sampled interval                  |                64.74 |               67.73 |
| Paired Python, chart batch                      |               173.19 |              174.81 |
| Paired Blood, chart batch                       |               159.40 |              160.34 |
| Paired Python, chart columns                    |               165.07 |              168.28 |
| Paired Blood, chart columns                     |               158.77 |              160.61 |
| Paired Python, raw step zoom                    |                14.54 |               15.66 |
| Paired Blood, raw step zoom                     |                13.62 |               14.28 |

The threaded test recorded changes of -44.22 and -143.35 ms in batch p95 relative to the flags-off control on each run. Request scheduling across just two workers can affect tail latency. Do not treat either result as a guaranteed change to logging latency.

Second-run first chart times were 273.5 ms for settled SQL, 196.2 ms for verified snapshots, 273.7 ms for running charts, 243.7 ms for changing curves, 244.6 ms for fresh snapshot contexts.

### Where fresh-view time went

The following rows split the actual chart view at the p95 rank into its three parts. The request time includes server work and transfer. The browser does the rest, including route changes, processing and rendering. Values use resource timing and can differ slightly from the total due to rounding.

| Test   | Before request (ms) | Request (ms) | After response (ms) | Total (ms) | Views at least 300 ms |
| ------ | ------------------: | -----------: | ------------------: | ---------: | --------------------: |
| First  |                48.5 |         97.0 |               137.2 |      282.7 |               0 of 25 |
| Replay |                63.1 |         96.9 |               108.0 |      268.0 |               0 of 25 |

These views start from the runs table in fresh contexts with empty server chart caches. This is a separate workload from revisiting charts in one tab. It includes the cost of checking verified snapshots and displaying all 25 curves.

## Concurrent artifact uploads

[All upload observations](../results/blood-uploads.json) come from a separate run of the installed wheel on a private PostgreSQL database. The test keeps accelerated reads enabled and varies the optional local mirror. The order is reversed for the second pair. Two Gunicorn workers each have eight threads. After a warm-up, an SDK client offers 20 ten-point log batches per second. A second client offers five uploads per second and downloads each file immediately through the tracking proxy. Every other upload is the same 8,388,736-byte NumPy array. Interleaved uploads each contain 1,048,576 distinct pseudorandom bytes.

| Trial    | Mirror | Batch p50 (ms) | Batch p95 (ms) | Scheduled to ack p95 (ms) | Array upload p95 (ms) | Unique upload p95 (ms) | Array download p95 (ms) | Unique download p95 (ms) |
| -------- | ------ | -------------: | -------------: | ------------------------: | --------------------: | ---------------------: | ----------------------: | -----------------------: |
| 1        | Off    |           7.52 |          15.58 |                     20.15 |                 21.06 |                  10.52 |                   25.81 |                    26.39 |
| 2        | On     |           9.24 |          17.15 |                     21.80 |                 25.88 |                  14.48 |                   26.28 |                    28.84 |
| 3        | On     |           8.95 |          19.03 |                     24.08 |                 23.00 |                  15.15 |                   24.93 |                    25.96 |
| 4        | Off    |           8.60 |          19.29 |                     24.37 |                 22.17 |                  14.08 |                   21.72 |                    31.11 |
| Replay 1 | Off    |           9.10 |          19.10 |                     24.09 |                 24.52 |                  15.73 |                   22.30 |                    26.34 |
| Replay 2 | On     |           8.96 |          19.25 |                     23.62 |                 28.68 |                  14.24 |                   23.47 |                    28.51 |
| Replay 3 | On     |           9.87 |          18.05 |                     22.38 |                 25.84 |                  13.71 |                   24.89 |                    34.45 |
| Replay 4 | Off    |          10.53 |          17.91 |                     22.93 |                 22.48 |                  13.03 |                   25.46 |                    28.61 |

Enabling the mirror changed p95 batch latency by +1.57 ms and -0.26 ms in the two pairs. The [independent replay](../results/blood-uploads-replay.json) measured +0.15 ms and +0.14 ms. The changes in p95 array upload latency across the four pairs ranged from +0.82 to +4.83 ms. These are individual observations on a local disk. Mirroring consumes CPU and I/O and shares resources with logging.

After each shutdown the ordinary reader recovered all 2,010 measurements including warm-up. All 51 files per run were checked. With the mirror enabled, the 51 references resolved to 27 compressed objects. Every unique file, each repeated array and the warm-up object matched the original bytes. Every compressed object had the same SHA-256 digest across all enabled trials of both implementations.

## Installed UI with concurrent logging

In the [first test](../results/blood-installed-ui.json) the installed wheel served the comparison with acceleration off, then on. The [replay](../results/blood-installed-ui-replay.json) reversed that order. Both used two Gunicorn workers with eight threads each. Chromium used a fresh browser context for each of the 26 views per mode. The server could retain caches between views. The 510-run fixture has fewer unrelated rows than the main workload. It gives each chart the same five runs with 25,000 points per curve. All displayed runs were marked `RUNNING`. A separate SDK writer offered twenty ten-point batches per second on another run during browser activity.

| Test   | Mode | First view (ms) | Chart p50 (ms) | Chart p95 (ms) | Zoom p95 (ms) | Batch p95 (ms) | Scheduled to ack p95 (ms) | Values verified |
| ------ | ---- | --------------: | -------------: | -------------: | ------------: | -------------: | ------------------------: | --------------: |
| First  | Off  |           596.5 |          420.4 |          468.6 |          98.3 |          11.98 |                     16.04 |           6,260 |
| First  | On   |           334.0 |          241.2 |          267.2 |          82.5 |          13.69 |                     19.43 |           5,780 |
| Replay | On   |           556.8 |          244.9 |          300.1 |          82.4 |          13.53 |                     18.19 |           5,850 |
| Replay | Off  |           468.9 |          422.1 |          467.5 |          98.9 |          12.68 |                     16.01 |           6,130 |

Acceleration increased the SDK batch p95 by 1.71 and 0.85 ms. The second accelerated chart p95 missed 300 ms by 0.1 ms. The first view exceeded 300 ms in both trials with acceleration enabled. The client and the workers ran in separate processes. The writer remained active from before browser startup through browser shutdown, so observation counts differ across trials. Each accelerated trace selection and every raw zoom had to match the fresh-context measurements in the main report. The ordinary reader checked all values, timestamps and steps after both servers exited. The chart p95 uses the 25 selections after the first view. All trials kept the original artifact layout and disabled the optional mirror.

## Same-server browser comparison

These additional tests isolate the change in the Blood PR. One process served both implementations on the same connection pool. A fresh Chromium context loaded the table, navigated to the charts and performed a real drag zoom. Both engines saw the same 26 selections of five runs. The first pair was for warm-up. The [first run](../results/blood-views.json) alternated the order of the engines for each selection. A [second run](../results/blood-views-replay.json) reversed that order. The server cleared all chart caches before **every** view. The database and OS caches remained warm.

The test used 510 runs, including the same 625,000 chart inputs as the full fixture. The displayed runs were marked `RUNNING`. There was no writer during this comparison. The script checked the module call counters for all 25 curves, both responses and the absence of Blood calls while the Python engine was selected. Both engines displayed the same sampled points and the same raw coordinates on zoom as the main benchmark.

All times are in milliseconds. "Saved per pair" is the median of Python time minus Blood time for each of the 25 selections. A negative value means adding Blood took longer. Wins count pairs in which Blood returned sooner. Network time covers the chart request through the last response byte. The full view also includes browser work and two paint frames.

| Measurement           | Python p50 | Blood p50 | Python p95 | Blood p95 | Saved per pair | Blood wins of 25 |
| --------------------- | ---------: | --------: | ---------: | --------: | -------------: | ---------------: |
| First, chart view     |     337.30 |    333.30 |     351.60 |    355.20 |          +4.50 |               17 |
| First, chart network  |     179.60 |    174.10 |     184.70 |    182.50 |          +5.70 |               21 |
| First, raw zoom       |      81.70 |     81.50 |      82.60 |     81.90 |          +0.20 |               14 |
| Replay, chart view    |     329.50 |    320.20 |     348.50 |    343.40 |          +9.50 |               21 |
| Replay, chart network |     178.10 |    169.60 |     183.80 |    175.30 |          +7.40 |               24 |
| Replay, raw zoom      |      81.60 |     81.70 |      82.40 |     82.70 |          +0.00 |               11 |

Across both orders, Blood painted the five charts sooner in **38 of 50 pairs**. The median time saved was **7.75 ms**. The median percentage reduction was **2.4%**. Zoom differed by just 0.05 ms per pair at the median. The p95 chart result changed direction between the two runs.

The additional test also ran the same alternating HTTP comparison before opening Chromium. This smaller database helps separate per-request overhead from the effects of the number of unrelated rows. Both recordings kept the usual HTTP alternation order. The browser comparison above is the one that reversed the order on replay.

| HTTP request             | Python p50 | Blood p50 | Python p95 | Blood p95 | Saved per pair | Blood wins of 25 |
| ------------------------ | ---------: | --------: | ---------: | --------: | -------------: | ---------------: |
| First, 115 points        |       0.86 |      0.99 |       1.01 |      1.13 |          -0.12 |                0 |
| Replay, 115 points       |       0.90 |      1.05 |       0.99 |      1.14 |          -0.13 |                0 |
| First, 25,000 points     |      14.13 |     10.93 |      14.43 |     11.23 |          +3.18 |               25 |
| Replay, 25,000 points    |      14.68 |     11.53 |      16.52 |     12.97 |          +3.13 |               25 |
| First, Bulk history      |      26.05 |     15.24 |      27.73 |     16.19 |         +10.82 |               25 |
| Replay, Bulk history     |      27.58 |     16.73 |      29.02 |     17.66 |         +10.89 |               25 |
| First, Sampled interval  |      64.72 |     62.40 |      66.13 |     63.89 |          +2.40 |               24 |
| Replay, Sampled interval |      68.07 |     66.06 |      71.54 |     68.56 |          +2.41 |               25 |
| First, 9,615 keys        |      10.86 |      9.37 |      11.10 |      9.57 |          +1.56 |               25 |
| Replay, 9,615 keys       |      11.70 |     10.14 |      12.85 |     10.92 |          +1.56 |               25 |
| First, Chart columns     |     160.52 |    152.82 |     163.78 |    155.37 |          +7.96 |               25 |
| Replay, Chart columns    |     165.23 |    158.00 |     170.65 |    162.35 |          +8.48 |               25 |
| First, Raw step zoom     |      14.31 |     13.44 |      14.98 |     13.80 |          +0.86 |               25 |
| Replay, Raw step zoom    |      14.68 |     13.56 |      15.26 |     14.01 |          +1.13 |               25 |

Both implementations use the parent's packed record blocks for exact zoom. Earlier exploratory zoom measurements predated that optimization in Python. Use these comparisons to assess the incremental effect of the Blood path, including its host adapters. This test measures one local browser, one server process and one dataset. It provides no production latency guarantee.
