# Fast MLflow benchmark

This is a local synthetic benchmark. The [raw observations](results/python.json) include every timed sample, sizes, software versions and SHA-256 digests. Follow the [reproduction instructions](README.md#reproduce-the-checks) to rerun it. No data or timing in this report comes from an existing MLflow installation.

## What changed for a user

- Opening five charts across five runs in a fresh browser context fell from 6.28 to 0.33 seconds p95 on the first run, and from 6.00 to 0.26 seconds on replay. Repeated SQL views took 151 and 148 ms p95. The first fresh-context run missed the 300 ms target.
- For the same updated UI with acceleration off and on, the first overview comparison took 2.42 seconds and 434 ms p95. Opening System metrics took 400 and 577 ms. Deferring the complete fetch shifts some of that cost to the tab.
- The [installed-server test](#installed-ui-with-concurrent-logging) improved chart p95 in both orders. It also measured 1.86 and 2.97 ms **higher** p95 SDK batch latency during browser activity. The ordinary reader recovered all 24,500 measurements across the two runs after the workers exited.
- Preserving every original row and file means **more disk use**. The indexes and copies added roughly 855 MiB in this fixture.

Run `python -B -S -m dev.fast_mlflow.recorded --targets` at the repository root to verify the committed results offline. A successful check confirms the API and repeated-view targets. It does not imply a guarantee for first views or active runs.

## Conditions

The test used Apple M4 Pro, arm64 macOS, Python 3.12.11, PostgreSQL 16.16 on a private Unix socket, Node 24.14.1 and Chromium 160.0.8195.19 in headless mode. The server used the real MLflow Flask handlers in a threaded Werkzeug process on loopback. Browser requests to other origins were blocked. No external authentication plugin was loaded.

The tested wheel contained 32,359,482 bytes. Its SHA-256 was `ff0f5c5566efe36131797e73dab117bb855caed73f2c03b2e62b0a838c1570d5`. The test checked all 1,667 packaged UI files against the production build served to Chromium. Their combined digest was `24856b910c7d39c3c9c3a44b974503c4448ec6f0e97663bb9bcd16562378a99a`. The report records hashes of the pinned dependency files.

The [complete table comparison](results/tables.json) streamed every original column of every seeded row in primary-key order. The SHA-256 digests of the seven PostgreSQL binary streams matched before and after the index operations and on the upgraded copy. This check covers raw data, including all 7,933,800 metric rows. It excludes new schema fields, physical page layouts and indexes.

The fixture starts at the MLflow 3.1.0 schema. It adds the indexes and migrates an independent template clone for the server comparisons. It contains 280 experiments, 16,312 runs, 7,933,800 history points, 1,401,888 latest values, 1,174,092 params and 335,704 tags. The 25 plotted curves have 25,000 points each. These working sets and local filesystem caches do not model hundreds of millions of production rows, a cold disk, network latency or replica lag.

Two controls separate the end-to-end change from the effect of the feature flag. The published MLflow 3.1.0 package serves its own UI and uses the original 3.1.0 schema before either index build. The flags-off baseline uses the fork's ordinary reads on the upgraded clone with both indexes. It shares the production UI build, including code splitting, with the accelerated measurements. The original, unchanged fork is a separate rollback test. Measurements on other machines or deployments may differ.

## Server

Milliseconds use the nearest-rank p95 of 25 measured requests after one initial call. HTTP timings include reading the response bytes and exclude client-side decoding and validation. The SQL column uses accelerated reads without Parquet. The snapshots column enables verified Parquet on the same clone. Empty cells indicate that a measurement was not repeated for that case.

| Operation                      | 3.1.0 p95 | Flags off p95 | SQL p95 | Snapshots p95 | 3.1.0 / SQL | Flags off / SQL | SQL wire bytes |
| ------------------------------ | --------: | ------------: | ------: | ------------: | ----------: | --------------: | -------------: |
| Experiments, limit 300         |     37.78 |          9.00 |    5.42 |               |       6.96x |           1.66x |          2,149 |
| Runs, limit 100                |    135.70 |        125.27 |    9.87 |               |      13.75x |          12.69x |          8,995 |
| Runs by status                 |    130.91 |        125.82 |   10.39 |               |      12.60x |          12.11x |          8,995 |
| Runs sorted by validation loss |    137.57 |        128.97 |   13.22 |               |      10.40x |           9.75x |         10,318 |
| Run with 9,615 keys            |    188.68 |        146.21 |   12.47 |               |      15.13x |          11.73x |        118,920 |
| Overview projection            |           |        152.30 |    2.67 |               |             |          56.93x |            585 |
| History, 115 points            |     17.63 |          1.99 |    1.23 |          4.61 |      14.37x |           1.62x |          1,058 |
| History, 25,000 points         |    413.02 |        333.92 |   15.19 |         33.31 |      27.18x |          21.98x |        346,539 |
| Bulk history, 25,000 total     |    251.44 |        252.28 |   27.99 |         28.28 |       8.98x |           9.01x |        350,417 |
| 10 runs, 2,500 samples each    |   2907.70 |        308.23 |   46.46 |         81.02 |      62.58x |           6.63x |        370,027 |
| 5 charts across 5 runs         |           |        264.07 |    9.36 |         85.87 |             |          28.21x |        221,236 |

Search, full run, raw history, bulk and interval responses must match the flags-off baseline after sorting unordered collections. The 3.1.0 search comparison also removes the new default workspace and empty run outputs. Its interval endpoint returns 25,010 points for a request of 2,500 per run. The current upstream sampler returns 25,000. The benchmark checks each sampled point against the source signal. The full run and unsampled histories match 3.1.0. The comparison sorts only the 3.1.0 single-history results because its query has no order clause. It retains all duplicates. The other metric comparisons are order-sensitive. The overview intentionally omits system keys, reducing the response from 1,832,948 bytes to 585. The chart comparison replaces five parallel interval requests with a single multi-metric POST. Its LTTB samples must match across SQL, running, and snapshot paths. The old interval route still uses its own sampling rule.

Each additional server call to the same API can benefit from caches. For example, the first SQL chart request took 178.3 ms. In the separate test with active runs, the server chart p95 was 96.9 ms after checking signatures. Chart timings in this table use the flat API response. The browser requests the compact column format.

The independent 115-point SQL probe on the original schema took 16.196 ms p95 before the indexes and 0.266 ms afterwards. The two concurrent builds took 16.5 seconds in total on the disposable cluster. These numbers include neither a production I/O load nor a full-size index build.

## Browser

The paired trial below starts with a new browser context for each five-run selection. The published 3.1.0 client retains individual runs in its cache across selections. Isolating each trial makes both clients fetch all 25 curves. They use the same filter and 1,500 × 1,650 viewport. Each new chart uses one request and paints 1,000 points per trace. The 3.1.0 client uses five requests and paints 321 points per trace. The zoom shows 6,724 original points per trace on the new server and 134 samples on 3.1.0. Each Plotly coordinate is verified after timing.

| Fresh context      | First chart (ms) | Chart p50 (ms) | Chart p95 (ms) | Zoom p95 (ms) |
| ------------------ | ---------------: | -------------: | -------------: | ------------: |
| Stock 3.1.0        |           5439.8 |         5966.0 |         6279.8 |        1347.9 |
| Verified snapshots |            326.4 |          273.4 |          326.3 |          97.8 |

Fresh-context chart p95 improved by a factor of 19.2. This combines the new indexes, the version change and the implementation. The benchmark clears server chart caches before every paired snapshot view. PostgreSQL buffers and the OS page cache can stay warm.

The second table uses a 1,500 × 1,200 viewport and keeps the browser context between selections for each workload. The chart test opens a table with five matching runs. Timing starts at navigation to the chart view and ends after the populated Plotly charts have had two animation frames to paint. Each trial uses a distinct combination of five of the nine eligible comparison runs. The first chart starts with empty server chart caches and a warm PostgreSQL buffer pool. The p95 excludes this first view. Warm views can reuse individual series from overlapping selections.

| Workload                       | First chart (ms) | Chart p50 (ms) | Chart p95 (ms) | Zoom p95 (ms) |
| ------------------------------ | ---------------: | -------------: | -------------: | ------------: |
| Flags off                      |            422.9 |          432.9 |          493.1 |          98.2 |
| Settled SQL                    |            299.8 |          120.4 |          150.6 |          81.5 |
| Verified snapshots             |            204.8 |          132.5 |          186.5 |          81.8 |
| Running with a separate writer |            311.5 |          194.1 |          244.8 |          81.2 |
| Every plotted curve updated    |            258.9 |          197.3 |          222.3 |          82.1 |

The fresh snapshot contexts missed the 300 ms p95 target. The **first chart also exceeded 300 ms** in a fresh context and with a separate writer. Use `--all-views` for the strict check.

The browser requests exactly one history batch per accelerated view. It compares all 25,000 steps, timestamps and values in Plotly to the response and checks each point against the signal used to seed PostgreSQL. It repeats these checks on zoom. The first snapshot chart body was 117,262 compressed bytes (954,187 decoded). The baseline chose 320 samples per trace and rendered 50 traces including original overlays. The accelerated path avoids duplicating the original line at zero smoothing. Zoom comparisons require extra care. The baseline uses interval samples on zoom. Accelerated zoom displays all original points, including 6,724 steps per run in the first drag selection.

A separate test zoomed twice on the same plot. The second drag requested and painted 8,785 original points in 81.0 ms. Two additional drag tests used the chart settings to change the horizontal axis. Wall-clock zoom painted 32,825 original points in 131.5 ms. Elapsed-time zoom painted 32,825 points in 131.1 ms. Each is a single functional test, outside the p95 trials.

| Fresh-page operation   | Baseline p95 (ms) | Accelerated p95 (ms) |
| ---------------------- | ----------------: | -------------------: |
| Run overview           |            2416.5 |                434.0 |
| Opening System metrics |             399.9 |                577.3 |

System metrics includes the cost of the deferred full-run read. The page test checks that no system keys reach the overview, all 9,615 keys arrive after opening the tab and a known device label paints. It does not time the rendering of every off-screen telemetry chart.

Main JS and CSS together were 3,945,468 bytes uncompressed, 819,106 with Brotli, 925,047 with gzip and 845,934 with Zstandard. The 950,000 byte limit covers only these two main files. All script and stylesheet transfers through the initial overview measurement, including split chunks, totaled 6,001,028 bytes with flags off and 1,368,305 with flags on.

## Logging under read load

Each test below logs 100 batches of ten points with the ordinary SDK. It verifies all timestamps, steps and float bit patterns via the API. The concurrent workload submits another chart group after a previous group completes. The number of groups therefore varies. Each baseline group contains five requests. Each accelerated group uses one.

| Read mode          | Idle write p95 (ms) | Concurrent write p95 (ms) | Concurrent chart groups |
| ------------------ | ------------------: | ------------------------: | ----------------------: |
| Flags off          |                3.70 |                    225.36 |                      48 |
| SQL                |                3.22 |                      4.36 |                       4 |
| Verified snapshots |                6.80 |                     12.86 |                       6 |

A separate writer logged 190 points during live API and UI requests, with a 11.18 ms p95. In the changing-data pass the SDK added 1,170 measurements before chart views. Every Plotly trace had to end on its newest value and the ordinary reader had to recover every added point afterwards.

These observations measure a local server with a shared interpreter and scheduler. They establish readback for the tested requests. They cannot establish zero logging overhead, production throughput or safety for active runs on another installation.

### Empty chart caches

With two chart groups and twenty SDK batches per second, the benchmark discards the server's candidate prefixes and settled samples before every chart group. It first measures the flags-off baseline, then repeats with accelerated reads. This test uses the in-process server so the benchmark can control the caches. An experimental sampling thread reduced chart latency but increased p95 logging time in both test orders. The shipped code keeps sampling on the request thread.

| Sampling  | Write p95 (ms) | Scheduled to acknowledgment p95 (ms) | Chart p50 (ms) | Chart p95 (ms) | Values verified |
| --------- | -------------: | -----------------------------------: | -------------: | -------------: | --------------: |
| Flags off |         167.71 |                               223.59 |         221.50 |         297.78 |           2,500 |
| SQL       |          16.84 |                                21.43 |         201.51 |         213.53 |           2,500 |

### Two-worker comparison

The installed wheel runs in a separate Gunicorn process with two workers. One comparison uses synchronous workers. The other uses gthread workers with eight threads each. The schedule offers one five-chart group every 500 ms and a ten-point SDK log batch every 50 ms, starting ten milliseconds after the first group. A late submission catches up on the next iteration. Time from scheduled submission to acknowledgment includes client queueing. Each mode receives the same number of chart groups and log batches. The chart and write runs are distinct.

| Workers | Mode      | Batches | SDK p95 (ms) | Scheduled to acknowledgment p95 (ms) | Chart group p95 (ms) | Values verified |
| ------- | --------- | ------: | -----------: | -----------------------------------: | -------------------: | --------------: |
| Sync    | Flags off |     250 |       159.75 |                               164.76 |               276.11 |           2,500 |
| Sync    | SQL       |     250 |        19.44 |                                24.33 |               118.44 |           2,500 |
| gthread | Flags off |     250 |       162.93 |                               190.39 |               263.32 |           2,500 |
| gthread | SQL       |     250 |        18.57 |                                23.26 |               122.10 |           2,500 |

Each server exits before checking every timestamp, step and value with acceleration disabled. This test measures one workload at a fixed offered rate. It does not bound the impact of running more readers or writers, creating indexes or generating offline copies.

## Storage

| Measurement                                                   |         Bytes |
| ------------------------------------------------------------- | ------------: |
| Added metrics index                                           |   879,706,112 |
| Added runs index                                              |       679,936 |
| Original metrics table including all indexes after the builds | 3,493,470,208 |
| PostgreSQL row data for exported histories                    |   130,654,379 |
| Raw Parquet                                                   |    11,395,848 |
| Sampled Parquet                                               |     2,123,120 |
| All generations and manifests created in this test            |    14,738,741 |
| Original artifacts                                            |    68,158,592 |
| Deduplicated compressed copy and references                   |     1,051,518 |

Export took 3.38 s and a second pass verified 1,259,724 original rows and their sampled levels in 2.69 s. The PostgreSQL row estimate sums `pg_column_size` for those rows and excludes indexes and page overhead. The nine artifacts include eight identical synthetic arrays and a high entropy byte array. They produced two blobs. All expanded files matched their sources byte for byte.

**There is no net disk reduction.** The test retains every original PostgreSQL row and ordinary artifact. The two indexes and the two private stores together add approximately 854.7 MiB in this fixture, before filesystem overhead, temporary files, backups and WAL.

## Second run

A [second set of observations](results/python-replay.json) came from a fresh database and the same workload. The comparison checks the original fixture, normalized response digests, every accelerated chart selection and step, wall-clock and elapsed-time zoom, the 20 Parquet files and the nine expanded artifacts. Both runs passed those comparisons. The two builds also matched byte for byte, including the wheel and all packaged UI files. Use `--against` and `--same-build` for this stricter comparison. The table keeps timing results separate. Elapsed times and process-local call counts are not required to match.

| Operation                                       | Clean build p95 (ms) | Second run p95 (ms) |
| ----------------------------------------------- | -------------------: | ------------------: |
| Experiments                                     |                 5.42 |                5.80 |
| Runs                                            |                 9.87 |               11.53 |
| Filtered runs                                   |                10.39 |               12.22 |
| Sorted runs                                     |                13.22 |               17.11 |
| Full run                                        |                12.47 |               12.29 |
| 115 points                                      |                 1.23 |                1.12 |
| 25,000 points                                   |                15.19 |               16.43 |
| 10 runs, 2,500 samples each                     |                46.46 |               46.72 |
| 25,000 points from verified copies              |                33.31 |               16.34 |
| 3.1.0 in a fresh browser context                |              6279.80 |             6002.80 |
| Verified snapshots in a fresh browser context   |               326.30 |              255.70 |
| Charts with flags off                           |               493.10 |              463.20 |
| Settled SQL charts                              |               150.60 |              148.10 |
| Verified snapshot charts                        |               186.50 |              157.30 |
| Running charts                                  |               244.80 |              218.50 |
| Changing curves                                 |               222.30 |              232.00 |
| Raw zoom on the snapshot server                 |                81.80 |               81.20 |
| Run overview                                    |               434.00 |              366.50 |
| System metrics                                  |               577.30 |              483.10 |
| Empty chart caches, flags off, log batch        |               167.71 |              162.06 |
| Empty chart caches, SQL, log batch              |                16.84 |               17.66 |
| Two synchronous workers, flags off, log batch   |               159.75 |              149.98 |
| Two synchronous workers, SQL, log batch         |                19.44 |               18.22 |
| Two gthread workers, flags off, log batch       |               162.93 |               16.78 |
| Two gthread workers, SQL, log batch             |                18.57 |               17.63 |
| Gthread, flags off, scheduled to acknowledgment |               190.39 |               21.80 |
| Gthread, SQL, scheduled to acknowledgment       |                23.26 |               21.65 |
| Gthread, flags off, chart group                 |               263.32 |              229.75 |
| Gthread, SQL, chart group                       |               122.10 |              121.30 |

The threaded test recorded changes of -144.36 and +0.86 ms in batch p95 relative to the flags-off control on each run. Request scheduling across just two workers can affect tail latency. Do not treat either result as a guaranteed change to logging latency.

Second-run first chart times were 288.0 ms for settled SQL, 212.0 ms for verified snapshots, 291.4 ms for running charts, 275.0 ms for changing curves, 252.9 ms for fresh snapshot contexts.

### Where fresh-view time went

The following rows split the actual chart view at the p95 rank into its three parts. The request time includes server work and transfer. The browser does the rest, including route changes, processing and rendering. Values use resource timing and can differ slightly from the total due to rounding.

| Test   | Before request (ms) | Request (ms) | After response (ms) | Total (ms) | Views at least 300 ms |
| ------ | ------------------: | -----------: | ------------------: | ---------: | --------------------: |
| First  |                52.7 |        100.9 |               172.7 |      326.3 |               5 of 25 |
| Replay |                47.1 |         96.3 |               112.3 |      255.7 |               0 of 25 |

These views start from the runs table in fresh contexts with empty server chart caches. This is a separate workload from revisiting charts in one tab. It includes the cost of checking verified snapshots and displaying all 25 curves.

## Concurrent artifact uploads

[All upload observations](results/python-uploads.json) come from a separate run of the installed wheel on a private PostgreSQL database. The test keeps accelerated reads enabled and varies the optional local mirror. The order is reversed for the second pair. Two Gunicorn workers each have eight threads. After a warm-up, an SDK client offers 20 ten-point log batches per second. A second client offers five uploads per second and downloads each file immediately through the tracking proxy. Every other upload is the same 8,388,736-byte NumPy array. Interleaved uploads each contain 1,048,576 distinct pseudorandom bytes.

| Trial    | Mirror | Batch p50 (ms) | Batch p95 (ms) | Scheduled to ack p95 (ms) | Array upload p95 (ms) | Unique upload p95 (ms) | Array download p95 (ms) | Unique download p95 (ms) |
| -------- | ------ | -------------: | -------------: | ------------------------: | --------------------: | ---------------------: | ----------------------: | -----------------------: |
| 1        | Off    |           9.78 |          17.15 |                     20.40 |                 22.43 |                  11.02 |                   25.35 |                    27.37 |
| 2        | On     |           9.23 |          16.80 |                     21.15 |                 24.18 |                  11.21 |                   24.94 |                    29.08 |
| 3        | On     |           8.42 |          17.20 |                     19.98 |                 23.61 |                  11.95 |                   26.69 |                    26.04 |
| 4        | Off    |           9.63 |          17.31 |                     21.23 |                 26.53 |                  15.27 |                   29.68 |                    29.85 |
| Replay 1 | Off    |          10.65 |          17.21 |                     21.37 |                 23.93 |                  11.54 |                   24.61 |                    28.82 |
| Replay 2 | On     |           9.98 |          16.69 |                     21.03 |                 24.90 |                  12.05 |                   27.34 |                    27.70 |
| Replay 3 | On     |           9.46 |          18.41 |                     23.10 |                 25.54 |                  18.24 |                   25.67 |                    26.14 |
| Replay 4 | Off    |          11.22 |          17.61 |                     22.27 |                 24.21 |                  14.99 |                   23.46 |                    27.96 |

Enabling the mirror changed p95 batch latency by -0.35 ms and -0.11 ms in the two pairs. The [independent replay](results/python-uploads-replay.json) measured -0.52 ms and +0.80 ms. The changes in p95 array upload latency across the four pairs ranged from -2.93 to +1.76 ms. These are individual observations on a local disk. Mirroring consumes CPU and I/O and shares resources with logging.

After each shutdown the ordinary reader recovered all 2,010 measurements including warm-up. All 51 files per run were checked. With the mirror enabled, the 51 references resolved to 27 compressed objects. Every unique file, each repeated array and the warm-up object matched the original bytes. Every compressed object had the same SHA-256 digest across all enabled trials.

## Installed UI with concurrent logging

In the [first test](results/python-installed-ui.json) the installed wheel served the comparison with acceleration off, then on. The [replay](results/python-installed-ui-replay.json) reversed that order. Both used two Gunicorn workers with eight threads each. Chromium used a fresh browser context for each of the 26 views per mode. The server could retain caches between views. The 510-run fixture has fewer unrelated rows than the main workload. It gives each chart the same five runs with 25,000 points per curve. All displayed runs were marked `RUNNING`. A separate SDK writer offered twenty ten-point batches per second on another run during browser activity.

| Test   | Mode | First view (ms) | Chart p50 (ms) | Chart p95 (ms) | Zoom p95 (ms) | Batch p95 (ms) | Scheduled to ack p95 (ms) | Values verified |
| ------ | ---- | --------------: | -------------: | -------------: | ------------: | -------------: | ------------------------: | --------------: |
| First  | Off  |           601.3 |          438.4 |          489.9 |          99.1 |          13.56 |                     16.39 |           6,450 |
| First  | On   |           330.3 |          255.1 |          330.1 |          82.4 |          15.42 |                     19.30 |           5,920 |
| Replay | On   |           434.6 |          247.0 |          355.8 |          82.5 |          14.49 |                     21.09 |           5,930 |
| Replay | Off  |           465.5 |          431.1 |          470.1 |          98.4 |          11.52 |                     15.76 |           6,200 |

The client and the workers ran in separate processes. The writer remained active from before browser startup through browser shutdown, so observation counts differ across trials. Each accelerated trace selection and every raw zoom had to match the fresh-context measurements in the main report. The ordinary reader checked all values, timestamps and steps after both servers exited. The chart p95 uses the 25 selections after the first view. All trials kept the original artifact layout and disabled the optional mirror.

## Correctness checks outside the timing runs

A separate source comparison with the fork base found identical bytes in the following 233 client and shared files. The existing metric, param, batch, tag, input, output and artifact upload handlers and SQL write methods also matched, including decorators. The selection of an optional artifact repository does change the work done after an upload. Database and process resources are still shared.

```sh
git diff --exit-code b87b9a5fc2c48b6cc69ff0b6315674e940494d41 HEAD -- \
  mlflow/tracking mlflow/utils/async_logging mlflow/entities mlflow/protos \
  mlflow/store/tracking/rest_store.py mlflow/store/artifact/local_artifact_repo.py \
  mlflow/store/artifact/http_artifact_repo.py mlflow/store/artifact/mlflow_artifacts_repo.py
```

The clean build passed 209 Python checks and 235 Jest tests across 22 suites. Separate regression runs with acceleration enabled passed 763 PostgreSQL store tests, 1,195 server and database tests and 909 built-in authorization tests. The first two suites skipped 18 and one respectively. These groups overlap. They do not cover the full upstream project or an external auth plugin.

Three clients using 2.22.2, 3.1.0 and the fork logged asynchronously to the same run with retries disabled. The flags-off reader recovered all 7,200 measurements after restart. A separate test logged a batch of 199 measurements to the original 3.1.0 server during a concurrent index build. That server kept its own schema. After a later append and restart it returned all 201 points and the uploaded file. The legacy reader matched all 201 values, including their float bits. The full server refused to migrate the original on startup. Only a disposable clone was upgraded. There was no mixed-version write test against a shared schema.

[An installed-worker browser check](results/late-zoom.json) covered Europe/Paris, UTC, America/Los_Angeles, Asia/Kathmandu. In each zone it zoomed twice on one chart to 6,724 and 1,757 raw measurements per curve. In a separate Paris test, a late observation on every curve preceded the earliest timestamp by ten seconds. The initial sample missed that observation in all 25 cases. All 25 plotted time origins still shifted by the expected amount. All zones matched on the 32,825 measurements from wall-clock and elapsed-time zooms. The Paris elapsed-time test after the late insertion retrieved those same originals.

## Sensitivity to first views

Two [earlier development runs](results/development.json) used the same fixture before the final fixes to successive zooms and elapsed-time origins. They are separate from the two draft measurements above. They show how first views and tail latencies vary even on this machine. Each p95 comes from 25 observations after the first view.

| Commit    | 3.1.0 fresh p95 (ms) | Snapshot fresh p95 (ms) | Running first (ms) | Running p95 (ms) | Changing first (ms) | Changing p95 (ms) |
| --------- | -------------------: | ----------------------: | -----------------: | ---------------: | ------------------: | ----------------: |
| `7ebeff9` |               5912.8 |                   350.9 |              289.4 |            214.9 |               270.8 |             230.7 |
| `2c0a728` |               6056.4 |                   296.6 |              317.8 |            243.6 |               331.3 |             286.0 |

| Commit    | Full history 3.1.0 / SQL (ms) | Full run 3.1.0 / SQL (ms) | Interval 3.1.0 / SQL (ms) | Gthread writes off / SQL (ms) |
| --------- | ----------------------------: | ------------------------: | ------------------------: | ----------------------------: |
| `7ebeff9` |                424.87 / 15.51 |            178.98 / 11.89 |           2727.99 / 48.18 |                 59.41 / 11.93 |
| `2c0a728` |                436.82 / 17.18 |            194.40 / 13.98 |           2783.09 / 48.29 |                 53.55 / 13.85 |

The fresh-context p95 exceeded 300 ms on the first development build. On the second build, opening the first chart took 317.8 ms with a separate writer and 331.3 ms when the displayed data changed. The write comparison uses two workers with eight threads each. In a separate preliminary upload test the mirror increased p95 batch latency by 0.74 and 1.02 ms in the two pairs. The current installed-worker results above include the reversed run order and the full download checks.
