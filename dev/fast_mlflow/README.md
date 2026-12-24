# Fast MLflow

This branch also includes the [optional Blood implementation](blood/README.md) and its [separate comparison](blood/RESULTS.md). The settings and measurements below describe the Python implementation.

This fork accelerates tracking reads. Training jobs keep the same MLflow client, logging calls, URLs, parameters and artifacts. All acceleration flags default to off. [Measurements and limitations](RESULTS.md) cover a synthetic PostgreSQL 16 database, including a real stock MLflow 3.1.0 server.

**Keep the only copy of a database on its original server version.** No tracking request starts an index build or compaction job. No job in this package removes metric rows, modifies original artifacts, installs triggers or replaces files with pointer records. The price of this compatibility is additional storage. Neither the indexes nor the sidecars reduce the total bytes in use.

## Which version can read which data?

| Data                                              | Stock MLflow                                                                           | This fork                                                                                                  |
| ------------------------------------------------- | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Unmodified 3.1.0 PostgreSQL schema `6953534de441` | Keep the 3.1.0 server and its ordinary writers                                         | Use `Legacy310Reader` for offline, read-only tracking queries, or a new SDK over the old server's REST API |
| Independent copy upgraded to the fork's schema    | The fork's base version can read it. Older SDKs can use the REST API of the new server | Ordinary server with the flags off or on                                                                   |
| Existing or newly proxied local artifacts         | Direct downloads, including ranges and lists                                           | The same raw files, even if a mirror is absent, stale or corrupt                                           |
| Verified private Parquet or CAS copies            | No dependency on these files                                                           | Optional history and chart cache, offline artifact verification or expansion                               |

The full server in this fork has a newer upstream Alembic schema. **Never point that server or a migration command at the 3.1.0 database for a trial.** An upgraded database cannot be handed back to a 3.1.0 server. Startup now refuses implicit migration of an existing MLflow PostgreSQL schema, a 3.1.0 schema, or a database with Fast MLflow enabled. This guard is also active with acceleration off on PostgreSQL. Explicit upstream database administration commands still exist. Schema initialization for a brand new empty database is unchanged.

The direct legacy reader supports the single-tenant PostgreSQL 3.1.0 tracking schema. It validates the revision in every repeatable-read, read-only transaction. It has no logging API. Use a SELECT-only role on an isolated restore. It does not implement registry, traces or administrative APIs.

```python
import os

from mlflow.store.tracking.fast.legacy import Legacy310Reader

reader = Legacy310Reader(os.environ["RESTORED_COPY_READ_ONLY_URI"])
run = reader.get_run(os.environ["TEST_RUN_ID"])
points = reader.get_metric_history(run.info.run_id, "loss")
charts = reader.get_metric_history_multi([run.info.run_id], ["loss"])
```

## Reproduce the checks

To check the committed measurements **offline** from the repository root, use Python 3.11 or newer. This command uses only the standard library. It does not import MLflow, start a server, install dependencies, build an index or open a database.

```sh
python -B -S -m dev.fast_mlflow.recorded
```

This checks the two runs, recorded table and build hashes, local dependency inputs, response and chart consistency, and the installed browser, upload and logging samples. It recomputes percentiles from the observations. It verifies agreement between recorded results. A fresh replay is needed to check the implementation against original data. Add `--targets` to enforce the settled-view budgets, or `--all-views` to include first views, active charts and the installed-worker browser trials.

### Run a fresh comparison

On a disposable development machine, use an unprivileged user with Git (including fork base commit `b87b9a5fc2c48b6cc69ff0b6315674e940494d41`), uv, Node, PostgreSQL 16 (`initdb`, `pg_ctl`, `psql` and `pg_dump` on PATH) and the system libraries needed by Chromium. Run at the repository root. Allow space for the source checkout, UI dependencies, wheels, two temporary databases and WAL. The script downloads dependencies and Chromium. It accepts no server or database argument.

```sh
bash dev/fast_mlflow/reproduce.sh --small
bash dev/fast_mlflow/reproduce.sh
```

Each invocation exports the committed source to a new temporary directory. It clears inherited credentials and tracking settings, builds the UI and wheel, installs both historical SDKs, runs tests, and writes `results.json` in the directory printed at startup. The short run is a smoke check. The full run uses 25 measured trials per route plus a first request. The script retains its own checkout and build products for inspection. Database fixtures are torn down automatically.

- The database harness creates a new cluster with no TCP listeners and a private Unix socket. It seeds the older schema, starts the published MLflow 3.1.0 server before the index builds, then times the optional indexes and upgrades only its own disposable clone. Raw metric data and the full run must match 3.1.0. Its single-history method uses an unordered SQL query. Only for that legacy method, the benchmark sorts the points by timestamp, step and value outside the timing window, retaining duplicates and all fields. The fork must return the same complete sequence on every call. Search checks allow only the upstream additions of the default workspace and empty run outputs. The two versions have different interval samplers. Each point must match the synthetic data.
- The 3.1.0 UI and the new UI also run a paired chart and zoom test with a fresh Chromium context for every selection. Both use a 1,500 × 1,650 viewport so all five charts fit. The harness clears server chart caches before every paired snapshot trial. The PostgreSQL and OS caches can stay warm. The tests inspect all 25 plotted curves. Timings include chart navigation from the populated table, requests, parsing, rendering and two animation frames. New browser contexts prevent cross-selection reuse of old client cache entries.
- The API harness serves on a random loopback port. Browser requests outside the harness are blocked. The UI test times fresh page loads and system-tab navigation, inspects actual responses, paints five Plotly charts and drag-zooms one chart on every trial. It includes ten RUNNING runs with an independent writer logging continuously. In a separate phase every plotted series receives a new measurement before each view. The test checks the final step and value on all 25 Plotly traces, then reads all new values back with acceleration disabled.
- A fixed-load test clears in-process samples and prefixes before every chart group, with two groups and twenty SDK log batches per second. It runs with acceleration off and on. It verifies every logged value with acceleration disabled.
- The installed wheel also runs under two separate Gunicorn workers with a fixed schedule of two five-chart groups and twenty SDK log batches per second. It tests synchronous workers and the gthread worker with eight threads per worker. The original read path verifies every added timestamp, step and value after the workers exit.
- A separate concurrency test starts the stock 2.22.2 and 3.1.0 SDKs and the newly built SDK against one shared run. Each sends asynchronous log batches with retries disabled. While the three writers are active, chart readers check that each pair of metrics is committed together. After a server restart with acceleration disabled, the test verifies all 7,200 values, steps, timestamps, tags, params and uploaded files.
- Tests exercise old and new SDKs, an old server restart, a packaged server refusing an implicit upgrade, two-worker Gunicorn and Uvicorn restarts, log batches during an index build, resumed runs, late writes, repeated keys, ties, NaN, extreme values, interrupted publication, damaged snapshots, workspace permissions and conditional HTTP reads.
- For manual pytest runs, set `MLFLOW_TEST_310_PYTHON`, `MLFLOW_TEST_2_PYTHON` and `MLFLOW_TEST_WHEEL_PYTHON` to the three independent interpreters. Set `MLFLOW_TEST_BASE_SOURCE` to an independent checkout of the original fork to test rollback to unchanged code. Set `MLFLOW_TEST_WHEEL_FILE` to the exact wheel being tested to collect build fingerprints. Tests requiring unavailable interpreters or the base checkout are skipped. The script supplies all five values.
- The requirements files pin the versions exercised on arm64 macOS. Packages, platforms and system libraries can affect timings. The script sets `SOURCE_DATE_EPOCH` to the fork base commit time, so that a later documentation commit cannot change ZIP timestamps. It records SHA-256 digests of the dependency inputs, the wheel, and every packaged UI file as a group. It verifies those UI files against the ones served in the test. A replay checks logical data and original artifact bytes. Generated run IDs, generation IDs, timestamps, HTTP encodings and timings are not reproducible identifiers.

The script verifies the fixture and sample counts, normalized response equality, archived rows, artifact files, live logging readback and both p50 and p95 calculations. Comparisons need the same trial count and sections as the reference. Set `ROOT` to the absolute reproduction directory printed by the full run. Use the following helper for the extra checks in this section. It uses that build's sources, test environment, wheel and private Chromium cache, without inheriting tracking or database settings.

```sh
run_fast_mlflow_check() (
  cd "${ROOT:?Set ROOT to the reproduction directory}/src" || exit 1
  env -i HOME="$ROOT/home" PATH="$ROOT/test/bin:$PATH" LANG=en_US.UTF-8 LC_ALL=C \
    MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true MLFLOW_MODEL_CATALOG_URI="" \
    AWS_EC2_METADATA_DISABLED=true NO_PROXY=127.0.0.1,localhost \
    MLFLOW_TEST_WHEEL_PYTHON="$ROOT/wheel/bin/python" "$@"
)
```

Compare the full run with the recorded workload in this checkout. Add `--targets` to enforce the warm settled-view latency and transfer budgets on comparable hardware. Add `--same-build` with `--against` to require identical dependency inputs and wheel bytes for a replay of the same implementation. Use `--all-views` to require the same 300 ms limit on initial chart views with empty server chart caches and for both active chart scenarios and fresh browser contexts. These extra measurements can fail even when the warm budget passes.

```sh
run_fast_mlflow_check python -m dev.fast_mlflow.check "$ROOT/results.json" --against dev/fast_mlflow/results/python.json --targets
```

### Exercise the installed UI under write load

Run the following separately from other timing tests. The browser opens a new context for each of 26 distinct five-run selections. Both modes use the installed wheel and two Gunicorn workers with eight threads each. A separate SDK writer offers 20 ten-point batches per second throughout the browser test. Its run is independent of the displayed runs, which are marked `RUNNING`. Server caches can persist between selections. This fixture uses 510 runs and the same 625,000 chart inputs as the full test. It checks each plotted point and drag zoom against the full report. After both servers exit, the ordinary reader checks every logged value, timestamp and step. Add `--reverse` for an independent run in the opposite order and choose a new output file. For a smoke test, use `--small` and omit `--against`.

```sh
run_fast_mlflow_check python -m dev.fast_mlflow.installed_ui --against "$ROOT/results.json" --output "$ROOT/installed-ui.json"
```

### Exercise zoom after late data

This independent installed-wheel check opens Chromium in four time zones. It verifies all plotted coordinates and compares the nested step, wall-clock and elapsed-time zooms between zones. After the last step chart loads, an SDK call logs an earlier timestamp at an existing step on each curve. The test verifies that none of the 25 samples includes the new earliest row. Every plot must still move by exactly ten seconds. Zooming the same visible region must return the original measurements.

```sh
run_fast_mlflow_check python -m dev.fast_mlflow.check_zoom
```

### Check uploads and batches together

Run this separately from all other timing tests. The upload test starts two Gunicorn workers with eight threads each on a private loopback port and alternates the optional mirror off, on, on and off. Every trial uploads and immediately downloads 25 repeated 8 MiB arrays and 25 independent 1 MiB binary files while logging 200 ten-point batches. The test verifies every raw file, checks every point with acceleration off, and compares each mirrored copy with its original after shutdown. The two enabled trials must have identical SHA-256 digests for every compressed object. Use `--against dev/fast_mlflow/results/python-uploads.json` to compare every original and compressed file digest with the recorded workload. Add `--small` for a short smoke test. Use a new output file for every run.

```sh
run_fast_mlflow_check python -m dev.fast_mlflow.uploads --output "$ROOT/uploads.json"
```

### Check every seeded row

For a separate [full table comparison](results/tables.json), use the same test interpreter from the source directory. This check creates another private cluster, accepts no database URI and runs separately from performance tests. It checks every row in the seven tables populated by the generator. Each pass orders records by the original primary key and streams PostgreSQL binary COPY output directly into SHA-256. It compares all original columns, including nullable fields and full float representations, before index creation, after both indexes and on a separately upgraded clone. It also checks the schema revisions and reads a complete history with both readers. Added fields in the newer schema are outside this comparison. Lacking an original production export, this check can only establish parity for the generated fixture.

```sh
run_fast_mlflow_check MLFLOW_FAST_READS=true python -m dev.fast_mlflow.compatibility --against dev/fast_mlflow/results/tables.json
```

### Compare browser and API results

The check compares each normalized response hash, the exact coordinates selected for every accelerated chart and zoom, the deterministic Parquet files and the expanded artifact bytes. The browser test independently reconstructs the synthetic signal to check every batch and zoom point. After the measured step-axis trials it verifies two consecutive raw zooms on the same plot. It also uses the chart settings to select wall time and relative time and checks both drag selections against the original timestamps. It also compares every plotted step, timestamp and value with the server reply. It intentionally ignores elapsed times when comparing results. Run the package build from a clean checkout. Reusing the setuptools `build/lib` directory across UI revisions can put obsolete hashed assets in a wheel. The clean wheel test checks that each main asset is present exactly once.

## Opt-in features

Install the full server with its `fast-reads` extra. The separate `fast-assets` extra is for building the UI. After a normal production UI build, run `python -m dev.fast_mlflow.precompress` before packaging. The build tool verifies every encoded variant against the original and writes a per-file digest manifest. The server checks those digests before using a new or changed variant. The web server negotiates Brotli, Zstandard or gzip on hashed JS/CSS and keeps the original files for ranges or older clients.

| Setting                      | Effect                                                                                                                                            |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MLFLOW_FAST_READS=true`     | Core SQL hydration, compact JSON, negotiated compression, private revalidation, UI batching and opt-in projection of system metrics               |
| `MLFLOW_FAST_ARCHIVE_ROOT`   | Absolute private directory for optional verified metric generations. Web workers only read it                                                     |
| `MLFLOW_FAST_CAS_ROOT`       | Absolute private directory outside the served tree for optional mirrors of local proxied uploads. Independent of read acceleration                |
| `MLFLOW_FAST_MAINTENANCE_DB` | Explicit PostgreSQL connection for the offline metric utility. Use a SELECT-only role on a separate copy. The utility has no default tracking URI |

Use separate, access-controlled storage with reserved capacity. New sidecar roots are created with mode `0700`. Existing roots must be empty or have the matching marker. Never use a served directory as an archive, CAS or expansion root. Only trusted operators should have write access. Backups and retention policies must cover the extra copies. Deleting a run or an artifact does not delete private generations or deduplicated objects. Remove retired private copies through the same controlled retention process as backups.

### Tracking and charts

Fast SQL uses the store's existing filter parser, sort, workspace scope and pagination. Unknown store subclasses retain their own read implementation. Unprojected API and SDK calls include system metrics. The UI asks for the projection on the runs table and overview, then fetches the complete run on the system tab.

Accelerated PostgreSQL tracking reads use a read-only repeatable-read transaction for each run or history request. Float output uses [transaction-local precision](https://www.postgresql.org/docs/16/runtime-config-client.html). Single and bulk history can read verified raw Parquet if all requested series match and fit within a 100,000-point budget. Otherwise they use PostgreSQL. Zoom reads the ordered PostgreSQL rows.

For charts and single history pages, the driver can return packed binary rows on the same connection. Psycopg 3 uses its binary cursor. Psycopg 2 uses [PostgreSQL binary COPY](https://www.postgresql.org/docs/16/sql-copy.html) of a fixed SELECT to the client's memory, in groups of at most eight series. No server-side file or program is used. A proxy that denies COPY with an unsupported or insufficient privilege error can use the regular SELECT path.

An unbounded single history request that exceeds the 100,000-point packing limit uses the ordinary streaming cursor. Full REST history encodes one batch at a time and releases the database cursor before the download. The complete response bytes are kept in memory for post-processing by MLflow's authorization hooks. Use pagination for very long histories. The only change to stock ordering is a final `is_nan` tie-breaker, so a recorded zero and a NaN tied on all other columns have stable page boundaries.

`POST /ajax-api/2.0/mlflow/metrics/get-history-multi` accepts this JSON body.

```json
{
  "run_ids": ["00000000000000000000000000000001"],
  "metric_keys": ["train/loss", "val/loss"],
  "max_points": 1000
}
```

The default result contains a flat `metrics` array with run ID, key, step, timestamp and value. The UI requests `"format": "columns"` for a `series` array grouped by run ID and key, with parallel `steps`, `timestamps` and `values` arrays. Both formats carry the same points and identify gaps with `"NaN"`. Sampling selects original rows. Boundary points, global extrema and NaN markers have priority when the budget permits. Supply an inclusive `x_range` of two integer steps to restrict the chart. Set `detail_offset` to zero with a range for an unsampled page. Keep fetching with `next_offset` until absent. If the server supplies `next_detail_token`, pass it back as `detail_token` with the next offset and the same request parameters. Up to 100 unique IDs, 100 unique keys, 250 series, 25,000 points per series and 250,000 points per response are accepted. Each request has its own visibility snapshot.

Use full history from the SDK or a verified raw export to reproduce a calculation. The chart is a selection of measured points. Even an unsampled plot uses JavaScript numbers, so distinct integer steps or timestamps outside the safe range of ±(2⁵³ − 1) can display as the same coordinate. PostgreSQL, the record blocks and raw Parquet retain the signed 64-bit axes and the original stored double and missing-value flag. The usual MLflow conversion of non-finite values still applies when logging.

An accelerated chart fetch starts alongside the plotting code after the card becomes visible. Once its last observer unmounts, the UI releases cached chart data, including raw zoom pages. Reopening the chart reads the server again.

For multi-page zoom, the UI asks the server to recheck the complete ordered prefix, including all float bits and missing-value flags, in the same read transaction as each new page. This costs an additional scan of earlier rows on a continuation. A single-page zoom does no extra scan. A changed prefix returns HTTP 409. The UI discards the partial result and retries the entire batch once. A strict append beyond the prefix can appear in the same response. Authorization runs again on every page. If the retry also conflicts, the chart offers a manual reload and hides its download menu until a consistent view is available. Older callers using offsets alone have no consistency check. Use a quiescent copy for repeatable exports across separate requests.

The default `x_axis` is `"step"`. On detail pages, `"timestamp"` accepts an inclusive range of UTC milliseconds. `"elapsed"` measures milliseconds since each individual series' first timestamp. The latter returns `time_origins` as triples of run ID, metric key and timestamp. An initial `"elapsed"` request without bounds or a detail offset returns origins from the complete series even if the sample omits the earliest measurement. A continuation verifies these origins too. Time zoom queries PostgreSQL by timestamp directly because steps can be out of order or tied. The UI uses this path for wall-clock charts and ordinary elapsed-time series. Group and expression charts retain their existing conversion for derived relative time. A metric-valued horizontal axis has no unique step or time range.

Built-in basic auth validates every run before reading a batch. For third-party `--app-name` integrations, the new route stays disabled unless the app installs a trusted `app.config["MLFLOW_FAST_AUTHORIZE_RUNS"]` callable that receives the requested run IDs as a tuple and returns exactly `True` after checking access to every run. Direct WSGI launchers using a custom app must set `_MLFLOW_CUSTOM_SERVER_APP=true` themselves. Check 401, 403, mixed-run, workspace and allowed cases with the actual auth plugin on an isolated copy. The UI can use the existing interval endpoint if batch reads are unavailable.

Successful GETs use representation-specific ETags with private revalidation. A finished status alone never makes a live response immutable. Web workers use a bounded per-process LRU for verified Parquet levels and bounded raw series (128 MiB shared budget) and, when there is no archive root, settled SQL samples (64 MiB budget). These are estimates of object sizes. A PostgreSQL visibility snapshot can reuse point digests or SQL samples only for matching pool, server, database, role and relation in a quiescent repeatable-read snapshot. RLS, recovery, active transactions or a changed visibility boundary disable reuse. A separate 64 MiB per-process cache holds candidate prefixes for live charts. A chart request can reuse a prefix only after checking every ordered point against the current database snapshot. Later steps are read from the index. Any append causes full resampling of the combined original values. An earlier insert, edit or deletion invalidates the prefix. Multiple series can use PostgreSQL's parallel query planner within the existing worker limits. Under continuous writes the server may have to hash all requested points again. See [PostgreSQL snapshot information](https://www.postgresql.org/docs/16/functions-info.html).

### Optional database indexes

`inspect.sql` is a read-only inventory. `online.sql` is a separate, **mutating** PostgreSQL operator script. The application never invokes it. Test it only on a disposable restore with spare I/O and disk. It adds a `(run_uuid, key, step)` index including the value, timestamp and NaN flag, and a `(experiment_id, lifecycle_stage, start_time DESC)` index. An existing upstream three-key index is retained. The matching Alembic revision recognizes a prebuilt valid index.

[Concurrent index creation](https://www.postgresql.org/docs/16/sql-createindex.html) permits ordinary writes but can consume substantial CPU, disk, WAL and replica bandwidth. It can wait on transactions and leave invalid indexes on interruption. The script has a short lock timeout, checks index definitions and never drops indexes. Stop for inspection after a failure. No startup code changes PostgreSQL settings or removes old tables.

The original sizing proposal of `shared_buffers=16GB` and `effective_cache_size=44GB` depends on a particular host. Profile `jit=off` in an isolated session. Do not copy those values blindly. [Changing shared buffers requires a restart](https://www.postgresql.org/docs/16/runtime-config-resource.html). The benchmark uses 256 MB of shared buffers and JIT off.

### Verified Parquet snapshots

With the two metric utility settings supplied explicitly for an isolated restore, use the following independent operations.

```sh
python -m mlflow.store.tracking.fast.compact plan --limit 10
python -m mlflow.store.tracking.fast.compact export --run-id "$TEST_RUN_ID"
python -m mlflow.store.tracking.fast.compact verify --run-id "$TEST_RUN_ID"
```

Only active-lifecycle FINISHED runs settled for more than two hours qualify. Export writes a new unpublished generation of Zstd Parquet files. Verification rereads PostgreSQL and checks every ordered key, signed 64-bit step and timestamp, float64 bit pattern, NaN flag and chart level before atomically publishing a manifest. Levels 256, 1,000 and 1,024 use LTTB. Separate levels retain the legacy interval algorithm. The writer holds one metric series at a time. Size offline worker memory for the longest series.

An eligible read still checks live per-series count and SHA-256, including edits that leave the count unchanged. For groups of series the server first checks index order, then retries any mismatch in full step, timestamp, value and missing-flag order. This handles tied steps without relaxing verification. For exact history, the server also recomputes the digest of the decoded Parquet points and reapplies the API's timestamp-first order. Missing, stale, oversized or damaged snapshots fall back to SQL. Exact zoom uses bounded ordered pages. Large live LTTB series use two cursors in the same PostgreSQL transaction. No reader reconstructs raw data from samples. Previous and interrupted generations remain private until retired by the operator.

### Artifact copies

Serving still uses the local artifact repository. After a successful proxied publication an optional bounded background worker hashes, compresses and verifies a private copy. If the queue is full, the mirror is unavailable or free space is low, the original remains usable. This is best effort. It is not a completeness guarantee or a substitute for backups. The default chunk backend uses SHA-256 and Zstandard level 3. `CasChunkBackend` is the extension point for a future content-defined chunker.

Offline operations require separate absolute directories. Expansion creates a new directory and never overwrites a tree.

```sh
python -m mlflow.store.artifact.cas_snapshot plan --artifacts "$RAW_COPY" --cas "$CAS_COPY"
python -m mlflow.store.artifact.cas_snapshot export --artifacts "$RAW_COPY" --cas "$CAS_COPY"
python -m mlflow.store.artifact.cas_snapshot verify --artifacts "$RAW_COPY" --cas "$CAS_COPY"
python -m mlflow.store.artifact.cas_snapshot expand --artifacts "$RAW_COPY" --cas "$CAS_COPY" --output "$NEW_TREE"
```

Verify a quiescent source before expanding. Verification fails for missing or stale references, differing bytes and unsafe file types. A failed expansion can leave a partial output directory. Discard that output and retry with a new path. Old MLflow reads the original tree directly.

## Release boundary

This change does not deploy anything. Rehearse on an independently restored database **and** a separate copy of the artifact tree. Isolate outbound services, validate real auth, compare complete histories, read artifacts through both versions, and check writer latency, lock waits, storage and error budgets. Keep original writers and credentials separate throughout. Disable acceleration flags and restart only the isolated trial to test rollback. Switching back to the original database after accepting writes on another copy requires a separate reconciliation plan. No automatic dual-write, traffic cutover or destructive migration is included.
