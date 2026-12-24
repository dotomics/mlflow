# Fast MLflow in Blood

This experimental layer implements the Fast MLflow data processing in [Blood](https://blood-lang.org/). It keeps the [Python implementation](../README.md) available in the same build. Both use the same PostgreSQL rows, original artifacts, Parquet generations, CAS format and public REST responses. No client or stored-data conversion is required.

Blood is pre-alpha. The compiler runs only at build time. The server loads an explicitly selected WebAssembly module with [Wasmtime](https://docs.wasmtime.dev/security.html). There are no native extensions built from Blood, no WASI imports and no additional services. The module gets bytes for a single operation. It has no database connection, environment, filesystem, network or credentials API. Use only a reviewed build and a digest from a trusted source. A checksum identifies bytes and cannot establish who built them or prove correct behavior.

## Division of work

| Work                     | Blood implementation                                                                                                                                                    | Host responsibilities                                                                                                                                                                                            |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Run and experiment reads | `page.blood` projects ordered page columns, child metrics, tags, params, nullable fields, aliases and exact integer timestamps into REST JSON                           | MLflow handles authorization, workspaces, search validation, SQLAlchemy query construction, pagination and input/output lineage                                                                                  |
| Charts                   | `sampling.blood` handles canonical tie order, legacy interval buckets, LTTB, mandatory points, cancellation in means and extreme values                                 | PostgreSQL supplies original network-order metric records under the read transaction                                                                                                                             |
| History and zoom         | `records.blood` copies original records and performs the stable timestamp ordering. `render.blood` writes complete row or column arrays, including signed zero and gaps | The server enforces request bounds, applies the page token, negotiates compression and computes private ETags after auth. The existing React UI batches requests and renders Plotly                              |
| Parquet                  | `sampling.blood` selects every pyramid level. `catalog.blood` checks candidate identity and projects eligible series from the manifest                                  | PyArrow writes pages. Independent Python code recomputes every sample, checks raw bits against PostgreSQL and publishes verified copies. Reads still require a matching live digest or a verified cache identity |
| Artifact mirrors         | `objects.blood` groups identical content and produces canonical version 1 pointers for groups of up to 128 files                                                        | The Python adapter streams the files, checks the plan against independent SHA-256 digests and sizes, compresses each new object once, verifies the winner and publishes only private references                  |

The upstream server, training SDK, React runtime, logging methods and MLflow migrations retain their original languages. Host libraries continue to provide SQL, SHA-256, filesystem operations, compression, authentication and HTTP. No Blood cryptography or TLS is used. Stock MLflow does not need the module to open the original files or read its own schema.

## Build and replay

Use the [same test prerequisites as the first PR](../README.md#reproduce-the-checks). Install the compiler from the [Blood 0.0.20 release](https://github.com/anomalyco/blood/releases/tag/v0.0.20) into a private directory. Keep the executable and bundled standard library together. Verify the download before unpacking it.

| Release file                       | SHA-256                                                            |
| ---------------------------------- | ------------------------------------------------------------------ |
| `blood-0.0.20-macos-arm64.tar.gz`  | `37dc883a2d77a5331526331da3afc10ed796ebaae739c5d676e05614f3cd4d92` |
| `blood-0.0.20-linux-x86_64.tar.gz` | `84c56ebaf9043debfb346ecb1e1463bfe58f95ad533884f2b26b890d7d7d91c7` |
| `blood-0.0.20-linux-arm64.tar.gz`  | `0a743a752bc9577bb88f3b4a73ca159025f5397d893754c868adaec1799b280c` |

Put `blood`, a WebAssembly-capable Clang 22 and `wasm-ld` 22 on PATH. The build also accepts absolute paths via `BLOOD_CC` and `BLOOD_WASM_LD`. The tested host used native arm64 macOS tooling. Linux hashes identify the corresponding releases. The tests here make no cross-platform timing guarantee.

```sh
bash dev/fast_mlflow/reproduce.sh --small --blood
bash dev/fast_mlflow/reproduce.sh --blood
```

The replay exports the current commit to a new directory and starts with an empty environment. It builds from a fresh Blood store, runs the guarded and release tests, performs compiler checks and lints, and checks the module's import and export lists. It installs pinned test dependencies and the wheel in independent environments, runs the compatibility suite and benchmarks on a new private PostgreSQL server. The full replay compares its measurements with the [first PR reference](../results/python.json). See [measurements and limitations](RESULTS.md).

For the installed worker, upload and zoom checks, set `ROOT` to the directory printed by the full Blood run. Define `run_fast_mlflow_check` from the [parent instructions](../README.md#reproduce-the-checks). That helper clears inherited settings, so provide this build's module explicitly. Use a new output file on each replay. Run the timing tests one at a time. Repeat `installed_ui` with `--reverse` to switch the order.

```sh
run_blood_mlflow_check() (
  check="$1"
  shift
  run_fast_mlflow_check \
    MLFLOW_FAST_BLOOD_MODULE="$ROOT/blood/fastml.wasm" \
    MLFLOW_FAST_BLOOD_SHA256="$(cat "$ROOT/blood/fastml.sha256")" \
    python -m "dev.fast_mlflow.$check" "$@"
)
run_blood_mlflow_check check_zoom
run_blood_mlflow_check installed_ui --against "$ROOT/results.json" --output "$ROOT/installed-ui.json"
run_blood_mlflow_check uploads --against dev/fast_mlflow/results/python-uploads.json --output "$ROOT/uploads.json"
```

### Isolate the browser effect

```sh
run_blood_mlflow_check paired_ui --output "$ROOT/paired-ui.json"
run_blood_mlflow_check paired_ui --reverse --output "$ROOT/paired-ui-replay.json"
```

Run these one at a time. This comparison alternates between Python and Blood for each of 26 distinct five-run chart views. The browser uses a fresh context and clears the server chart caches before every view. Both modes use the same local server process, PostgreSQL fixture and prebuilt UI. The test verifies both the rendered data and module call counters for the initial chart and zoom. `--reverse` changes which engine opens the first browser view. The extra HTTP trials use the original order in both runs. The smaller database retains 25,000 points on each of the 25 selected curves. The test marks plotted runs as active and keeps writers idle during the comparison. The separate installed-worker tests above cover concurrent logging.

To check the committed observations on both branches with only the Python standard library, run `python -B -S -m dev.fast_mlflow.recorded` from the root of this checkout. Add `--targets` for the settled-view budgets, or `--all-views` to include first views, active charts and these additional cold comparisons. The offline checks do not start a server or contact a database.

### Compare logging at a fixed read rate

Use the independently installed parent and Blood packages for this test. Set `PARENT_ROOT` to the parent's full reproduction directory and `ROOT` to the Blood reproduction directory. Each schedule creates a new database and starts both packages with read acceleration enabled on separate loopback ports. Two Gunicorn workers with eight threads each serve each package. SDK logging and chart requests target one package at a time in balanced blocks. Worker exit hooks in private directories collect only operation counts.

```sh
run_paired_logging_check() (
  run_fast_mlflow_check \
    MLFLOW_TEST_PARENT_WHEEL_PYTHON="$PARENT_ROOT/wheel/bin/python" \
    MLFLOW_FAST_BLOOD_MODULE="$ROOT/blood/fastml.wasm" \
    MLFLOW_FAST_BLOOD_SHA256="$(cat "$ROOT/blood/fastml.sha256")" \
    python -m dev.fast_mlflow.paired_writes --against "$ROOT/results.json" "$@"
)
run_paired_logging_check --output "$ROOT/paired-writes.json"
run_paired_logging_check --reverse --output "$ROOT/paired-writes-replay.json"
```

The check compares each chart response with the full run. After shutdown it reads every logged measurement back through the ordinary store. Pass `--small` for one block per package with two measured chart groups per block. The independent installed UI comparison above covers browser actions at a variable read rate.

### Check both installed servers

The mixed-worker test starts two real servers on the same disposable database and temporary artifact directory. It hands each zoom page between the Python and Blood workers, switches the Parquet producer and verifier, reads both workers' uploads and checks that a late insertion invalidates both continuations. The clean script selects the two implementations from the same package by turning the module off and on. To check a distinct parent wheel, run the following in a test environment with PostgreSQL 16 binaries, the test dependencies and the two Blood variables set. Supply the two independent wheel interpreters from previous builds.

```sh
MLFLOW_TEST_PARENT_WHEEL_PYTHON="$PARENT_ROOT/wheel/bin/python" \
MLFLOW_TEST_WHEEL_PYTHON="$ROOT/wheel/bin/python" \
python -m pytest -q tests/fast_mlflow/test_processes.py::test_mixed_workers_can_continue_each_others_pages
```

The timing harness also alternates Python and Blood in the same process, on the same connection pool, after warming each engine once. Before each request it clears the chart caches. It checks which engine handled the response and requires the same normalized result on every trial. This is a private benchmark mode only. Runtime clients cannot choose an engine.

To build the module alone, install `wasmtime==51.0.0` in the build interpreter. The output directory must be new.

```sh
root=$(mktemp -d)
bash dev/fast_mlflow/blood/build.sh "$root/build"
cat "$root/build/versions.txt" "$root/build/fastml.sha256"
```

For an isolated test process install the server's `fast-reads` and `fast-blood` extras and use the exact locally verified output. No module is included in the wheel or downloaded by the server.

```sh
export MLFLOW_FAST_READS=true
export MLFLOW_FAST_BLOOD_MODULE="$root/build/fastml.wasm"
export MLFLOW_FAST_BLOOD_SHA256="$(cat "$root/build/fastml.sha256")"
python -m pytest -q tests/fast_mlflow/test_blood.py
```

Setting both Blood variables selects the module for explicitly enabled fast reads, offline compaction and the optional artifact mirror. Each process checks the SHA-256 and ABI once per configuration. Loading is lazy. Count the initial compilation cost when sizing a worker. Other requests can continue in Python while it compiles. The benchmark reports module load time separately, then counts completed operations in the main benchmark process. The installed-wheel test checks counters separately. Process-local counts do not include other Gunicorn workers.

## Bounds and rollback

- The in-memory ABI accepts an input slice, an output slice and integer arguments. All buffers belong to a fresh Wasmtime store. At most two calls per process may execute concurrently. Each store has a 160 MiB linear-memory limit and an instruction fuel budget. The maximum module size is 8 MiB, input 32 MiB and output 16 MiB. Wasmtime's engine and Python allocations are separate.
- A missing runtime, module mismatch, bad ABI, trap or saturated call budget falls back to Python. Larger cases can also use existing bounded SQL, streaming or Python code. A malformed module or an incorrect algorithm is still a software risk. Use the independent replay before considering any build. The digest is never supplied by a request.
- Large live histories above 100,000 rows use the bounded two-cursor sampler or stock interval query. Large unpaginated REST reads keep the streaming encoder. If a custom artifact backend is supplied, its writer and reader remain in charge of its own format.
- PostgreSQL records contain two signed int64 coordinates, a float64 and a separate missing-value flag. The sampler returns original offsets or copies entire 25-byte records. The chart path never writes a selected point to the source tables. Full-resolution views and SDK history requests always use raw points.
- The artifact planner reads each source to obtain its digest before compression. This can add I/O on unique files. The ordinary upload is already complete at this point. Only the mirror worker or an explicit offline export can run a plan. The optional snapshots still require extra disk space.
- To return to the first PR, remove both Blood variables from the isolated process and restart it. To disable the remaining accelerators, follow the [parent rollback instructions](../README.md). Neither step requires deleting or rewriting any database row or artifact. The upstream 3.1.0 schema boundary in the parent README still applies.
