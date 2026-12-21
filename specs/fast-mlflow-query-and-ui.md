# Fast MLflow: Query & UI Performance Specification

- **Repository:** `dotomics/mlflow` (fork of `mlflow/mlflow`, Apache-2.0)
- **Target Deployment:** Self-hosted `mlflow-server` (GCP `europe-west4-b`, currently MLflow `v3.1.0` + `mlflow_fast` plugin + PostgreSQL 16)
- **Fork Base:** `mlflow/mlflow` `master` (`3.19.1.dev0`)
- **Status:** Draft Specification

---

## 1. Goals & Constraints

Make self-hosted MLflow **10–100× faster for programmatic queries** and **sub-second in the Web UI**, while cutting database and artifact disk usage by **>10×**.

### Hard Constraints
1. **100% read backward compatibility** with all existing artifacts under `/mlflow/artifacts` (360 GB / 197k files) and all existing PostgreSQL runs, metrics, params, and tags.
2. **Minimal-to-zero changes to client logging code** (`mlflow.log_metric`, `log_metrics`, `log_param`, `log_artifact`, etc. in `BOTANIC` and downstream pipelines continue working unchanged).
3. **Clean fork surface:** Keep dotomics-specific server/store extensions modular so upstream `mlflow/mlflow` merges remain low-friction.

### Target Latency SLAs (p95, local/VPC)

| Workload | Current Measured | Target SLA |
|---|---:|---:|
| `POST /api/2.0/mlflow/experiments/search` (`max_results=300`) | 1,833 ms | **< 50 ms** |
| `POST /api/2.0/mlflow/runs/search` (`n=100`, default / filtered / metric-sorted) | 570–1,644 ms | **< 100 ms** |
| `GET /api/2.0/mlflow/runs/get` (heavy multi-node run, 9,615 metric keys) | 2,180 ms | **< 80 ms** |
| `GET /api/2.0/mlflow/metrics/get-history` (1 run × 1 key) | 779–2,382 ms | **< 50 ms** |
| `GET /ajax-api/2.0/mlflow/metrics/get-history-bulk-interval` (10 runs × 1 key) | 10,572 ms | **< 150 ms** |
| UI Charts tab (5 parallel charts × 5 heavy runs) | **>25,032 ms (2/5 timed out)** | **< 300 ms** |
| UI initial JS+CSS wire transfer (`main.js` + `main.css`) | 3,234 KB (`enc=none`) | **< 950 KB (`gzip`/`br`)** |

---

## 2. Production Baseline Audit (`mlflow-server`)

All measurements below were collected directly on `mlflow-server` (`europe-west4-b`, read-only) against `http://127.0.0.1:5000` (eliminating WAN/tunnel latency) and PostgreSQL 16.

### 2.1 Infrastructure & Runtime
- **VM:** 8 vCPU, 62 GiB RAM (49 GiB available), 2.0 TB disk (`617 GB` used: `270 GB` Postgres + `336 GiB` / `360 GB` artifacts).
- **MLflow Container:** `mlflow-stack-mlflow:fast` (MLflow `v3.1.0`), `--app-name fast-auth`, Gunicorn `--worker-class gthread --threads 8 --timeout 120`.
- **PostgreSQL 16 Config:** `shared_buffers = 8 GB`, `effective_cache_size = 32 GB`, `work_mem = 64 MB`, `max_parallel_workers_per_gather = 2`, `random_page_cost = 1.1`, `jit = on`.

### 2.2 PostgreSQL Footprint, Indexes & Scan Counters

| Table | Live Rows | Table Size | Index Size | Total Size | `seq_scan` | `idx_scan` |
|---|---:|---:|---:|---:|---:|---:|
| `metrics` | **711,350,692** | 94 GB | **172 GB** | **267 GB (98.5%)** | — | — |
| `latest_metrics` | 1,389,396 | 218 MB | 220 MB | 438 MB | 63,166 | 2,070,000,000+ |
| `params` | 1,179,134 | — | — | 335 MB | — | — |
| `tags` | 332,552 | — | — | 98 MB | — | — |
| `runs` | 16,312 | — | — | 6.5 MB | **555,886** | — |
| `experiments` | 280 | — | — | 160 KB | **456,738** | — |
| `metrics_subsample_trash` + `baseline_trash` | 0 | — | — | 1.83 GB | — | — |

**Critical schema/index findings:**
1. **`metrics` has NO `(run_uuid, key, step)` index.** Its only two indexes are:
   - `metric_pk` (**165 GB** = **2.6× VM RAM**, **20.6× `shared_buffers`**): `btree (key, "timestamp", step, run_uuid, value, is_nan)`. Because `timestamp` and `step` precede `run_uuid`, Postgres **cannot seek `(run_uuid, key)`**.
   - `index_metrics_run_uuid` (`7.5 GB`): `btree (run_uuid)` — forces reading *all* keys of a run from random 94 GB heap pages to fetch a single metric.
   - Confirmed via `EXPLAIN` on `SELECT key, value, timestamp, step FROM metrics WHERE run_uuid = '<heavy_run>' AND key = 'loss/accumulated' ORDER BY step, timestamp, value`:
     ```text
     Sort  (cost=247275.10..247511.23 rows=94455 width=61)
       Sort Key: step, "timestamp", value
       ->  Index Only Scan using metric_pk on metrics  (cost=0.70..239469.65 rows=94455 width=61)
             Index Cond: ((key = 'loss/accumulated') AND (run_uuid = '...'))
     JIT: Functions: 2 (Expressions true, Deforming true)
     ```
     Postgres scans all ~5.3M index entries for `loss/accumulated` across *every* run in the 165 GB B-tree, filters by `run_uuid`, then sorts in memory/disk, with JIT overhead triggered.
2. **`runs` has only `run_pk (run_uuid)`** — no `(experiment_id, lifecycle_stage, start_time DESC)` index. `EXPLAIN (ANALYZE, BUFFERS)` on `experiment_id = 219` (1,920 runs) confirms a full `Seq Scan on runs` filtering out 14,392 rows on every page load (`555,886` seq scans to date).
3. **Per-rank system telemetry explosion:** A single multi-node training run (`4588fb1af6a341228953b0b771efd3a4`, experiment `213`) accounts for **1.81% of the entire `metrics` table (~12.9M rows)** and **`9,615` distinct metric keys** (e.g., `system/rank_12/disk/io_write_megabytes/nvme1n1p3`, `system/rank_55/disk/io_read_megabytes/nvme6n1`).

### 2.3 Live HTTP API & UI Responsiveness Benchmarks

Measured directly on `mlflow-server` against `http://127.0.0.1:5000` with `Accept-Encoding: gzip, br`:

| Endpoint / Scenario | Status | Wall Time | Wire Size | Potential `gzip -1` | `Content-Encoding` | `Cache-Control` |
|---|---|---:|---:|---:|---|---|
| `POST experiments/search` (`max_results=300`) | 200 | **1,832.6 ms** | 65.8 KB | 11.0 KB (6.0×) | `none` | `none` |
| `POST runs/search` exp `219` default (`n=100`, fast path) | 200 | **1,643.9 ms** | 271.7 KB | 29.9 KB (9.1×) | `none` | `none` |
| `POST runs/search` exp `219` `filter="attributes.status='FINISHED'"` (ORM fallback) | 200 | **570.0 ms** | 502.1 KB | 40.4 KB (12.4×) | `none` | `none` |
| `POST runs/search` exp `219` `order_by=["metrics.\`val/loss\` ASC"]` (ORM fallback) | 200 | **642.8 ms** | 502.1 KB | 40.4 KB (12.4×) | `none` | `none` |
| `POST runs/search` exp `219` default (`n=500`, fast path) | 200 | **484.8 ms** | 1,282.4 KB | 130.1 KB (9.9×) | `none` | `none` |
| `GET runs/get` (heavy run, 9,615 metrics) | 200 | **2,179.8 ms** | **1,647.0 KB** | 109.4 KB (15.1×) | `none` | `none` |
| `GET metrics/get-history` (exp `219`, 1 small metric) | 200 | **779.0 ms** | 0.2 KB | 0.1 KB | `none` | `none` |
| `GET metrics/get-history` (heavy run, `loss/accumulated`, 115 pts) | 200 | **2,381.8 ms** | 15.0 KB | 2.7 KB | `none` | `none` |
| `GET get-history-bulk-interval` (1 heavy run × 1 key, `max_results=25000`) | 200 | **1,498.5 ms** | **3,758.7 KB** | 565.8 KB (6.6×) | `none` | `none` |
| `GET get-history-bulk-interval` (5 heavy runs × 1 key) | 200 | **4,351.8 ms** | **3,769.7 KB** | 567.8 KB (6.6×) | `none` | `none` |
| `GET get-history-bulk-interval` (10 heavy runs × 1 key) | 200 | **10,571.8 ms** | **18,548.9 KB** | 2,759.4 KB (6.7×) | `none` | `none` |
| **UI Charts tab sim (5 parallel charts × 5 runs, 25s timeout)** | **3×200, 2×TIMEOUT** | **25,032.0 ms** | **11,504.0 KB** (3 charts) | 1,298.7 KB (8.9×) | `none` | `none` |
| `GET /` (`index.html`) | 200 | 266.3 ms | 0.6 KB | 0.4 KB | `none` | `no-cache` |
| `GET /static-files/static/js/main.1288cc5f.js` | 200 | 5.2 ms (local) | **2,409.5 KB** | 834.2 KB (2.9×) | `none` | `max-age=2419200` |
| `GET /static-files/static/css/main.77d6e1cb.css` | 200 | 4.2 ms (local) | **824.8 KB** | 127.7 KB (6.5×) | `none` | `max-age=2419200` |

Per-chart breakdown of the 5-chart × 5-run UI Charts tab simulation:
- `loss/accumulated`: `5,251 ms` (`3.77 MB`)
- `optim/lr`: `6,752 ms` (`3.55 MB`)
- `memory/max_active_gib`: `7,018 ms` (`4.19 MB`)
- `speed/tps_total`: **TIMED OUT at 25,028 ms**
- `optim/epochs_in_tokens`: **TIMED OUT at 25,026 ms**

### 2.4 Artifact Storage Audit (`/mlflow/artifacts`)

Total: **`197,335` files**, **`360.03 GB`** (`336 GiB` on disk).

| Extension | Total Size | Share of Bytes | File Count | Share of Inodes |
|---|---:|---:|---:|---:|
| `.npy` | **337.663 GB** | **93.8%** | 20,637 | 10.5% |
| `.safetensors` | 9.113 GB | 2.5% | 17 | <0.1% |
| `.pt` | 7.190 GB | 2.0% | 19 | <0.1% |
| `.png` | 5.323 GB | 1.5% | **163,551** | **82.9%** |
| All other (`.gz`, `.parquet`, `.json`, `.npz`, `.yaml`, ...) | 0.742 GB | 0.2% | 13,111 | 6.6% |

**Deduplication & compressibility findings on real artifacts:**
- **Massive whole-file duplication:**
  - Out of `337.66 GB` of `.npy` files, **`335.80 GB` (20,621 files)** share exact file sizes with other `.npy` files. For example, experiment `301` logs an identical `368.6 MB` `predictions/labels.npy` file into every single run.
  - Three `model.safetensors` files are identical `1,982.6 MB` copies across runs in experiments `93` and `94`.
- **Extreme compressibility of `.npy`:**
  - Sampling the first 4 MB of the 5 largest `.npy` files with fast `zlib` level 1 gives compressed/raw ratios of **`[0.231, 0.007, 0.007, 0.007, 0.007]`** — **`labels.npy` compresses 143×** (`368.6 MB → ~2.6 MB`) and **`pred.npy` compresses 4.3×**!
- **Small-file inode pressure:** `185,276` files (`93.9%`) are `< 100 KB` (mostly `.png` plots).

---

## 3. Root-Cause Diagnosis

1. **Unindexed 267 GB `metrics` B-tree exceeds RAM by 4.3×:** `metric_pk` (`165 GB`) cannot seek `(run_uuid, key)`. Every chart or `get-history` call thrashes disk I/O and runs full-history window sorts in Postgres. Concurrent UI chart requests saturate disk I/O and time out.
2. **Hot and cold time-series data share one OLTP B-tree:** 711M rows of immutable `FINISHED` runs live alongside active `RUNNING` runs in Postgres, inflating indexes and evicting working sets from `shared_buffers`.
3. **Existing `mlflow_fast` plugin has major blind spots:** It falls back to stock SQLAlchemy ORM on *any* `filter` or `order_by` on metrics/params/tags, does not accelerate `experiments/search`, `runs/get`, or `metrics/get-history`, and still queries the unindexed `metrics` table.
4. **Zero HTTP compression and zero response caching:** All JSON API responses (up to `18.5 MB`) and UI bundles (`3.23 MB`) ship uncompressed (`enc=none`) with no `ETag` or server-side LRU cache for immutable `FINISHED` runs.
5. **UI over-fetches and over-renders:** Charts request `max_results=25000` points per run via N separate HTTP calls; `runs/get` dumps all `9,615` `system/*` keys (`1.65 MB`) unconditionally.
6. **Uncompressed, un-deduplicated local artifacts:** Repeated `labels.npy` and `.safetensors` files waste >300 GB of disk.

---

## 4. Architecture & Phased Implementation Plan

```text
                        ┌────────────────────────────────────┐
                        │  MLflow UI (React, gzip/br, LTTB)  │
                        │  - Batched multi-metric chart API  │
                        │  - Lazy system/* tab               │
                        └─────────────────┬──────────────────┘
                                          │ HTTP (zstd/gzip, ETag)
                        ┌─────────────────▼──────────────────┐
                        │  dotomics/mlflow Server            │
                        │  - Fast bulk SQL (all filters/sort)│
                        │  - Immutable FINISHED run LRU cache│
                        │  - Transparent Artifact CAS proxy  │
                        └──────┬──────────┬───────────┬──────┘
                               │          │           │
              Hot (<10 GB)     │          │ Cold      │ Artifacts
     ┌─────────────────────────▼──┐  ┌────▼────────┐  │ (100% legacy-compat)
     │ PostgreSQL 16              │  │ Parquet +   │  ▼
     │ - runs/params/tags/latest  │  │ LTTB Rollup │ ┌────────────────────────┐
     │ - active RUNNING metrics   │  │ Sidecars    │ │ CasArtifactRepository  │
     │ - (run_uuid, key, step) idx│  │ (DuckDB /   │ │ - Legacy raw read path │
     └────────────────────────────┘  │  PyArrow)   │ │ - CAS + Zstd (or Xet   │
                                     └─────────────┘ │   CDC backend) writes  │
                                                     └────────────────────────┘
```

### Phase 1: Database Indexing, PG Tuning & Server Fast-Path (10–50× speedup, zero client changes)

**Target files:** `mlflow/store/tracking/sqlalchemy_store.py`, `mlflow/store/tracking/dbmodels/models.py`, `mlflow/server/handlers.py`, `mlflow/server/__init__.py`.

1. **PostgreSQL indexes & cleanup (online, zero downtime):**
   - Drop empty leftover trash tables (`metrics_subsample_trash`, `baseline_trash` → frees `1.83 GB`).
   - Add covering index on `runs`:
     ```sql
     CREATE INDEX CONCURRENTLY idx_runs_exp_lifecycle_start
       ON runs (experiment_id, lifecycle_stage, start_time DESC);
     ```
   - Add covering lookup index on `metrics` (prior to Phase 2 cold-tier compaction):
     ```sql
     CREATE INDEX CONCURRENTLY idx_metrics_run_key_step
       ON metrics (run_uuid, key, step) INCLUDE (value, timestamp, is_nan);
     ```
     *Note:* Because `metrics` is currently 711M rows, running Phase 2 compaction first (or creating `idx_metrics_run_key_step` on a partitioned table / post-compaction) avoids temporarily adding ~100 GB of index disk during build. Even with `1.4 TB` free on `mlflow-server`, building `idx_metrics_run_key_step` immediately gives instant 100× speedup on `get-history` while Phase 2 is rolled out.
   - **PostgreSQL config tuning** (for 62 GiB RAM VM):
     - `shared_buffers = 16GB` (up from `8GB`)
     - `effective_cache_size = 44GB` (up from `32GB`)
     - `jit = off` (eliminates LLVM compile overhead on short OLTP queries)
2. **First-class fast SQL path in `SqlAlchemyStore` & `handlers.py` (superseding `mlflow_fast`):**
   - **`runs/search`:** Compile MLflow filter ASTs (`attributes.*`, `metrics.*`, `params.*`, `tags.*`) and `order_by` clauses directly into parameterized Core SQL joining `latest_metrics`/`params`/`tags` only for referenced keys, eliminating the stock ORM fallback. Bulk-fetch `latest_metrics` (excluding `system/*` unless requested), `params`, and `tags` in 3 `WHERE run_uuid = ANY(:ids)` queries + `orjson` serialization.
   - **`experiments/search`:** Single SQL query joining `experiments` + `experiment_tags` (`1,833 ms → <20 ms`).
   - **`runs/get`:** Bulk SQL + optional query parameter `exclude_system_metrics=true` (used by UI Overview tab; System Metrics tab fetches `system/*` lazily), cutting heavy-run payload from `1,647 KB` to `<40 KB`.
   - **`metrics/get-history` & `get-history-bulk`:** Direct `psycopg`/Core SQL query using `(run_uuid, key, step)` with streaming `orjson` response.
3. **HTTP Compression & Immutable Caching Middleware:**
   - Enable `zstd` / `gzip` response compression (level 1–3 for dynamic JSON, pre-compressed `.gz`/`.br` for static UI assets) in Flask/Gunicorn or front-end reverse proxy (Caddy/nginx). Cuts API payloads **6–15×** and UI JS/CSS **3–6.5×**.
   - Add `ETag` + `Cache-Control: private, max-age=3600` and a bounded in-process LRU cache (e.g., 512 MB) keyed by `(run_uuid, key, max_points)` for runs whose `status IN ('FINISHED', 'FAILED', 'KILLED')` (immutable metric histories).

---

### Phase 2: Columnar Cold Tier & Pre-Downsampled Metric Pyramids (267 GB → <10 GB PG, <50 ms charts)

**Why:** Even with a `(run_uuid, key, step)` index, keeping 711M rows of historical `FINISHED` runs inside Postgres B-trees wastes ~260 GB of disk and guarantees the working set never fits in RAM.

1. **Per-run Parquet + LTTB Rollup Sidecar Format:**
   - Background compactor job (`mlflow-compact-metrics`) periodically selects `FINISHED`/`FAILED`/`KILLED` runs older than `T` (e.g., 2 hours) that are not yet archived:
     1. Reads `(key, step, timestamp, value, is_nan)` from Postgres sorted by `(key, step, timestamp)`.
     2. Writes an immutable **Zstd-compressed Parquet file** (`metrics_raw.parquet`, dictionary-encoded `key`, row-group stats on `key` and `step` for predicate pushdown) under `<archive_root>/<experiment_id>/<run_uuid>/`.
     3. Computes **LTTB (Largest-Triangle-Three-Buckets)** downsampled pyramids at `256` and `1,024` points per `key` (preserving first/last points, min/max spikes, and exact NaN markers) and writes `metrics_lttb.parquet` (typically `<50 KB` per run!).
     4. Atomically inserts a row into `run_metric_archives (run_uuid, format_version, raw_uri, lttb_uri, row_count, archived_at)` and deletes the run's rows from Postgres `metrics` in batches (`latest_metrics` stays in Postgres untouched!).
   - **Expected footprint:** 711M rows (`267 GB` in PG) → **~5–10 GB** total in Parquet Zstd (~30–50× smaller). Active Postgres `metrics` drops to **<10 GB** (`RUNNING` runs only), fitting 100% in `shared_buffers`.
2. **Transparent Read Path (Zero API / Client Changes):**
   - `get_metric_history` / `get_metric_history_bulk` / `get_metric_history_bulk_interval` check `run_metric_archives`:
     - **Archived runs + `max_results <= 1024` (UI Charts):** Read `metrics_lttb.parquet` via PyArrow/DuckDB (or in-memory LRU) → **<10 ms** for 10 runs × 5 keys!
     - **Archived runs + full history / zoomed step range:** Predicate-pushdown read on `metrics_raw.parquet` by `key` + `step BETWEEN [start, end]` → **<30 ms**!
     - **Active `RUNNING` runs:** Read directly from the now-tiny Postgres `metrics` table via `idx_metrics_run_key_step`.
   - **Safety:** During rollout, run in dual-mode (`delete_from_pg=false`) first to verify byte-for-byte parity between Postgres and Parquet reads before enabling deletion.
3. **Optional Telemetry Guardrail (Zero Breaking Changes):**
   - Add an optional server config `MLFLOW_SYSTEM_METRICS_AGGREGATE_RANKS=true` (or lightweight client logger update) so multi-node `system/rank_*` telemetry aggregates per-node or logs at reduced frequency instead of creating 9,600+ distinct keys per run.

---

### Phase 3: Artifact Storage, Deduplication & Compression — Xet vs. Local CAS + Zstd

Grounded in the production `/mlflow/artifacts` breakdown (`360.03 GB`: **93.8% `.npy`**, **4.5% `.safetensors`/`.pt`**, **1.5% `.png` across 82.9% of inodes**):

#### Format Comparison

| Criterion | Whole-File / Fixed-Chunk CAS + Zstd | **Xet (`xet-core` / `hf_xet` CDC CAS)** |
|---|---|---|
| **Deduplication granularity** | Whole-file (SHA-256) or fixed 4 MB chunks | Content-defined chunking (CDC, ~64 KB avg) packed into 64 MB immutable `xorb`s |
| **Savings on current `.npy` (93.8% of bytes)** | **~12–20×** (collapses identical `368.6 MB` `labels.npy` + Zstd compresses `labels.npy` 143× and `pred.npy` 4.3×) | **~12–20×** (similar on whole-file duplicates; slightly better if `.npy` arrays share partial slices) |
| **Savings on `.safetensors`/`.pt` checkpoints (4.5% today, growing)** | Deduplicates identical checkpoints (`1.98 GB × 3`), **no** sub-file dedup across fine-tuned checkpoints | **Strong win** if storing many incremental/LoRA/partial-update checkpoints (byte-shifted sub-file dedup + BG4/LZ4 byte-grouping for float16/bf16 weights) |
| **Operational complexity (self-hosted VM)** | **Very low:** pure Python (`zstandard` + `hashlib`), local disk or GCS prefix, no extra daemon | **Medium–High:** requires `xet-core` Rust bindings + self-hosted CAS/xorb server or GCS-backed xorb store; ecosystem is primarily tuned for HF Hub |
| **Small-file `.png` inode reduction (163k files)** | Easy with optional CAS packfiles / tar-index | Built-in (`xorb` packing collapses many small files into 64 MB blocks) |
| **Backward compatibility with `/mlflow/artifacts`** | 100% via transparent `CasArtifactRepository` | 100% via transparent `CasArtifactRepository` |

#### Recommended Decision: Transparent `CasArtifactRepository` with Pluggable Xet Backend
Implement a new artifact repository wrapper (`mlflow/store/artifact/cas_artifact_repo.py`, registered in `artifact_repository_registry.py`) enabled on the server (`--serve-artifacts`):
1. **100% Backward-Compatible Read Path:**
   - When `download_file(path)` or `list_artifacts(path)` is called:
     - If `<artifact_root>/<path>` exists as a regular legacy file → serve directly (zero changes to existing runs).
     - If `<artifact_root>/<path>.cas.json` pointer exists → transparently fetch chunks from the CAS backend, decompress, and stream exact original bytes to the client.
   - Existing client code (`mlflow.artifacts.download_artifacts`, `np.load`, `torch.load`) sees the exact original filename and byte stream.
2. **Write Path (Zero Client Logging Changes):**
   - New uploads arriving via `--serve-artifacts` are hashed, deduplicated, and compressed automatically on the server before writing a tiny `.cas.json` manifest at the run's artifact path.
   - **Stage 3A (Immediate, high-ROI):** Ship the **SHA-256 + Zstd-3 local/GCS CAS backend** first. On current production data, this immediately collapses duplicate `labels.npy` and `.safetensors` and compresses `.npy` payloads, reducing `360 GB → ~15–30 GB` with zero extra infrastructure daemons.
   - **Stage 3B (Follow-up when checkpoint volume grows):** Plug **`xet-core` CDC + BG4/LZ4** into the same `CasChunkBackend` interface if model checkpoints (`.safetensors`/`.pt`) become a significant share of MLflow artifacts (today BOTANIC checkpoints live in `gs://jean-test-pretraining`, not MLflow) or if we want `xorb` packing for the 163k `.png` files.
3. **Optional Offline Backfill:** A safe, resumable CLI (`mlflow-cas-migrate --dry-run`) can deduplicate historical `/mlflow/artifacts` files in place (verify SHA-256 round-trip before replacing raw file with `.cas.json`), reclaiming ~330 GB on `mlflow-server` without changing any run URI.

---

### Phase 4: UI Responsiveness Improvements

**Target files:** `mlflow/server/handlers.py`, `mlflow/server/js/src/experiment-tracking/components/runs-compare/RunsCompare.tsx`, `mlflow/server/js/src/experiment-tracking/components/run-page/RunViewMetricCharts.tsx`.

1. **Batched Multi-Metric Chart Endpoint (`POST /ajax-api/2.0/mlflow/metrics/get-history-multi`):**
   - Accepts `{run_ids: [...], metric_keys: [...], max_points: 1000, x_range?: [min_step, max_step]}` and returns all series in **1 compressed HTTP response** instead of `N` parallel `get-history-bulk-interval` requests.
   - Eliminates browser 6-connection head-of-line blocking and cuts the 5-chart × 5-run Charts tab from **>25s (with timeouts)** to **<300 ms**.
2. **Server-Side LTTB Downsampling (`max_points=1000` default vs. `25,000`):**
   - Rendering 25,000 SVG/Plotly points × 10 runs stalls the browser main thread. Defaulting to `1,000` visually faithful LTTB points per series (with automatic server refetch on zoom into `[x_min, x_max]`) cuts both wire payload and browser render time by **~25×**.
3. **Lazy `system/*` Metrics Loading:**
   - Pass `exclude_system_metrics=true` on `runs/search` and `runs/get` for the main Runs Table and Run Overview; fetch `system/*` only when the user expands the "System Metrics" section.
4. **Static Bundle Compression & Caching:**
   - Serve pre-compressed `.br` / `.gz` for `main.*.js` and `main.*.css` (`3.23 MB → ~850 KB`), keeping `Cache-Control: public, max-age=2419200, immutable`.

---

## 5. Why Not a Full Rust Rewrite (and the Rust Sidecar Escape Hatch)

A full Rust rewrite of MLflow is **not** recommended because it would spend months replacing the wrong 5% of the latency stack:
- **~90–95% of measured latency is storage/query layout and wire bloat**, not Python CPU:
  - A Rust server issuing the same queries against the unindexed `165 GB` `metric_pk` B-tree would still hit `2.4 s – 25 s+` and time out under concurrent UI chart loads.
  - Shipping `18.5 MB` uncompressed JSON (`25,000` points × 10 runs) and rendering it in browser SVG/Plotly is a network and client-JS bottleneck, independent of server language.
- **The ~5–10% that *is* Python overhead** (SQLAlchemy ORM hydration, stdlib JSON, compression, Parquet/LTTB) is eliminated inside Python by calling native Rust/C++ libraries directly: `orjson` (Rust), `duckdb`/`pyarrow` (C++), `zstandard` (C), `xet-core` (Rust), and an optional small `pyo3` crate for LTTB downsampling. This captures ~95% of a Rust rewrite's speed while preserving 100% compatibility with MLflow's REST API, auth, UI, Alembic migrations, and upstream merges.

### Targeted Rust Sidecar Escape Hatch (Only If Needed Later)
If, *after* Phases 1–4, high write or read concurrency (e.g., thousands of GPUs calling `log-batch` every second or hundreds of concurrent UI users) ever saturates Gunicorn workers, extract a **small Rust reverse-proxy/sidecar (Axum + SQLx + DataFusion)** in front of MLflow handling **only the 4 hot endpoints** (`runs/search`, `metrics/get-history*`, `runs/log-batch`, and the artifact CAS proxy) while forwarding everything else (auth, model registry, traces, admin) to MLflow.

---

## 6. Backward Compatibility & Client Impact Matrix

| Component | Existing Data / Artifacts | Existing Client Logging (`BOTANIC`, scripts) | Notes |
|---|---|---|---|
| **Legacy `/mlflow/artifacts`** | 100% readable in place | Zero changes | `CasArtifactRepository` falls through to raw files seamlessly |
| **New Artifact Uploads** | Stored in CAS + Zstd | Zero changes (server-side via `--serve-artifacts`) | Clients upload/download normal `.npy`/`.png`/`.json` bytes |
| **Existing PG Runs/Params/Tags** | 100% preserved | Zero changes | Additive indexes only |
| **Existing PG Metric Histories** | 100% preserved (queried via PG or Parquet cold tier) | Zero changes | Identical REST JSON schema for all `/api/2.0/mlflow/*` endpoints |
| **MLflow Python Client (`mlflow` PyPI)** | Compatible with `v2.x` / `v3.x` | Zero required upgrades | Clients automatically benefit from HTTP gzip + faster server |

---

## 7. Zero-Disruption Rollout, Live-Logging Safety & Verification Plan

### Live-Logging & Zero-Disruption Guarantees
Active training jobs on HPG, Seoul, and GCP must **continue logging uninterrupted** throughout every phase, with no required changes to user workflows, URLs, credentials, or SDK versions:
1. **Online-only DB DDL:** All index builds use `CREATE INDEX CONCURRENTLY` (no table write locks; `INSERT`s from `runs/log-batch` continue unhindered). Dropping `metrics_subsample_trash` and `baseline_trash` touches only dead 0-row tables.
2. **Live PG tuning first:** Settings that reload live (`jit = off`, `effective_cache_size`, `work_mem`) are applied via `ALTER SYSTEM` + `SELECT pg_reload_conf()` with zero restart. Raising `shared_buffers` (`8 GB → 16 GB`) requires a single ~5–10 s Postgres restart scheduled in a quiet window (or deferred); standard MLflow client HTTP retries (`MLFLOW_HTTP_REQUEST_MAX_RETRIES`) absorb brief blips automatically.
3. **Blue-green server swap with graceful draining:** Build the new `dotomics/mlflow` container, verify it on a secondary port (e.g., `:5001`) against the live DB in read-only smoke tests, then switch traffic with Gunicorn graceful shutdown (`SIGTERM` finishes in-flight `log-batch` writes before exiting).
4. **Compactor never touches active runs:** Phase 2's compactor strictly selects settled runs (`status IN ('FINISHED', 'FAILED', 'KILLED') AND end_time < now() - interval '2 hours'`). Deletions from Postgres `metrics` run in throttled batches (`10k–50k` rows with short sleeps) so autovacuum and live `INSERT`s never contend for locks or I/O.
5. **Atomic, opt-in artifact backfill:** Legacy `/mlflow/artifacts` files are never modified in place during normal operation; any optional offline backfill writes the CAS blobs and `.cas.json` pointer, verifies SHA-256 round-trip equality, and atomically swaps the file.

### Phased Rollout Order
1. **PR 1 (Phase 1 — Quick Wins):** PG tuning + `CONCURRENTLY` indexes + HTTP gzip/zstd + unified fast SQL (`experiments/search`, filtered/sorted `runs/search`, `runs/get`, `metrics/get-history`) + `FINISHED`-run LRU cache.
2. **PR 2 (Phase 2 — Columnar Cold Tier):** `run_metric_archives` table + Parquet/LTTB compactor (dual-read verification mode first, then PG deletion) + transparent read router.
3. **PR 3 (Phase 4 — UI Batching & LTTB):** `get-history-multi` endpoint + `RunsCompare.tsx` / `RunViewMetricCharts.tsx` batched LTTB + lazy `system/*` tab.
4. **PR 4 (Phase 3 — Artifact CAS):** `CasArtifactRepository` (SHA-256 + Zstd backend + pluggable Xet CDC interface) + opt-in offline backfill CLI.

### Verification & Rollback Gates
- **Automated benchmark suite** (reproducing Section 2.3 against a snapshot or staging clone of `mlflow-server` Postgres) verifying every target SLA in Section 1 before merging each PR.
- **Data parity tests:**
  - Byte-for-byte equality on `CasArtifactRepository` upload/download vs. `LocalArtifactRepository` (including legacy raw files).
  - Exact point-by-point equality on `metrics/get-history` between Postgres and `metrics_raw.parquet` before deleting any compacted PG rows.
- **Rollback:**
  - Phase 1: Purely additive indexes & server code; revert container image with zero DB migration down-steps.
  - Phase 2: Dual-mode keeps PG rows intact until parity is verified; Parquet files can be re-imported into PG if ever needed.
  - Phase 3: Legacy files are untouched until explicit backfill; CAS files can be expanded back to raw files via `mlflow-cas-expand`.
