"""End-to-end warm p50/p95 and parity checks. Only private, synthetic data is accepted."""

# mypy: disallow-untyped-calls=False

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import statistics
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import httpx  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
import orjson  # type: ignore[import-not-found]
import zstandard as zstd  # type: ignore[import-not-found]

from mlflow import MlflowClient
from mlflow.entities import Metric, RunStatus
from mlflow.store.artifact.cas_artifact_repo import CasArtifactRepository
from mlflow.store.artifact.cas_snapshot import snapshot
from mlflow.store.tracking.fast import archive, packed
from mlflow.store.tracking.fast.compact import Compactor
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.utils import fast_blood

from .fixture import CHART_KEYS, HISTORY_SIZE, RUNS, SHORT_KEY, fixture  # noqa: TID252
from .loopback import installed_server, legacy_server, serve  # noqa: TID252
from .postgres import require_fixture  # noqa: TID252
from .validate import validate_points  # noqa: TID252

Json = dict[str, Any]
Route = tuple[str, str, Json]
Reply = tuple[bytes, str]
Chart = dict[tuple[str, str], list[Json]]

_API = "/api/2.0/mlflow/"
_AJAX = "/ajax-api/2.0/mlflow/metrics/"
_SEARCH: Json = {"experiment_ids": ["219"], "max_results": 100}
_READS: dict[str, Route] = {
    "experiments": ("POST", _API + "experiments/search", {"max_results": 300}),
    "runs": ("POST", _API + "runs/search", _SEARCH),
    "filtered": (
        "POST",
        _API + "runs/search",
        {**_SEARCH, "filter": "attributes.status = 'FINISHED'"},
    ),
    "sorted": ("POST", _API + "runs/search", {**_SEARCH, "order_by": ["metrics.`val/loss` ASC"]}),
    "full_run": ("GET", _API + "runs/get", {"run_id": RUNS[0]}),
    "overview": ("GET", _API + "runs/get", {"run_id": RUNS[0], "exclude_system_metrics": "true"}),
    "history": ("GET", _API + "metrics/get-history", {"run_id": RUNS[0], "metric_key": SHORT_KEY}),
    "full_history": (
        "GET",
        _API + "metrics/get-history",
        {"run_id": RUNS[0], "metric_key": CHART_KEYS[0]},
    ),
    "bulk": (
        "GET",
        _AJAX + "get-history-bulk",
        {"run_id": RUNS[:2], "metric_key": CHART_KEYS[1], "max_results": 25000},
    ),
    "interval": (
        "GET",
        _AJAX + "get-history-bulk-interval",
        {
            "run_ids": RUNS,
            "metric_key": CHART_KEYS[0],
            "max_results": 2500,
        },
    ),
}
_MULTI: Route = (
    "POST",
    _AJAX + "get-history-multi",
    {
        "run_ids": RUNS[:5],
        "metric_keys": list(CHART_KEYS),
        "max_points": 1000,
    },
)
_OLD_CHARTS: list[Route] = [
    (
        "GET",
        _AJAX + "get-history-bulk-interval",
        {
            "run_ids": RUNS[:5],
            "metric_key": key,
            "max_results": 1000,
        },
    )
    for key in CHART_KEYS
]


def _fetch(client: httpx.Client, route: Route) -> Reply:
    method, path, args = route
    kwargs = {"params": args} if method == "GET" else {"json": args}
    with client.stream(method, path, **kwargs) as res:
        data = b"".join(res.iter_raw())
        if res.status_code != 200:
            raise RuntimeError(f"{path} returned {res.status_code}: {data[:500]!r}")
        return data, res.headers.get("content-encoding", "identity")


def _decode(result: Reply) -> Json:
    data, encoding = result
    if encoding == "zstd":
        data = zstd.ZstdDecompressor().decompress(data)
    if encoding == "gzip":
        data = gzip.decompress(data)
    payload: Json = orjson.loads(data)
    return payload


def _summary(samples: list[float]) -> Json:
    return {
        "p50_ms": round(statistics.median(samples), 3),
        "p95_ms": round(sorted(samples)[math.ceil(len(samples) * 0.95) - 1], 3),
        "ms": [round(x, 3) for x in samples],
    }


def _measure(
    fn: Callable[[], list[Reply]], repeats: int, *, legacy_single: bool = False
) -> tuple[Json, list[Json]]:
    def canonical(replies: list[Reply]) -> bytes:
        responses = [_normalize(_decode(r)) for r in replies]
        if legacy_single:
            # 3.1.0 uses an unordered SQL query for the single-history route.
            # Keep duplicates and all fields. Never reorder any newer history,
            # any other route or the series used to validate plotted data.
            for payload in responses:
                payload["metrics"].sort(key=lambda p: (p["timestamp"], p["step"], p["value"]))
        encoded: bytes = orjson.dumps(responses, option=orjson.OPT_SORT_KEYS)
        return encoded

    samples = []
    start = perf_counter()
    result = fn()  # One warm-up. Exclude client decompression and validation from timings.
    first_ms = round(1000 * (perf_counter() - start), 3)
    expected = canonical(result)
    for _ in range(repeats):
        start = perf_counter()
        replies = fn()
        samples.append(1000 * (perf_counter() - start))
        if replies != result:
            # Compression may include timestamps. Some arrays are semantically unordered.
            assert canonical(replies) == expected, "Response changed between trials"
    return {
        **_summary(samples),
        "first_ms": first_ms,
        "decoded_sha256": hashlib.sha256(expected).hexdigest(),
        "bytes": sum(len(reply[0]) for reply in result),
        "encoding": result[0][1],
        "requests": len(result),
    }, [_decode(r) for r in result]


def _normalize(data: Json) -> Json:
    for run in data.get("runs", [data["run"]] if "run" in data else []):
        for name in ("params", "tags", "metrics"):
            run.get("data", {}).get(name, []).sort(key=lambda entry: entry["key"])
    return data


def _check_chart(replies: list[Json]) -> Chart:
    points: Chart = {}
    for reply in replies:
        for point in reply["metrics"]:
            points.setdefault((point["run_id"], point["key"]), []).append(point)
    assert len(points) == 25
    for series in points.values():
        assert len(series) == 1000
        assert series[0]["step"] == 0 and series[-1]["step"] == HISTORY_SIZE - 1
        assert all(a["step"] < b["step"] for a, b in zip(series, series[1:]))
    return points


def _read_pass(client: httpx.Client, phase: str, repeats: int, expected: Json) -> Json:
    results = {}
    routes = (
        _READS
        if phase != "snapshots"
        else {name: _READS[name] for name in ("history", "full_history", "bulk", "interval")}
    )
    for name, route in routes.items():

        def read(current: Route = route) -> list[Reply]:
            return [_fetch(client, current)]

        timing, (payload,) = _measure(read, repeats)
        if name in ("full_history", "bulk"):
            assert len(payload["metrics"]) == HISTORY_SIZE
            validate_points(payload["metrics"], RUNS[0])
        if name == "interval":
            validate_points(payload["metrics"])
        if name == "overview":
            metrics = payload["run"]["data"]["metrics"]
            assert len(metrics) == (9615 if phase == "stock" else 6)
        elif phase == "stock":
            expected[name] = _normalize(payload)
        elif _normalize(payload) != expected[name]:
            raise AssertionError(f"{name} returned a different payload in {phase}")
        results[name] = timing
        print(phase, name, timing["p95_ms"], timing["bytes"], flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:

        def charts() -> list[Reply]:
            if phase == "stock":
                return list(pool.map(lambda route: _fetch(client, route), _OLD_CHARTS))
            return [_fetch(client, _MULTI)]

        results["charts"], replies = _measure(charts, repeats)
        points = _check_chart(replies)
        for reply in replies:
            validate_points(reply["metrics"])
        if phase == "hot":
            expected["charts"] = points
        if phase == "snapshots":
            assert points == expected["charts"]
        print(phase, "charts", results["charts"]["p95_ms"], results["charts"]["bytes"], flush=True)
    return results


def _write_pass(
    url: str, reader: httpx.Client, phase: str, *, concurrent: bool, count: int = 100
) -> Json:
    """Use the unmodified SDK. Compare serial logging with concurrent chart requests."""
    sdk = MlflowClient(tracking_uri=url)
    rid = sdk.create_run("0", run_name="writer-" + phase).info.run_id
    latencies: list[float] = []
    chart_ms: list[float] = []
    with ThreadPoolExecutor(max_workers=5) as pool:

        def start_charts() -> list[Future[Reply]]:
            paths = _OLD_CHARTS if phase == "stock" else [_MULTI]
            return [pool.submit(_fetch, reader, route) for route in paths]

        def check_charts() -> None:
            replies = [f.result() for f in futures]
            chart_ms.append(1000 * (perf_counter() - chart_start))
            _check_chart([_decode(reply) for reply in replies])

        chart_start = perf_counter()
        futures = start_charts() if concurrent else []
        for batch in range(count):
            metrics = [
                Metric(f"live/{i}", batch / 17.0, 1700100000000 + batch, batch) for i in range(10)
            ]
            start = perf_counter()
            sdk.log_batch(rid, metrics=metrics)
            latencies.append(1000 * (perf_counter() - start))
            if futures and all(f.done() for f in futures):
                check_charts()
                chart_start = perf_counter()
                futures = start_charts()
        if futures:
            check_charts()
    sdk.set_terminated(rid)
    for i in range(10):
        actual = sdk.get_metric_history(rid, f"live/{i}")
        assert [(m.step, m.timestamp, m.value.hex()) for m in actual] == [
            (j, 1700100000000 + j, (j / 17.0).hex()) for j in range(count)
        ]
    return {
        **_summary(latencies),
        "points_verified": 10 * count,
        "concurrent_charts_ms": [round(x, 3) for x in chart_ms],
    }


def _tree_bytes(directory: Path) -> int:
    return sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())


def _archive(store: SqlAlchemyStore, root: Path) -> Json:
    job = Compactor(store.engine, root)
    start = perf_counter()
    exported = {rid: job.export(rid) for rid in RUNS}
    export_seconds = perf_counter() - start
    start = perf_counter()
    for rid in RUNS:
        assert job.verify(rid) == exported[rid]
    return {
        "rows_verified": sum(exported.values()),
        "export_s": round(export_seconds, 3),
        "verify_s": round(perf_counter() - start, 3),
        "bytes": _tree_bytes(root),
        "raw_parquet_bytes": sum(p.stat().st_size for p in root.rglob("metrics_raw.parquet")),
        "pyramid_bytes": sum(p.stat().st_size for p in root.rglob("metrics_lttb.parquet")),
        "parquet_sha256": {
            f"{path.parent.parent.name}/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*.parquet")
        },
    }


def _artifacts(root: Path) -> Json:
    raw = root / "raw"
    raw.mkdir()
    labels = np.repeat(np.arange(256, dtype="<i4"), 8192)
    for run in range(8):
        np.save(raw / f"labels-{run}.npy", labels, allow_pickle=False)
    np.save(raw / "noise.npy", np.random.default_rng(42).bytes(2**20), allow_pickle=False)
    repo = CasArtifactRepository(raw.as_uri(), root / "cas")
    start = perf_counter()
    assert len(list(snapshot(repo, "export"))) == 9
    elapsed = perf_counter() - start
    assert len(list(snapshot(repo, "verify"))) == 9
    copy = root / "expanded"
    assert len(list(snapshot(repo, "expand", copy))) == 9
    for f in raw.iterdir():
        assert f.read_bytes() == (copy / f.name).read_bytes()
    return {
        "original_bytes": _tree_bytes(raw),
        "snapshot_bytes": _tree_bytes(repo.root),
        "files_verified": 9,
        "expanded_sha256": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in copy.iterdir()
        },
        "blobs": len(list(repo.root.rglob("*.zst"))),
        "export_s": round(elapsed, 3),
    }


def _build_info(wheel: Path) -> Json:
    """Fingerprint the actual package and check that its UI is the one being measured."""
    prefix = "mlflow/server/js/build/"
    root = Path(prefix)
    ui = hashlib.sha256()
    with zipfile.ZipFile(wheel) as archive_file:
        files = sorted(name for name in archive_file.namelist() if name.startswith(prefix))
        assert files and len(files) == len(set(files))
        assert files == sorted(p.as_posix() for p in root.rglob("*") if p.is_file())
        for name in files:
            data = archive_file.read(name)
            assert Path(name).read_bytes() == data
            ui.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    req = Path(__file__).with_name("requirements")
    return {
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "wheel_bytes": wheel.stat().st_size,
        "ui_sha256": ui.hexdigest(),
        "ui_files": len(files),
        "requirements_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*sorted(req.glob("*.txt")), Path("mlflow/server/js/yarn.lock")]
        },
    }


def _assets(client: httpx.Client) -> dict[str, int]:
    result = {}
    for encoding in ("identity", "br", "zstd", "gzip"):
        size = 0
        for kind in ("js", "css"):
            (path,) = Path(f"mlflow/server/js/build/static/{kind}").glob(f"main.*.{kind}")
            target = f"/static-files/static/{kind}/{path.name}"
            with client.stream("GET", target, headers={"Accept-Encoding": encoding}) as response:
                response.raise_for_status()
                assert response.headers.get("content-encoding", "identity") == encoding
                size += sum(len(part) for part in response.iter_raw())
        result[encoding] = size
    return result


def _clear_charts() -> None:
    archive._digests.clear()
    archive._samples.clear()
    archive._cached_series.cache_clear()
    archive._check_file.cache_clear()
    packed._recent.clear()


def _ui(
    url: str,
    repeats: int,
    browser: str,
    phase: str,
    append: Callable[[int], int] | None = None,
    *,
    fresh: bool = False,
) -> Json:
    from .browser import browser_pass  # noqa: TID252

    # Earlier API calls overlap the browser's first selection. Clear server
    # chart caches so first_view_ms includes all 25 misses. The OS and
    # PostgreSQL page caches stay warm.
    _clear_charts()
    timing = browser_pass(
        url,
        repeats,
        browser,
        fast=phase not in ("stock", "legacy"),
        profile_pages=not fresh and phase in ("stock", "snapshots"),
        append=append,
        # Recheck every snapshot on every fresh-context trial. The old
        # server has no equivalent cache. Neither test clears OS page caches.
        before_view=_clear_charts if fresh and phase == "snapshots" else None,
        fresh=fresh,
        legacy=phase == "legacy",
    )
    timing.update(_summary(timing["ms"]))
    timing["zoom"] = _summary(timing.pop("zoom_ms"))
    if pages := timing["fresh_pages"]:
        for name in ("overview", "system"):
            timing[name] = _summary([page[f"{name}_ms"] for page in pages])
    print(
        "browser",
        phase + (" fresh" if fresh else ""),
        timing["p95_ms"],
        "zoom",
        timing["zoom"]["p95_ms"],
        flush=True,
    )
    return timing


def _running(
    store: SqlAlchemyStore, url: str, reader: httpx.Client, repeats: int, browser: str | None
) -> Json:
    """Force live signature checks and log through the SDK throughout the browser test."""
    require_fixture(store.db_uri)
    if not url.startswith("http://127.0.0.1:"):
        raise ValueError("This benchmark requires its private test server.")
    sdk = MlflowClient(tracking_uri=url)
    writer_id = sdk.create_run("0", run_name="writer-running").info.run_id
    done = threading.Event()
    started = threading.Event()
    latencies: list[float] = []

    def log() -> None:
        while not done.is_set():
            step = len(latencies)
            start = perf_counter()
            sdk.log_metric(
                writer_id, "continuous", step / 37, timestamp=1700000000000 + step, step=step
            )
            latencies.append(1000 * (perf_counter() - start))
            started.set()
            done.wait(0.1)

    try:
        # Keep the original timestamps on this private clone, changing only
        # run status. The independent writer never alters the measured curves.
        for rid in RUNS:
            store.update_run_info(rid, RunStatus.RUNNING, None, None)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(log)
            try:
                assert started.wait(timeout=10)
                timing, replies = _measure(lambda: [_fetch(reader, _MULTI)], repeats)
                _check_chart(replies)
                result = {"charts": timing}
                if browser:
                    result["browser"] = _ui(url, repeats, browser, "running")
            finally:
                done.set()
                future.result()
        sdk.set_terminated(writer_id)
        assert [
            (m.step, m.timestamp, m.value.hex())
            for m in sdk.get_metric_history(writer_id, "continuous")
        ] == [(j, 1700000000000 + j, (j / 37).hex()) for j in range(len(latencies))]
        result["writer"] = {**_summary(latencies), "points_verified": len(latencies)}
        return result
    finally:
        for rid in RUNS:
            store.update_run_info(rid, RunStatus.FINISHED, None, None)


def _fixed_load(
    http: httpx.Client,
    sdk: MlflowClient,
    fast: bool,
    groups: int,
    *,
    cold: bool = False,
    chart_sha256: str | None = None,
) -> tuple[str, Json]:
    """One chart group and ten log batches per half second."""
    rid = sdk.create_run("0", run_name="paced-writer").info.run_id
    sdk.log_param(rid, "mode", str(fast))
    paths = [_MULTI] if fast else _OLD_CHARTS
    written = []
    late = []

    with ThreadPoolExecutor(max_workers=5) as requests, ThreadPoolExecutor(1) as charts:

        def read() -> float:
            if cold:
                # The previous group has finished. Clear the host's caches
                # outside the timing interval and before issuing this group.
                archive._samples.clear()
                packed._recent.clear()
            start = perf_counter()
            replies = [requests.submit(_fetch, http, path) for path in paths]
            received = [f.result() for f in replies]
            ms = (perf_counter() - start) * 1000
            payloads = [_decode(reply) for reply in received]
            _check_chart(payloads)
            if chart_sha256 is not None:
                # Match _measure's canonical bytes outside the timed interval.
                encoded = orjson.dumps(payloads, option=orjson.OPT_SORT_KEYS)
                assert hashlib.sha256(encoded).hexdigest() == chart_sha256
            return ms

        read()
        epoch = perf_counter() + 0.1

        def run_charts() -> list[float]:
            elapsed = []
            for group in range(groups):
                time.sleep(max(0, epoch + 0.5 * group - perf_counter()))
                elapsed.append(read())
            return elapsed

        future = charts.submit(run_charts)
        for index in range(groups * 10):
            data = [
                Metric(f"paced/{k}", index / 37, 1700100000000 + index, index) for k in range(10)
            ]
            target = epoch + 0.01 + 0.05 * index
            time.sleep(max(0, target - perf_counter()))
            start = perf_counter()
            sdk.log_batch(rid, metrics=data)
            end = perf_counter()
            written.append((end - start) * 1000)
            late.append((end - target) * 1000)
        reads = future.result()
    sdk.set_terminated(rid)
    return rid, {
        "write": _summary(written),
        "scheduled_to_ack": _summary(late),
        "charts": _summary(reads),
        "requests_per_chart_group": len(paths),
    }


def _verify_load(store: SqlAlchemyStore, measurements: Json, runs: Json, groups: int) -> None:
    assert os.environ["MLFLOW_FAST_READS"] == "false"
    for mode, rid in runs.items():
        for k in range(10):
            actual = store.get_metric_history(rid, f"paced/{k}")
            assert [(p.step, p.timestamp, p.value.hex()) for p in actual] == [
                (i, 1700100000000 + i, (i / 37).hex()) for i in range(groups * 10)
            ]
        measurements[mode]["points_verified"] = groups * 100


def _cold_load(store: SqlAlchemyStore, url: str, http: httpx.Client, groups: int) -> Json:
    """Compare equal chart and logging loads with server sample caches cleared every time."""
    require_fixture(store.db_uri)
    assert url.startswith("http://127.0.0.1:") and str(http.base_url).rstrip("/") == url
    measurements = {}
    runs = {}
    with patch.dict(os.environ):
        os.environ.pop("MLFLOW_FAST_ARCHIVE_ROOT", None)
        sdk = MlflowClient(tracking_uri=url)
        for mode in ("stock", "hot"):
            os.environ["MLFLOW_FAST_READS"] = str(mode == "hot")
            run, stats = _fixed_load(http, sdk, mode == "hot", groups, cold=True)
            measurements[mode] = stats
            runs[mode] = run
            print("Cold", mode, "log_batch p95", stats["write"]["p95_ms"], flush=True)
    _verify_load(store, measurements, runs, groups)
    return measurements


def _installed_load(
    store: SqlAlchemyStore, root: Path, groups: int, python: str, *, threads: int = 1
) -> Json:
    """Compare equal offered loads and read back with accelerators off after both exits."""
    measurements = {}
    runs = {}
    for mode in ("stock", "hot"):
        with installed_server(
            python, store.db_uri, root / mode, "gunicorn", mode == "hot", threads=threads
        ) as (http, sdk):
            rid, stats = _fixed_load(http, sdk, mode == "hot", groups)
            measurements[mode] = stats
            runs[mode] = rid
            print("Gunicorn", threads, mode, "log_batch p95", stats["write"]["p95_ms"], flush=True)
    _verify_load(store, measurements, runs, groups)
    return measurements


def _changing(store: SqlAlchemyStore, url: str, repeats: int, browser: str) -> Json:
    """Append to every curve before every chart and verify rollback through stock reads."""
    require_fixture(store.db_uri)
    if not url.startswith("http://127.0.0.1:"):
        raise ValueError("This benchmark requires its private test server.")
    sdk = MlflowClient(tracking_uri=url)
    ids = RUNS[1:]
    for rid in ids:
        store.update_run_info(rid, RunStatus.RUNNING, None, None)
    batches = []

    def append(iteration: int) -> int:
        step = HISTORY_SIZE + iteration
        for rid in ids:
            timestamp = 1700000000000 + step * 30 + int(rid, 16)
            start = perf_counter()
            sdk.log_batch(
                rid,
                metrics=[Metric(key, step / 8192, timestamp, step) for key in CHART_KEYS],
            )
            batches.append(1000 * (perf_counter() - start))
        return step

    with patch.dict(os.environ, {"MLFLOW_FAST_READS": "true"}):
        timing = _ui(url, repeats, browser, "changing", append)
    verified = 0
    with patch.dict(os.environ, {"MLFLOW_FAST_READS": "false"}):
        # Check the tail via the unmodified reader after disabling acceleration.
        for rid in ids:
            for key in CHART_KEYS:
                data = store.get_metric_history(rid, key)
                assert len(data) == HISTORY_SIZE + repeats + 1
                for step in range(HISTORY_SIZE, len(data)):
                    point = data[step]
                    assert point.step == step and point.value.hex() == (step / 8192).hex()
                    assert point.timestamp == 1700000000000 + step * 30 + int(rid, 16)
                    verified += 1
    return {"browser": timing, "writer": {**_summary(batches), "points_verified": verified}}


def _legacy_pass(python: str, uri: str, work: Path, repeats: int, browser: str | None) -> Json:
    """The published 3.1.0 server, with its own UI, schema and pre-index query plans."""
    results: Json = {}
    with (
        legacy_server(python, uri, work) as url,
        httpx.Client(
            base_url=url, trust_env=False, headers={"Accept-Encoding": "zstd, gzip"}, timeout=60
        ) as client,
    ):
        for name, route in _READS.items():
            if name == "overview":
                continue

            def read(current: Route = route) -> list[Reply]:
                return [_fetch(client, current)]

            timing, (payload,) = _measure(
                read, repeats, legacy_single=name in ("history", "full_history")
            )
            if name == "interval":
                # 3.1.0 includes one more point per run than the fork's NTILE sampler.
                points = payload["metrics"]
                assert len(points) == 25010
                timing["selected_sha256"] = validate_points(points)
            results[name] = timing
            print("legacy", name, timing["p95_ms"], timing["bytes"], flush=True)
        if browser:
            results["browser"] = _ui(url, repeats, browser, "legacy", fresh=True)
    return results


def _check_legacy(legacy: Json, expected: Json) -> None:
    for name in _READS:
        if name in ("interval", "overview"):
            continue
        payload = orjson.loads(orjson.dumps(expected[name]))
        # Newer upstream adds the default workspace and empty model output
        # records to these lists. Do not ignore other schema or data changes.
        for experiment in payload.get("experiments", []):
            assert experiment.pop("workspace") == "default"
        for run in payload.get("runs", []):
            assert run.pop("outputs") == {}
        digest = hashlib.sha256(orjson.dumps([payload], option=orjson.OPT_SORT_KEYS)).hexdigest()
        assert digest == legacy[name]["decoded_sha256"], f"Different {name} data on 3.1.0"


def _paired(client: httpx.Client, repeats: int) -> Json:
    """Compare engines in the same process, alternating which engine goes first.

    Only used by the private fixture between workloads, with no background
    writer and no outstanding request. Both use the same read-only SQL path.
    """
    assert str(client.base_url).startswith("http://127.0.0.1:")
    assert os.environ["MLFLOW_FAST_READS"] == "True"
    assert not os.environ.get("MLFLOW_FAST_ARCHIVE_ROOT")
    module = os.environ["MLFLOW_FAST_BLOOD_MODULE"]
    ops = ("python", "blood")
    routes: dict[str, Route] = {
        **_READS,
        "charts": _MULTI,
        "columns": ("POST", _MULTI[1], {**_MULTI[2], "format": "columns"}),
        "zoom": (
            "POST",
            _MULTI[1],
            {
                **_MULTI[2],
                "metric_keys": [CHART_KEYS[0]],
                "x_range": [3800, 10523],
                "max_points": 25000,
                "detail_offset": 0,
                "format": "columns",
            },
        ),
    }
    observed = {}
    for name, route in routes.items():
        operation = (
            "page"
            if name in {"experiments", "runs", "filtered", "sorted", "full_run", "overview"}
            else "render"
        )
        samples: dict[str, list[float]] = {op: [] for op in ops}
        expected = ""
        for trial in range(repeats + 1):
            for op in ops if trial % 2 == 0 else ops[::-1]:
                with patch.dict(
                    os.environ, {"MLFLOW_FAST_BLOOD_MODULE": module if op == "blood" else ""}
                ):
                    assert fast_blood.available() == (op == "blood")
                    # All charts, including the first after a switch, must
                    # read and sample the full input with their own engine.
                    _clear_charts()
                    before = fast_blood.counters()
                    start = perf_counter()
                    response = _fetch(client, route)
                    elapsed = 1000 * (perf_counter() - start)
                    after = fast_blood.counters()
                    if op == "blood":
                        assert after[operation] > before.get(operation, 0), name
                    else:
                        assert before == after, name
                    raw = orjson.dumps([_normalize(_decode(response))], option=orjson.OPT_SORT_KEYS)
                    digest = hashlib.sha256(raw).hexdigest()
                    if not expected:
                        expected = digest
                    assert digest == expected, f"Alternating engines changed {name}"
                    if trial:
                        samples[op].append(elapsed)
        pair = {op: _summary(samples[op]) for op in ops}
        print("paired", name, *(pair[op]["p95_ms"] for op in ops), flush=True)
        observed[name] = {**pair, "decoded_sha256": expected}
    _clear_charts()
    return observed


def benchmark(
    root: Path, repeats: int, small: bool, assets: bool, browser: str | None = None
) -> Json:
    blood = os.environ.get("MLFLOW_FAST_BLOOD_MODULE")
    if blood:
        start = perf_counter()
        if not fast_blood.available():
            raise ValueError("The configured module is unavailable")
        compile_ms = (perf_counter() - start) * 1000
        before = fast_blood.counters()
    report: Json = {
        "repetitions": repeats,
        "small": small,
        "fixture_sha256": hashlib.sha256(
            Path(__file__).with_name("fixture.py").read_bytes()
        ).hexdigest(),
        "system": [
            platform.system(),
            platform.release(),
            platform.machine(),
            platform.python_version(),
        ],
        "versions": {
            p: version(p)
            for p in (
                "mlflow",
                "flask",
                "werkzeug",
                "alembic",
                "sqlalchemy",
                "orjson",
                "numpy",
                "pyarrow",
                "zstandard",
                "psycopg2-binary",
                "httpx",
            )
        },
        "artifacts": _artifacts(root),
    }
    if wheel_file := os.environ.get("MLFLOW_TEST_WHEEL_FILE"):
        report["build"] = _build_info(Path(wheel_file))
    expected: Json = {}

    def before_index(uri: str) -> None:
        if python := os.environ.get("MLFLOW_TEST_310_PYTHON"):
            report["legacy"] = _legacy_pass(python, uri, root / "legacy", repeats, browser)

    with (
        fixture(small, repeats, before_index=before_index) as (store, indexes),
        serve(store, root / "proxied") as url,
        httpx.Client(
            base_url=url, trust_env=False, headers={"Accept-Encoding": "zstd, gzip"}, timeout=60
        ) as client,
    ):
        report["database"] = indexes
        os.environ.pop("MLFLOW_FAST_ARCHIVE_ROOT", None)
        os.environ.pop("MLFLOW_FAST_CAS_ROOT", None)
        for phase in ("stock", "hot", "snapshots"):
            os.environ["MLFLOW_FAST_READS"] = str(phase != "stock")
            if phase == "snapshots":
                report["archive"] = _archive(store, root / "metrics")
                os.environ["MLFLOW_FAST_ARCHIVE_ROOT"] = str(root / "metrics")
            report[phase] = _read_pass(client, phase, repeats, expected)
            if phase == "stock" and "legacy" in report:
                _check_legacy(report["legacy"], expected)
            report[phase]["writer_idle"] = _write_pass(url, client, phase, concurrent=False)
            report[phase]["writer_busy"] = _write_pass(url, client, phase, concurrent=True)
            if phase == "hot":
                report["running"] = _running(store, url, client, repeats, browser)
                assert (
                    report["running"]["charts"]["decoded_sha256"]
                    == report["hot"]["charts"]["decoded_sha256"]
                )
                if browser:
                    report["browser_hot"] = _ui(url, repeats, browser, phase)
                if blood:
                    report["paired"] = _paired(client, repeats)
        if assets:
            report["main_assets"] = _assets(client)
        if browser:
            report["browser"] = _ui(url, repeats, browser, "snapshots")
            if "legacy" in report:
                report["fresh"] = _ui(url, repeats, browser, "snapshots", fresh=True)
        os.environ["MLFLOW_FAST_READS"] = "false"
        if browser:
            report["browser_baseline"] = _ui(url, repeats, browser, "stock")
        assert _normalize(_decode(_fetch(client, _READS["full_run"]))) == expected["full_run"]
        assert _decode(_fetch(client, _READS["history"])) == expected["history"]
        report["cold"] = _cold_load(store, url, client, repeats)
        if wheel := os.environ.get("MLFLOW_TEST_WHEEL_PYTHON"):
            report["installed"] = _installed_load(store, root / "installed", repeats, wheel)
            report["threaded"] = _installed_load(
                store, root / "threaded", repeats, wheel, threads=8
            )
        if browser:
            report["changing"] = _changing(store, url, repeats, browser)
    if blood:
        report["versions"]["wasmtime"] = version("wasmtime")
        report["blood"] = {
            "sha256": os.environ["MLFLOW_FAST_BLOOD_SHA256"],
            "module_bytes": Path(blood).stat().st_size,
            "load_ms": round(compile_ms, 3),
            "calls": {
                op: count - before.get(op, 0)
                for op, count in fast_blood.counters().items()
                if count != before.get(op, 0)
            },
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--small", action="store_true", help="Use 510 runs instead of 16,312.")
    parser.add_argument("--assets", action="store_true", help="Also test precompressed UI files.")
    parser.add_argument(
        "--browser", choices=["chrome", "chromium"], help="Run the Playwright checks."
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.browser and args.repeats + 1 > math.comb(len(RUNS) - 1, 5):
        parser.error(
            "Browser tests need a unique run selection per trial. Use at most 125 repeats."
        )
    if not __debug__:
        parser.error("Run with Python assertions enabled for data verification.")
    with (
        tempfile.TemporaryDirectory() as work,
        patch.dict(os.environ, {"MLFLOW_DISABLE_TELEMETRY": "true"}),
    ):
        report = benchmark(Path(work), args.repeats, args.small, args.assets, args.browser)
    data = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        with args.output.open("x") as output:
            output.write(data)
    else:
        print(data)


if __name__ == "__main__":
    main()
