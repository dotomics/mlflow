"""Compare proxied SDK artifact uploads with mirroring off and on, in both orders.

Only the installed wheel and disposable local PostgreSQL are used. No database or
tracking URI is accepted. Run this separately from all other performance tests.
"""

# mypy: disallow-untyped-calls=False

import argparse
import hashlib
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np  # type: ignore[import-not-found]

from mlflow import MlflowClient
from mlflow.entities import Metric
from mlflow.store.artifact.cas_artifact_repo import CasArtifactRepository
from mlflow.store.artifact.cas_snapshot import snapshot
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

from .benchmark import Json, _summary  # noqa: TID252
from .loopback import installed_server  # noqa: TID252
from .postgres import local_postgres, require_fixture  # noqa: TID252


def _inputs(root: Path, repeats: int) -> list[Path]:
    labels = root / "labels.npy"
    np.save(labels, np.repeat(np.arange(256, dtype="<i4"), 8192), allow_pickle=False)
    rng = np.random.default_rng(42)
    sources: list[Path] = []
    for i in range(repeats):
        # A repeated array and separate high-entropy objects exercise both
        # deduplication and the work of publishing a completely new object.
        noise = root / f"noise-{i}.bin"
        noise.write_bytes(rng.bytes(1024**2))
        sources.extend((labels, noise))
    return sources


def _batch(rid: str, sdk: MlflowClient, index: int) -> None:
    sdk.log_batch(
        rid,
        metrics=[
            Metric(f"live/{k}", index / 37.0, 1700100000000 + index, index) for k in range(10)
        ],
    )


def _uploads(url: str, rid: str, sources: list[Path], epoch: float) -> Json:
    sdk = MlflowClient(tracking_uri=url)
    upload = []
    download = []
    for i, source in enumerate(sources):
        time.sleep(max(0, epoch + 0.2 * i - perf_counter()))
        start = perf_counter()
        sdk.log_artifact(rid, str(source), artifact_path=str(i))
        end = perf_counter()
        upload.append((end - start) * 1000)
        # Read through the SDK immediately after acknowledgment. The mirror
        # may be several operations behind or on a different worker.
        with tempfile.TemporaryDirectory(dir=source.parent) as target:
            start = perf_counter()
            result = sdk.download_artifacts(rid, f"{i}/{source.name}", target)
            download.append((perf_counter() - start) * 1000)
            assert Path(result).read_bytes() == source.read_bytes()
    return {
        "labels_upload": _summary(upload[::2]),
        "unique_upload": _summary(upload[1::2]),
        "labels_download": _summary(download[::2]),
        "unique_download": _summary(download[1::2]),
    }


def _trial(
    python: str, store: SqlAlchemyStore, work: Path, sources: list[Path], mirror: bool
) -> Json:
    require_fixture(store.db_uri)
    count = 4 * len(sources)
    with installed_server(
        python, store.db_uri, work, "gunicorn", True, threads=8, mirror=mirror
    ) as (http, sdk):
        url = str(http.base_url).rstrip("/")
        assert url.startswith("http://127.0.0.1:")
        with patch.dict(os.environ, {"MLFLOW_TRACKING_URI": url}), ThreadPoolExecutor(1) as pool:
            rid = sdk.create_run("0", run_name="upload").info.run_id
            warm = work / "warm"
            warm.write_bytes(b"warm")
            sdk.log_artifact(rid, str(warm))
            with tempfile.TemporaryDirectory(dir=work) as download_dir:
                assert (
                    Path(sdk.download_artifacts(rid, "warm", download_dir)).read_bytes() == b"warm"
                )
            _batch(rid, sdk, 0)
            epoch = perf_counter() + 0.1
            uploads = pool.submit(_uploads, url, rid, sources, epoch)
            durations = []
            late = []
            for i in range(count):
                target = epoch + 0.01 + 0.05 * i
                time.sleep(max(0, target - perf_counter()))
                start = perf_counter()
                _batch(rid, sdk, i + 1)
                end = perf_counter()
                durations.append((end - start) * 1000)
                late.append((end - target) * 1000)
            report = uploads.result()
            sdk.set_terminated(rid)

    with patch.dict(os.environ, {"MLFLOW_FAST_READS": "false"}):
        for k in range(10):
            actual = store.get_metric_history(rid, f"live/{k}")
            assert [(m.step, m.timestamp, m.value.hex()) for m in actual] == [
                (i, 1700100000000 + i, (i / 37.0).hex()) for i in range(count + 1)
            ]
    artifacts = work / "raw" / "0" / rid / "artifacts"
    assert (artifacts / "warm").read_bytes() == b"warm"
    for i, source in enumerate(sources):
        raw = artifacts / str(i) / source.name
        assert raw.read_bytes() == source.read_bytes()
    if mirror:
        repo = CasArtifactRepository((work / "raw").as_uri(), work / "cas")
        try:
            assert len(list(snapshot(repo, "verify"))) == len(sources) + 1
            objects = list(repo.root.rglob("*.zst"))
            assert len(objects) == len(sources) // 2 + 2
            report["objects"] = len(objects)
            report["compressed_sha256"] = {
                p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in objects
            }
            report["compressed_bytes"] = sum(p.stat().st_size for p in objects)
        finally:
            repo.close()
    else:
        assert not (work / "cas").exists()
    report.update(
        mirror=mirror,
        write=_summary(durations),
        scheduled_to_ack=_summary(late),
        files_verified=len(sources) + 1,
        points_verified=10 * (count + 1),
    )
    return report


def run(root: Path, python: str, repeats: int) -> Json:
    sources = _inputs(root, repeats)
    report: Json = {
        "repetitions": repeats,
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "labels_bytes": sources[0].stat().st_size,
        "unique_bytes": sources[1].stat().st_size,
        "trials": [],
    }
    with (
        patch.dict(os.environ, {"MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false"}),
        local_postgres() as uri,
    ):
        store = SqlAlchemyStore(uri, "mlflow-artifacts:/")
        try:
            for i, mirror in enumerate((False, True, True, False)):
                trial = _trial(python, store, root / f"trial-{i}", sources, mirror)
                report["trials"].append(trial)
                print("Mirror", mirror, "log_batch p95", trial["write"]["p95_ms"], flush=True)
        finally:
            store.engine.dispose()
    return report


def compare(result: Json, reference: Json) -> None:
    """Compare original inputs and the complete encoded set, excluding timings and run IDs."""
    for name in ("repetitions", "input_sha256", "labels_bytes", "unique_bytes"):
        if result[name] != reference[name]:
            raise ValueError(f"Upload input changed in {name}")
    expected = {*result["input_sha256"].values(), hashlib.sha256(b"warm").hexdigest()}
    for report in (result, reference):
        if [t["mirror"] for t in report["trials"]] != [False, True, True, False]:
            raise ValueError("Unexpected order of upload trials")
        for t in report["trials"]:
            if t["mirror"] and set(t["compressed_sha256"]) != expected:
                raise ValueError("Different mirrored files")
            if t["mirror"] and t["compressed_sha256"] != result["trials"][1]["compressed_sha256"]:
                raise ValueError("Different compressed bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    parser.add_argument(
        "--against", type=Path, help="Require the same inputs and compressed objects."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for data verification.")
    if not (python := os.environ.get("MLFLOW_TEST_WHEEL_PYTHON")):
        parser.error("Set MLFLOW_TEST_WHEEL_PYTHON to the independent wheel interpreter.")
    with tempfile.TemporaryDirectory() as work:
        result = run(Path(work), python, 2 if args.small else 25)
    compare(result, json.loads(args.against.read_bytes()) if args.against else result)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
