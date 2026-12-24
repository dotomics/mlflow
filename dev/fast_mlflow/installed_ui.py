"""Paint charts of active SQL runs in Chromium while a separate SDK client logs.

Both Gunicorn workers run the independently installed wheel. The server address
and data store are always disposable fixtures controlled by this process.
"""

# mypy: disallow-untyped-calls=False

import argparse
import json
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from mlflow import MlflowClient
from mlflow.entities import RunStatus

from .benchmark import Json, _summary, _ui  # noqa: TID252
from .fixture import RUNS, fixture  # noqa: TID252
from .loopback import installed_server  # noqa: TID252
from .postgres import require_fixture  # noqa: TID252
from .uploads import _batch  # noqa: TID252


def _write(sdk: MlflowClient, rid: str, started: threading.Event, done: threading.Event) -> Json:
    durations: list[float] = []
    late: list[float] = []
    epoch = perf_counter()
    while not done.is_set():
        i = len(durations)
        target = epoch + i * 0.05
        if done.wait(max(0, target - perf_counter())):
            break
        start = perf_counter()
        _batch(rid, sdk, i)
        end = perf_counter()
        durations.append((end - start) * 1000)
        late.append((end - target) * 1000)
        started.set()
    return {"write": _summary(durations), "scheduled_to_ack": _summary(late)}


def run(root: Path, python: str, repeats: int, reverse: bool) -> Json:
    # Use the smaller population of unrelated runs. All 25 measured curves
    # retain the full 25,000 points each and every chart run is RUNNING.
    with fixture(True, repeats) as (store, indexes):
        require_fixture(store.db_uri)
        report: Json = {"repeats": repeats, "reverse": reverse, "rows": indexes["rows"]}
        runs = {}
        for rid in RUNS:
            store.update_run_info(rid, RunStatus.RUNNING, None, None)
        for fast in (True, False) if reverse else (False, True):
            mode = "hot" if fast else "stock"
            with installed_server(
                python, store.db_uri, root / mode, "gunicorn", fast, threads=8, mirror=False
            ) as (http, sdk):
                base = str(http.base_url).rstrip("/")
                assert base.startswith("http://127.0.0.1:")
                rid = sdk.create_run("0", run_name="active-ui").info.run_id
                runs[mode] = rid
                started = threading.Event()
                done = threading.Event()
                with ThreadPoolExecutor(1) as pool:
                    writer = pool.submit(_write, sdk, rid, started, done)
                    try:
                        assert started.wait(timeout=10)
                        # No server cache manipulation between selections. Each
                        # browser context fetches all curves, including overlaps.
                        view = _ui(base, repeats, "chromium", mode, fresh=True)
                    finally:
                        done.set()
                        report[mode] = writer.result()
                report[mode]["browser"] = view
                sdk.set_terminated(rid)

        # Both server processes have exited. Validate through ordinary reads.
        with patch.dict(os.environ, {"MLFLOW_FAST_READS": "false"}):
            for mode, rid in runs.items():
                samples = len(report[mode]["write"]["ms"])
                assert samples > repeats
                for k in range(10):
                    points = store.get_metric_history(rid, f"live/{k}")
                    assert [(p.step, p.timestamp, p.value.hex()) for p in points] == [
                        (i, 1700100000000 + i, (i / 37.0).hex()) for i in range(samples)
                    ]
                report[mode]["points_verified"] = samples * 10
        return report


def compare(result: Json, benchmark: Json) -> None:
    """Compare every selected point and zoom to a full-size, fresh-context run."""
    actual = result["hot"]["browser"]
    expected = benchmark["fresh"]
    for field in ("version", "zoom_counts", "zoom_sha256"):
        if actual[field] != expected[field]:
            raise ValueError(f"Different installed browser result for {field}")
    for current, other in zip(actual["phases_ms"], expected["phases_ms"], strict=True):
        if current["selected_sha256"] != other["selected_sha256"]:
            raise ValueError("Different installed browser selection")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true", help="Run two trials for a smoke check.")
    parser.add_argument("--reverse", action="store_true", help="Run the accelerated server first.")
    parser.add_argument(
        "--against", type=Path, help="Compare plotted points with a full benchmark."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for data verification.")
    if not (python := os.environ.get("MLFLOW_TEST_WHEEL_PYTHON")):
        parser.error("Set MLFLOW_TEST_WHEEL_PYTHON to the independent wheel interpreter.")
    with tempfile.TemporaryDirectory() as work:
        result = run(Path(work), python, 2 if args.small else 25, args.reverse)
    if args.against:
        compare(result, json.loads(args.against.read_bytes()))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
