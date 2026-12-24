"""Alternate two installed packages under the same fixed read and write load."""

# mypy: disallow-untyped-calls=False

import argparse
import json
import os
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from mlflow.entities import RunStatus

from .benchmark import Json, _fixed_load, _verify_load  # noqa: TID252
from .fixture import RUNS, fixture  # noqa: TID252
from .loopback import installed_server  # noqa: TID252
from .postgres import require_fixture  # noqa: TID252

# Gunicorn reads this file from its private working directory. Count calls
# on worker exit without instrumenting the paths under measurement.
_CONFIG = """
def worker_exit(server, worker):
    import json
    from importlib.util import find_spec
    from pathlib import Path

    result = None
    if find_spec("mlflow.utils.fast_blood"):
        from mlflow.utils.fast_blood import counters
        result = counters()
    with Path(f"calls-{worker.pid}.json").open("x") as stream:
        json.dump(result, stream)
"""


def _calls(root: Path, engine: str, expected: int) -> dict[str, int]:
    files = list((root / engine).glob("calls-*.json"))
    assert len(files) == 2, files
    calls: Counter[str] = Counter()
    for file in files:
        result = json.loads(file.read_bytes())
        if engine == "python":
            assert result is None, "Use a separate parent wheel for the Python trial."
        else:
            assert isinstance(result, dict)
            calls.update(result)
    if engine == "blood":
        assert calls["render"] == expected, calls
        assert not any(k.startswith(("failed_", "busy_", "oversize_")) for k in calls)
    return dict(calls)


def measure(root: Path, reference: Json, groups: int, reverse: bool) -> Json:
    digest = reference["hot"]["charts"]["decoded_sha256"]
    module = os.environ["MLFLOW_FAST_BLOOD_SHA256"]
    assert module == reference["blood"]["sha256"]
    engines = {
        "python": os.environ["MLFLOW_TEST_PARENT_WHEEL_PYTHON"],
        "blood": os.environ["MLFLOW_TEST_WHEEL_PYTHON"],
    }
    # Both orders within each half. Reverse the entire schedule on replay.
    order = ("python", "blood")
    if reverse:
        order = order[::-1]
    sequence: tuple[str, ...] = order + order[::-1] + order[::-1] + order
    if groups == 2:
        sequence = order
    trials: list[Json] = []
    runs = {}
    with fixture(True, groups) as (store, indexes):
        require_fixture(store.db_uri)
        for rid in RUNS:
            store.update_run_info(rid, RunStatus.RUNNING, None, None)
        with ExitStack() as stack:
            servers = {}
            for name in order:
                work = root / name
                work.mkdir()
                (work / "gunicorn.conf.py").write_text(_CONFIG)
                with patch.dict(os.environ):
                    if name == "python":
                        os.environ.pop("MLFLOW_FAST_BLOOD_MODULE", None)
                        os.environ.pop("MLFLOW_FAST_BLOOD_SHA256", None)
                    servers[name] = stack.enter_context(
                        installed_server(
                            engines[name],
                            store.db_uri,
                            work,
                            "gunicorn",
                            True,
                            threads=8,
                            mirror=False,
                        )
                    )
            for i, name in enumerate(sequence):
                http, sdk = servers[name]
                rid, trial = _fixed_load(http, sdk, True, groups, chart_sha256=digest)
                trial["engine"] = name
                trials.append(trial)
                runs[str(i)] = rid
                print(i + 1, name, "log_batch p95", trial["write"]["p95_ms"], flush=True)
        with patch.dict(os.environ, {"MLFLOW_FAST_READS": "false"}):
            _verify_load(store, {str(i): t for i, t in enumerate(trials)}, runs, groups)
        calls = {name: _calls(root, name, sequence.count(name) * (groups + 1)) for name in engines}
    return {
        "groups": groups,
        "rows": indexes["rows"],
        "reverse": reverse,
        "decoded_sha256": digest,
        "module": module,
        "calls": calls,
        "trials": trials,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--against", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--small", action="store_true", help="Only two groups per package.")
    parser.add_argument("--reverse", action="store_true", help="Start with the Blood package.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for data verification.")
    with tempfile.TemporaryDirectory() as work:
        result = measure(
            Path(work), json.loads(args.against.read_bytes()), 2 if args.small else 25, args.reverse
        )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
