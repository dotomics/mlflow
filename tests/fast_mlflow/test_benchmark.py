import hashlib
import json
from copy import deepcopy

import pytest

from dev.fast_mlflow.benchmark import _measure


def _reply(*rows):
    return [(json.dumps({"metrics": rows}).encode(), "identity")]


def test_unordered_legacy_single_keeps_duplicate_points_and_original_reply():
    a = {"timestamp": 98, "step": 25, "value": 0.1, "key": "loss"}
    b = {**a, "timestamp": 97, "step": 99}
    first = _reply(a, b, a)
    second = _reply(b, a, a)
    invocations = iter([first, second])
    legacy, (observed,) = _measure(lambda: next(invocations), 1, legacy_single=True)
    assert observed["metrics"] == [a, b, a]
    ordered, _ = _measure(lambda: second, 1)
    assert legacy["decoded_sha256"] == ordered["decoded_sha256"]
    invocations = iter([first, second])
    with pytest.raises(AssertionError, match="Response changed"):
        _measure(lambda: next(invocations), 1)


@pytest.mark.parametrize(
    "change",
    [None, {"timestamp": 97}, {"value": -0.0}, {"step": 2}, {"key": "other"}],
)
def test_unordered_legacy_single_rejects_lost_or_changed_points(change):
    row = {"timestamp": 98, "step": 1, "value": 0.0, "key": "loss"}
    second = _reply(row) if change is None else _reply(row, row | change)
    invocations = iter([_reply(row, row), second])
    with pytest.raises(AssertionError, match="Response changed"):
        _measure(lambda: next(invocations), 1, legacy_single=True)


def test_full_table_verification_rejects_changed_bytes_at_same_count(postgres_store):
    from dev.fast_mlflow.compatibility import _snapshot
    from mlflow.entities import ExperimentTag, Metric, Param, RunTag

    store = postgres_store
    uri = store.db_uri
    with pytest.raises(ValueError, match="temporary database"):
        _snapshot(uri + "&other")
    store.set_experiment_tag("0", ExperimentTag("dataset", "sample"))
    rid = store.create_run("0", "synthetic", 123, [], "test").info.run_id
    store.log_batch(
        rid,
        [Metric("loss", 0.125, 123, 1)],
        [Param("solver", "sgd")],
        [RunTag("sample", "a")],
    )
    revision, baseline = _snapshot(uri)
    assert baseline["metrics"]["rows"] == baseline["latest_metrics"]["rows"] == 1
    assert _snapshot(uri, baseline) == (revision, baseline)
    store.set_tag(rid, RunTag("sample", "b"))
    with pytest.raises(ValueError, match="changed in tags"):
        _snapshot(uri, baseline)


def test_upload_replay_compares_complete_objects_and_ignores_timings():
    from dev.fast_mlflow.uploads import compare

    warm = hashlib.sha256(b"warm").hexdigest()
    obj = hashlib.sha256(b"original").hexdigest()
    actual = {
        "repetitions": 1,
        "input_sha256": {"fixture": obj},
        "labels_bytes": 100,
        "unique_bytes": 20,
        "trials": [
            {"mirror": False},
            {"mirror": True, "compressed_sha256": {warm: "abc", obj: "def"}},
            {"mirror": True, "compressed_sha256": {warm: "abc", obj: "def"}},
            {"mirror": False},
        ],
    }
    reference = deepcopy(actual)
    reference["trials"][1]["write"] = {"p95_ms": 192.0}
    compare(actual, reference)
    reference["trials"][2]["compressed_sha256"][obj] = "changed"
    with pytest.raises(ValueError, match="compressed bytes"):
        compare(actual, reference)
    reference["trials"][2]["compressed_sha256"].pop(obj)
    with pytest.raises(ValueError, match="mirrored files"):
        compare(actual, reference)
    reference["trials"].reverse()
    reference["trials"].pop()
    with pytest.raises(ValueError, match="order"):
        compare(actual, reference)
    reference["input_sha256"]["fixture"] = "different"
    with pytest.raises(ValueError, match="input_sha256"):
        compare(actual, reference)


def test_installed_server_checks_each_chart_and_zoom_against_the_main_run():
    from dev.fast_mlflow.installed_ui import compare

    view = {
        "version": "chromium",
        "zoom_counts": [101, 202],
        "zoom_sha256": ["left", "right"],
        "phases_ms": [{"selected_sha256": "a"}, {"selected_sha256": "b"}],
    }
    installed = {"hot": {"browser": view}}
    benchmark = {"fresh": deepcopy(view)}
    view["phases_ms"][0]["total_ms"] = 100
    compare(installed, benchmark)
    view["zoom_sha256"].reverse()
    with pytest.raises(ValueError, match="zoom_sha256"):
        compare(installed, benchmark)
    view["zoom_sha256"].reverse()
    view["phases_ms"][1]["selected_sha256"] = "changed"
    with pytest.raises(ValueError, match="browser selection"):
        compare(installed, benchmark)
