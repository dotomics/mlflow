import json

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
