import pytest

from dev.fast_mlflow import recorded


def _check():
    primary = recorded._profile("blood", targets=False, all_views=False)
    recorded._paired_views(primary, all_views=False)
    recorded._paired_writes(primary)


def test_matching_recordings():
    _check()


@pytest.mark.parametrize(
    ("name", "field", "message"),
    [
        ("blood-replay", "hot.full_history.decoded_sha256", "paired parity full_history"),
        ("blood-replay", "legacy.bulk.decoded_sha256", "3.1.0 payload bulk"),
        ("blood-replay", "paired.zoom.decoded_sha256", "paired zoom"),
        ("blood-replay", "running.browser.phases_ms.17.selected_sha256", "plotted point parity"),
        ("blood-replay", "changing.browser.zoom_sha256.21", "reference changing zoom"),
        ("blood-replay", "browser.time_zooms.timestamp.selected_sha256", "reference timestamp"),
        ("blood-replay", "browser.time_zooms.elapsed.selected_sha256", "reference elapsed"),
        ("blood-replay", "browser.time_zooms.step_again.selected_sha256", "reference step_again"),
        ("blood-replay", "snapshots.charts.p95_ms", "recorded p95"),
        ("blood-replay", "archive.parquet_sha256.*", "archive.parquet_sha256"),
        ("blood-replay", "artifacts.expanded_sha256.*", "artifacts.expanded_sha256"),
        ("blood-replay", "cold.hot.points_verified", "cold hot log readback"),
        ("blood-replay", "installed.stock.points_verified", "installed stock log readback"),
        ("blood-replay", "threaded.hot.scheduled_to_ack.p50_ms", "recorded p50"),
        ("blood-replay", "blood.calls.gather", "executed Blood gather"),
        ("blood-replay", "blood.sha256", "same module"),
        ("blood-replay", "build.ui_sha256", "identical wheel"),
        ("blood-replay", "build.wheel_sha256", "identical wheel"),
        ("tables", "tables.tags.sha256", "table contents"),
        ("tables", "indexed_sha256.runs", "table contents"),
        ("tables", "clone_sha256.params", "table contents"),
        ("tables", "tables.metrics.rows", "table sizes"),
        ("blood-installed-ui", "hot.browser.zoom_sha256.19", "zoom_sha256"),
        ("blood-installed-ui", "hot.points_verified", "installed write count"),
        ("blood-installed-ui-replay", "stock.scheduled_to_ack.p95_ms", "recorded p95"),
        ("blood-uploads-replay", "trials.2.compressed_sha256.*", "compressed bytes"),
        ("blood-uploads", "trials.1.files_verified", "uploads"),
        ("blood-uploads", "trials.0.write.p50_ms", "recorded p50"),
        ("blood-views-replay", "python.views.17.zoom_sha256", "zoom_sha256"),
        ("blood-views-replay", "blood.views.5.elapsed", "paired elapsed times"),
        ("blood-views-replay", "paired.columns.decoded_sha256", "small paired columns"),
        ("blood-writes", "calls.blood.render", "paired logging module calls"),
        ("blood-writes", "decoded_sha256", "paired logging chart digest"),
        ("blood-writes", "trials.6.engine", "paired logging order"),
        ("blood-writes", "trials.7.points_verified", "paired logging readback"),
        ("blood-writes-replay", "trials.1.write.p95_ms", "recorded p95"),
        ("blood-writes-replay", "trials.0.charts.p50_ms", "recorded p50"),
    ],
)
def test_recorded_comparison_rejects_mismatch(monkeypatch, name, field, message):
    read = recorded._read
    modified = read(name)
    current = modified
    *parents, key = field.split(".")
    for item in parents:
        current = current[int(item)] if isinstance(current, list) else current[item]
    if isinstance(current, list):
        key = int(key)
    elif key == "*":
        # Replace a digest without depending on the name of the object.
        key = next(iter(current))
    current[key] = "d" * 64 if isinstance(current[key], str) else 0
    monkeypatch.setattr(recorded, "_read", lambda label: modified if label == name else read(label))
    with pytest.raises(ValueError, match=message):
        _check()
