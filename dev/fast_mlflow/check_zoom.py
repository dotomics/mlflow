"""Verify nested zooms, time zones and a late, unsampled origin on the installed UI."""

# mypy: disallow-untyped-calls=False

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, Page, Response, sync_playwright  # type: ignore[import-not-found]

from mlflow.entities import Metric

from .browser import _chart, _time_zoom, _zoom  # noqa: TID252
from .fixture import CHART_KEYS, RUNS, fixture  # noqa: TID252
from .loopback import installed_server  # noqa: TID252
from .postgres import require_fixture  # noqa: TID252

_ZONES = ("Europe/Paris", "UTC", "America/Los_Angeles", "Asia/Kathmandu")


def _page(browser: Browser, base: str, zone: str) -> Page:
    assert base.startswith("http://127.0.0.1:")
    tab = browser.new_page(
        viewport={"width": 1500, "height": 1200}, service_workers="block", timezone_id=zone
    )
    tab.route(
        "**/*",
        lambda route: (
            route.continue_() if route.request.url.startswith(base + "/") else route.abort()
        ),
    )
    replies: list[Response] = []
    tab.on("response", replies.append)
    _chart(tab, base, tuple(RUNS[1:6]), replies, True)
    return tab


def _check(browser: Browser, base: str, zone: str) -> dict[str, Any]:
    with _page(browser, base, zone) as tab:
        _, outer, outer_digest = _zoom(tab, True)
        _, inner, inner_digest = _zoom(tab, True)
        assert 1000 < inner < outer
    result: dict[str, Any] = {
        "steps_per_series": [outer, inner],
        "step_digests": [outer_digest, inner_digest],
    }
    for axis in ("timestamp", "elapsed"):
        with _page(browser, base, zone) as tab:
            zoom = _time_zoom(tab, axis)
            result[axis] = [zoom["points"], zoom["selected_sha256"]]
    return result


def main() -> None:
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the plots.")
    python = os.environ["MLFLOW_TEST_WHEEL_PYTHON"]
    with tempfile.TemporaryDirectory() as work, fixture(True, 2) as (store, _):
        require_fixture(store.db_uri)
        with (
            installed_server(
                python, store.db_uri, Path(work) / "ui", "gunicorn", True, threads=8, mirror=False
            ) as (http, sdk),
            sync_playwright() as driver,
            driver.chromium.launch(
                channel="chromium",
                headless=True,
                args=["--disable-background-networking", "--disable-sync"],
            ) as browser,
        ):
            base = str(http.base_url).rstrip("/")
            expected = _check(browser, base, _ZONES[0])
            for zone in _ZONES[1:]:
                assert _check(browser, base, zone) == expected

            with _page(browser, base, _ZONES[0]) as tab:
                # After the step plots load, log an earlier timestamp at a
                # tied step. None of the 25 samples includes this new row.
                for rid in RUNS[1:6]:
                    batch = []
                    for key in CHART_KEYS:
                        rows = store.get_metric_history(rid, key, max_results=51)
                        assert rows[-1].step == 50
                        batch.append(Metric(key, rows[-1].value, rows[0].timestamp - 10000, 50))
                    sdk.log_batch(rid, metrics=batch)
                shifted = _time_zoom(tab, "elapsed", earlier_ms=10000)
                assert [shifted["points"], shifted["selected_sha256"]] == expected["elapsed"]
    print(json.dumps({"zones": _ZONES, "late_origins": 25, **expected}, sort_keys=True))


if __name__ == "__main__":
    main()
