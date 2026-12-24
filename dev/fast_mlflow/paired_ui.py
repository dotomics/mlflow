"""Alternate Python and Blood for each five-chart selection on one disposable server.

Start from the root of the Blood checkout with its production UI and compiled
module. All readers are private to the test. The browser has no external access.
"""

# mypy: disallow-untyped-calls=False

import argparse
import json
import os
import tempfile
from itertools import combinations, islice
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import httpx  # type: ignore[import-not-found]
from playwright.sync_api import Browser, Response, sync_playwright  # type: ignore[import-not-found]

from mlflow.entities import RunStatus
from mlflow.utils import fast_blood

from .benchmark import Json, _clear_charts, _paired, _summary  # noqa: TID252
from .browser import _chart, _zoom  # noqa: TID252
from .fixture import RUNS, fixture  # noqa: TID252
from .loopback import serve  # noqa: TID252
from .postgres import require_fixture  # noqa: TID252


def _view(browser: Browser, base: str, ids: tuple[str, ...], enabled: bool) -> Json:
    assert base.startswith("http://127.0.0.1:")
    assert fast_blood.available() == enabled
    responses: list[Response] = []
    errors: list[str] = []
    _clear_charts()
    before = fast_blood.counters()
    with browser.new_page(
        viewport={"width": 1500, "height": 1650},
        service_workers="block",
        timezone_id="Europe/Paris",
    ) as tab:
        tab.route(
            "**/*",
            lambda route: (
                route.continue_() if route.request.url.startswith(base + "/") else route.abort()
            ),
        )
        tab.on("pageerror", lambda err: errors.append(str(err)))
        tab.on("response", responses.append)
        timing = _chart(tab, base, ids, responses, True, fresh=True)
        loaded = fast_blood.counters()
        ms, count, digest = _zoom(tab, True)
    after = fast_blood.counters()
    assert not errors, errors
    if enabled:
        # All 25 curves must go through the requested engine. Verify the
        # chart and the raw zoom separately so a fallback cannot hide.
        assert loaded["gather"] - before.get("gather", 0) == 25
        assert loaded["render"] > before.get("render", 0)
        assert after["render"] > loaded["render"]
    else:
        assert before == loaded == after
    return {**timing, "zoom_ms": ms, "zoom_count": count, "zoom_sha256": digest}


def measure(root: Path, repeats: int, reverse: bool) -> Json:
    module = os.environ["MLFLOW_FAST_BLOOD_MODULE"]
    start = perf_counter()
    if not fast_blood.available():
        raise ValueError("Provide the approved Blood build and its digest.")
    load_ms = 1000 * (perf_counter() - start)
    # The smaller population retains all 625,000 inputs per selection.
    with (
        fixture(True, repeats) as (store, indexes),
        serve(store, root / "artifacts") as base,
        httpx.Client(
            base_url=base, trust_env=False, headers={"Accept-Encoding": "zstd, gzip"}, timeout=60
        ) as client,
    ):
        require_fixture(store.db_uri)
        timings = _paired(client, repeats)
        for rid in RUNS:
            store.update_run_info(rid, RunStatus.RUNNING, None, None)
        with (
            sync_playwright() as driver,
            driver.chromium.launch(
                channel="chromium",
                headless=True,
                args=["--disable-background-networking", "--disable-sync"],
            ) as browser,
        ):
            results: dict[str, list[Json]] = {"python": [], "blood": []}
            for i, ids in enumerate(islice(combinations(RUNS[1:], 5), repeats + 1)):
                order = ("python", "blood")
                if bool(i % 2) != reverse:
                    order = order[::-1]
                for engine in order:
                    # No other clients or requests are active during a switch.
                    active = engine == "blood"
                    with patch.dict(
                        os.environ, {"MLFLOW_FAST_BLOOD_MODULE": module if active else ""}
                    ):
                        results[engine].append(_view(browser, base, ids, active))
                for key in ("selected_sha256", "zoom_count", "zoom_sha256"):
                    assert results["python"][-1][key] == results["blood"][-1][key], key
            version = browser.version
    report: Json = {
        "repetitions": repeats,
        "rows": indexes["rows"],
        "module": os.environ["MLFLOW_FAST_BLOOD_SHA256"],
        "load_ms": round(load_ms, 3),
        "version": version,
        "reverse": reverse,
        "paired": timings,
    }
    for engine, samples in results.items():
        report[engine] = {
            "views": samples,
            **{k: _summary([s[k] for s in samples[1:]]) for k in ("elapsed", "network", "zoom_ms")},
        }
        print(engine, "chart p95", report[engine]["elapsed"]["p95_ms"], flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true", help="Only two measured trials.")
    parser.add_argument("--reverse", action="store_true", help="Reverse the browser order.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for data verification.")
    with (
        tempfile.TemporaryDirectory() as work,
        patch.dict(os.environ, {"MLFLOW_FAST_READS": "True", "MLFLOW_DISABLE_TELEMETRY": "true"}),
    ):
        os.environ.pop("MLFLOW_FAST_ARCHIVE_ROOT", None)
        os.environ.pop("MLFLOW_FAST_CAS_ROOT", None)
        report = measure(Path(work), 2 if args.small else 25, args.reverse)
    with args.output.open("x") as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
