"""Production UI smoke checks and time to painted Plotly charts in a fresh browser."""

import json
from collections.abc import Callable
from itertools import combinations, islice
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from playwright.sync_api import Page, Response, sync_playwright  # type: ignore[import-not-found]

from .fixture import CHART_KEYS, RUNS  # noqa: TID252
from .validate import validate_points  # noqa: TID252

_MULTI = "/ajax-api/2.0/mlflow/metrics/get-history-multi"


def _painted(page: Page) -> float:
    elapsed = page.evaluate("""() => new Promise(resolve => requestAnimationFrame(() =>
        requestAnimationFrame(() => resolve(performance.now() - (window.benchStart || 0)))
    ))""")
    return round(float(elapsed), 3)


def _overview(
    page: Page, base: str, responses: list[Response], fast: bool
) -> dict[str, int | float]:
    path = f"{base}/#/experiments/213/runs/{RUNS[0]}?workflowType=machine_learning"
    page.goto(path, wait_until="domcontentloaded")
    page.get_by_text(f"Metrics ({6 if fast else 9615})", exact=True).first.wait_for()
    overview_ms = _painted(page)
    page.wait_for_function(
        """performance.getEntriesByType('resource').some(r => r.name.includes('/runs/search'))"""
    )
    details = [
        r
        for r in responses
        if any(route in r.url for route in ["/runs/get", "/runs/search", "/graphql"])
    ]
    assert details and all(r.status == 200 for r in details)
    assert any(b"system/rank_" in r.body() for r in details) != fast
    assert not any(_MULTI in r.url for r in responses)
    script_style_bytes = page.evaluate("""() => performance.getEntriesByType('resource')
        .filter(r => /\\.(js|css)$/.test(r.name))
        .reduce((n, r) => n + r.encodedBodySize, 0)""")
    assert script_style_bytes > 0
    start = len(responses)
    tab = page.get_by_text("System metrics", exact=True).first
    tab.evaluate("""el => el.addEventListener('click', () => {
        window.benchStart = performance.now()
    }, {once: true, capture: true})""")
    tab.click()
    page.get_by_text("device_1024", exact=True).first.wait_for()
    system_ms = _painted(page)
    if fast:
        (reply,) = [r for r in responses[start:] if "/runs/get?" in r.url]
        assert len(reply.json()["run"]["data"]["metrics"]) == 9615
    return {
        "overview_ms": overview_ms,
        "system_ms": system_ms,
        "script_style_bytes": script_style_bytes,
        "overview_decoded_bytes": sum(len(r.body()) for r in details),
    }


def _columns(reply: Response) -> list[dict[str, Any]]:
    assert reply.request.post_data_json["format"] == "columns"
    return [
        {"run_id": s["run_id"], "key": s["key"], "step": step, "timestamp": ts, "value": v}
        for s in reply.json()["series"]
        for step, ts, v in zip(s["steps"], s["timestamps"], s["values"], strict=True)
    ]


def _verify_traces(page: Page, reply: Response, *, zoom: bool = False) -> None:
    # Validate the contents of Plotly, not only the response count. Keep
    # serialization and assertions outside the measured rendering interval.
    assert page.evaluate(
        """([text, zoom]) => {
            const plots = Array.from(document.querySelectorAll('.js-plotly-plot'));
            const traces = (zoom ? plots.slice(0, 1) : plots).flatMap(p => p.data);
            const id = (run, key) => JSON.stringify([run, key]);
            const expected = new Map(JSON.parse(text).series.map(s => [id(s.run_id, s.key), s]));
            for (const t of traces) {
                const name = id(t.uuid, t.metricKey);
                const s = expected.get(name);
                if (!s || t.x.length !== s.steps.length || t.y.length !== s.values.length ||
                    t.metricHistory?.length !== s.timestamps.length) return false;
                for (let i = 0; i < t.x.length; i++) {
                    if (t.x[i] !== s.steps[i] || !Object.is(t.y[i], s.values[i]) ||
                        t.metricHistory[i].timestamp !== s.timestamps[i]) return false;
                }
                expected.delete(name);
            }
            return expected.size === 0;
        }""",
        arg=[reply.text(), zoom],
    )


def _chart(
    page: Page,
    base: str,
    ids: tuple[str, ...],
    responses: list[Response],
    fast: bool,
    newest_step: int | None = None,
) -> dict[str, Any]:
    query = quote("run_id IN (" + ", ".join(f"'{rid}'" for rid in ids) + ")")
    path = f"{base}/#/experiments/213/runs?workflowType=machine_learning&compareRunsMode=TABLE"
    page.goto(f"{path}&searchFilter={query}")
    page.get_by_text("5 matching runs", exact=False).first.wait_for()
    page.wait_for_function("!document.querySelector('.js-plotly-plot')")
    page.wait_for_function(
        """names => names.every(n => document.body.innerText.split('\\n').includes(n))""",
        arg=[f"run-{int(rid, 16)}" for rid in ids],
    )
    responses.clear()
    page.evaluate("""() => {
        performance.clearResourceTimings();
        window.benchStart = performance.now();
        location.hash = location.hash.replace('compareRunsMode=TABLE','compareRunsMode=CHART');
    }""")
    page.wait_for_function(
        """fast => {
        const plots = [...document.querySelectorAll('.js-plotly-plot')];
        return plots.length === 5 && plots.every(p =>
            p.data?.length >= 5 && p.data.every(trace => fast
                ? trace.x?.length === 1000
                : trace.x?.length > 0)
        );
    }""",
        arg=fast,
    )
    # Allow a full paint after the data is mounted instead of timing response headers.
    elapsed = _painted(page)
    if not fast:
        assert not any(_MULTI in r.url for r in responses)
        sizes = page.evaluate("""() => [...document.querySelectorAll('.js-plotly-plot')]
            .flatMap(p => p.data.map(t => t.x.length))""")
        assert len(set(sizes)) == 1
        return {
            "elapsed": round(elapsed, 3),
            "points_per_trace": sizes[0],
            "traces": len(sizes),
        }
    (reply,) = [r for r in responses if _MULTI in r.url]
    assert reply.status == 200
    body = reply.request.post_data_json
    assert body["run_ids"] == list(ids)
    assert set(body["metric_keys"]) == set(CHART_KEYS) and body["max_points"] == 1000
    points = _columns(reply)
    assert len(points) == 25000
    _verify_traces(page, reply)
    if newest_step is not None:
        # Every plotted series changed since the previous view. Check the
        # actual Plotly data and the server's reply after recording the time.
        ends = page.evaluate("""() => [...document.querySelectorAll('.js-plotly-plot')]
            .flatMap(p => p.data.map(trace => [trace.x.at(-1), trace.y.at(-1)]))""")
        expected = [newest_step, newest_step / 8192]
        assert ends == [expected] * 25
        tails = {(p["run_id"], p["key"]): p["value"] for p in points if p["step"] == newest_step}
        assert len(tails) == 25 and set(tails.values()) == {expected[1]}
    assert not any("get-history-bulk" in r.url for r in responses)
    timings = page.evaluate(
        """path => performance.getEntriesByType('resource')
         .filter(r => r.name.endsWith(path))
         .map(r => [r.startTime - window.benchStart, r.duration, r.responseEnd - window.benchStart,
                    r.encodedBodySize, r.decodedBodySize])
        """,
        _MULTI,
    )
    ([start, duration, end, encoded, decoded],) = timings
    assert 0 < encoded < decoded
    return {
        "elapsed": round(elapsed, 3),
        "before_request": round(start, 3),
        "network": round(duration, 3),
        "after_response": round(elapsed - end, 3),
        "selected_sha256": validate_points(points),
        "encoded_bytes": encoded,
        "decoded_bytes": decoded,
    }


def _zoom(page: Page, fast: bool) -> tuple[float, int]:
    box = page.locator(".nsewdrag").first.bounding_box()
    assert box is not None
    y = box["y"] + 0.5 * box["height"]
    route = _MULTI if fast else "get-history-bulk-interval"
    with page.expect_response(lambda r: route in r.url) as reply:
        page.mouse.move(box["x"] + 0.15 * box["width"], y)
        page.mouse.down()
        page.mouse.move(box["x"] + 0.41 * box["width"], y, steps=6)
        page.evaluate("window.benchStart = performance.now()")
        page.mouse.up()
    assert reply.value.status == 200
    if fast:
        body = reply.value.request.post_data_json
        lo, hi = body["x_range"]
        assert body["detail_offset"] == 0 and hi - lo > 1000
        count = hi - lo + 1
    else:
        args = parse_qs(urlsplit(reply.value.url).query)
        lo = int(args["start_step"][0])
        hi = int(args["end_step"][0])
        count = int(args["max_results"][0])
    page.wait_for_function(
        """([lo, hi, count]) => {
            const traces = document.querySelector('.js-plotly-plot').data;
            return traces.length >= 5 && traces.every(t => t.x?.length === count &&
                t.x[0] === lo && t.x[t.x.length - 1] === hi);
        }""",
        arg=[lo, hi, count],
    )
    elapsed = _painted(page)
    points = _columns(reply.value) if fast else reply.value.json()["metrics"]
    assert len(points) == 5 * count
    if fast:
        validate_points(points)
        _verify_traces(page, reply.value, zoom=True)
        for rid in body["run_ids"]:
            assert [p["step"] for p in points if p["run_id"] == rid] == list(range(lo, hi + 1))
    return elapsed, count


def browser_pass(
    base: str,
    repeats: int,
    channel: str,
    fast: bool = True,
    profile_pages: bool = True,
    append: Callable[[int], int] | None = None,
) -> dict[str, Any]:
    if not base.startswith("http://127.0.0.1:"):
        raise ValueError("The benchmark only opens its own loopback server.")
    if repeats > 125:
        raise ValueError("Use at most 125 distinct five-run chart views.")
    with (
        sync_playwright() as driver,
        driver.chromium.launch(
            channel=channel,
            headless=True,
            args=["--disable-background-networking", "--disable-sync"],
        ) as browser,
    ):
        errors: list[str] = []
        responses: list[Response] = []

        def fresh_page() -> Page:
            responses.clear()
            tab = browser.new_page(
                viewport={"width": 1500, "height": 1200}, service_workers="block"
            )
            tab.route(
                "**/*",
                lambda route: (
                    route.continue_() if route.request.url.startswith(base + "/") else route.abort()
                ),
            )
            tab.set_default_timeout(20000)
            tab.on("pageerror", lambda err: errors.append(str(err)))
            tab.on("response", responses.append)
            return tab

        page = fresh_page()
        first = _overview(page, base, responses, fast)
        # Exclude the heavy run because it has six chart keys. Every set is
        # unique to avoid measuring the client query cache on a repeated view.
        times: list[dict[str, Any]] = []
        zooms = []
        for ids in islice(combinations(RUNS[1:], 5), repeats + 1):
            newest_step = append(len(times)) if append else None
            times.append(_chart(page, base, ids, responses, fast, newest_step))
            zooms.append(_zoom(page, fast))
        page.close()
        pages = []
        if profile_pages:
            for _ in range(repeats):
                page = fresh_page()
                pages.append(_overview(page, base, responses, fast))
                page.close()
        assert not errors, json.dumps(errors)
        return {
            "version": browser.version,
            **first,
            "zoom_steps_per_run": zooms[0][1],
            "first_zoom_ms": zooms[0][0],
            "zoom_ms": [elapsed for elapsed, _ in zooms[1:]],
            "zoom_counts": [count for _, count in zooms],
            "first_view_ms": times[0]["elapsed"],
            "ms": [item["elapsed"] for item in times[1:]],
            "phases_ms": times,
            "fresh_pages": pages,
        }
