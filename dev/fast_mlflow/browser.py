"""Production UI smoke checks and time to painted Plotly charts in a fresh browser."""

import json
from collections.abc import Callable
from itertools import combinations, islice
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from playwright.sync_api import Page, Response, sync_playwright  # type: ignore[import-not-found]

from .fixture import CHART_KEYS, HISTORY_SIZE, RUNS  # noqa: TID252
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
        """([text, zoom, axis]) => {
            const plots = Array.from(document.querySelectorAll('.js-plotly-plot'));
            const traces = (zoom ? plots.slice(0, 1) : plots).flatMap(p => p.data);
            const id = (run, key) => JSON.stringify([run, key]);
            const { series, time_origins = [] } = JSON.parse(text);
            const expected = new Map(series.map(s => [id(s.run_id, s.key), s]));
            const origins = new Map(time_origins.map(([r, k, ts]) => [id(r, k), ts]));
            for (const t of traces) {
                const name = id(t.uuid, t.metricKey);
                const s = expected.get(name);
                if (!s || t.x.length !== s.steps.length || t.y.length !== s.values.length ||
                    t.metricHistory?.length !== s.timestamps.length) return false;
                for (let i = 0; i < t.x.length; i++) {
                    const x = axis === 'timestamp' ? s.timestamps[i] :
                        axis === 'elapsed' ? (s.timestamps[i] - origins.get(name)) / 1000
                        : s.steps[i];
                    if (t.x[i] !== x || !Object.is(t.y[i], s.values[i]) ||
                        t.metricHistory[i].timestamp !== s.timestamps[i]) return false;
                }
                expected.delete(name);
            }
            return expected.size === 0;
        }""",
        arg=[reply.text(), zoom, reply.request.post_data_json.get("x_axis")],
    )


def _legacy_digest(page: Page, *, zoom: bool = False) -> str:
    # Validate what the 3.1.0 bundle painted, independent of the old sampler.
    points = page.evaluate(
        """zoom => {
            const plots = Array.from(document.querySelectorAll('.js-plotly-plot'));
            const traces = (zoom ? plots.slice(0, 1) : plots).flatMap(p => p.data);
            if (traces.length !== (zoom ? 5 : 25)) throw Error('wrong trace count');
            return traces.flatMap(t => t.metricHistory.map((m, i) => {
                if (m.step !== t.x[i] || !Object.is(m.value, t.y[i])) {
                    throw Error('Plotted coordinates differ from the metric history');
                }
                return {run_id: t.uuid, key: t.metricKey, step: m.step,
                        timestamp: m.timestamp, value: m.value};
            }));
        }""",
        arg=zoom,
    )
    return validate_points(points)


def _chart(
    page: Page,
    base: str,
    ids: tuple[str, ...],
    responses: list[Response],
    fast: bool,
    newest_step: int | None = None,
    *,
    legacy: bool = False,
    fresh: bool = False,
) -> dict[str, Any]:
    # The 3.1.0 UI's filter parser cannot express a run_id IN list.
    # Give both fresh-context bundles the same equivalent predicate.
    if fresh:
        query = quote(
            " AND ".join(
                f"attributes.start_time != {1700000000000 + int(r, 16)}"
                for r in RUNS
                if r not in ids
            )
        )
    else:
        query = quote("run_id IN (" + ", ".join(f"'{rid}'" for rid in ids) + ")")
    path = (
        f"{base}/#/experiments/213?compareRunsMode=TABLE"
        if legacy
        else f"{base}/#/experiments/213/runs?workflowType=machine_learning&compareRunsMode=TABLE"
    )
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
        stats: dict[str, Any] = {
            "elapsed": round(elapsed, 3),
            "points_per_trace": sizes[0],
            "traces": len(sizes),
        }
        if legacy:
            replies = [r for r in responses if "get-history-bulk-interval" in r.url]
            assert len(replies) == 5 and all(r.status == 200 for r in replies)
            points = [p for r in replies for p in r.json()["metrics"]]
            assert {(p["run_id"], p["key"]) for p in points} == {
                (rid, key) for rid in ids for key in CHART_KEYS
            }
            stats["selected_sha256"] = validate_points(points)
            assert stats["selected_sha256"] == _legacy_digest(page)
        return stats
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


def _drag(page: Page, route: str) -> Response:
    box = page.locator(".nsewdrag").first.bounding_box()
    assert box is not None
    y = box["y"] + 0.5 * box["height"]
    with page.expect_response(lambda r: route in r.url) as reply:
        page.mouse.move(box["x"] + 0.15 * box["width"], y)
        page.mouse.down()
        page.mouse.move(box["x"] + 0.41 * box["width"], y, steps=6)
        page.evaluate("window.benchStart = performance.now()")
        page.mouse.up()
    assert reply.value.status == 200
    return reply.value


def _zoom(page: Page, fast: bool, *, legacy: bool = False) -> tuple[float, int, str]:
    reply = _drag(page, _MULTI if fast else "get-history-bulk-interval")
    if fast:
        body = reply.request.post_data_json
        lo, hi = body["x_range"]
        assert body["detail_offset"] == 0 and hi - lo > 1000
        count = hi - lo + 1
    else:
        args = parse_qs(urlsplit(reply.url).query)
        lo = int(args["start_step"][0])
        hi = int(args["end_step"][0])
        count = 0 if legacy else int(args["max_results"][0])
    page.wait_for_function(
        """([lo, hi, count]) => {
            const traces = document.querySelector('.js-plotly-plot').data;
            return traces.length >= 5 && traces.every(t => (!count || t.x?.length === count) &&
                t.x[0] === lo && t.x[t.x.length - 1] === hi);
        }""",
        arg=[lo, hi, count],
    )
    elapsed = _painted(page)
    points = _columns(reply) if fast else reply.json()["metrics"]
    signature = validate_points(points)
    if legacy:
        count = len(points) // 5
        assert signature == _legacy_digest(page, zoom=True)
    assert count > 0 and len(points) == 5 * count
    if fast:
        _verify_traces(page, reply, zoom=True)
        for rid in body["run_ids"]:
            assert [p["step"] for p in points if p["run_id"] == rid] == list(range(lo, hi + 1))
    return elapsed, count, signature


def _time_zoom(page: Page, axis: str, *, earlier_ms: int = 0) -> dict[str, Any]:
    label = "Time (wall)" if axis == "timestamp" else "Time (relative)"
    page.get_by_role("button", name="Configure charts", exact=True).first.click()
    choice = page.get_by_text(label, exact=True).first
    if axis == "elapsed":
        with page.expect_response(
            lambda r: _MULTI in r.url and r.request.post_data_json.get("x_axis") == axis
        ) as sample:
            choice.click()
        initial = sample.value.json()
        assert "x_range" not in sample.value.request.post_data_json
        assert initial["time_origins"] == sorted([
            [s["run_id"], s["key"], 1700000000000 + int(s["run_id"], 16) - earlier_ms]
            for s in initial["series"]
        ])
    else:
        choice.click()
    page.wait_for_function(
        """([axis, earlier]) => {
            const plots = Array.from(document.querySelectorAll('.js-plotly-plot'));
            return plots.length === 5 && plots.every(p =>
                p.data?.length === 5 && p.data.every(t => t.x?.length === 1000 &&
                    (axis === 'timestamp' ? t.x[0] > 1e12 :
                        t.metricHistory?.[0]?.timeOrigin !== undefined &&
                        t.x[0] === earlier / 1000 && t.x.at(-1) < 800)));
        }""",
        arg=[axis, earlier_ms],
    )
    if axis == "elapsed":
        assert len(initial["series"]) == 25
        _verify_traces(page, sample.value)
        if earlier_ms:
            # The newly earliest measurement is inside the step range but
            # never among the 1,000 selected points in this fixture.
            for s in initial["series"]:
                assert min(s["timestamps"]) == 1700000000000 + int(s["run_id"], 16)
    reply = _drag(page, _MULTI)
    body = reply.request.post_data_json
    assert body["detail_offset"] == 0 and body["x_axis"] == axis
    lo, hi = body["x_range"]
    data = reply.json()
    assert len(data["series"]) == 5 and "next_offset" not in data
    page.wait_for_function("""() => {
        const plot = document.querySelector('.js-plotly-plot');
        return plot?.data?.length === 5 && plot.data.every(t => t.x?.length > 1000);
    }""")
    elapsed = _painted(page)
    _verify_traces(page, reply, zoom=True)
    for series in data["series"]:
        start = 1700000000000 + int(series["run_id"], 16) if axis == "timestamp" else earlier_ms
        assert series["steps"] == [s for s in range(HISTORY_SIZE) if lo <= start + 30 * s <= hi]
    points = _columns(reply)
    return {"ms": elapsed, "points": len(points), "selected_sha256": validate_points(points)}


def browser_pass(
    base: str,
    repeats: int,
    channel: str,
    fast: bool = True,
    profile_pages: bool = True,
    append: Callable[[int], int] | None = None,
    *,
    before_view: Callable[[], None] | None = None,
    fresh: bool = False,
    legacy: bool = False,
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
                viewport={"width": 1500, "height": 1650 if fresh else 1200},
                service_workers="block",
                timezone_id="Europe/Paris",
            )
            tab.route(
                "**/*",
                lambda route: (
                    route.continue_() if route.request.url.startswith(base + "/") else route.abort()
                ),
            )
            tab.set_default_timeout(60000 if legacy else 20000)
            tab.on("pageerror", lambda err: errors.append(str(err)))
            tab.on("response", responses.append)
            return tab

        page = fresh_page()
        first = {} if fresh else _overview(page, base, responses, fast)
        # Exclude the heavy run because it has six chart keys. Every set is
        # unique to avoid measuring the client query cache on a repeated view.
        times: list[dict[str, Any]] = []
        zooms = []
        for ids in islice(combinations(RUNS[1:], 5), repeats + 1):
            if fresh and times:
                # The 3.1.0 UI reuses individual runs across chart selections.
                # A new context forces all five curves in all five charts.
                page.close()
                page = fresh_page()
            if before_view:
                before_view()
            newest_step = append(len(times)) if append else None
            times.append(
                _chart(page, base, ids, responses, fast, newest_step, legacy=legacy, fresh=fresh)
            )
            zooms.append(_zoom(page, fast, legacy=legacy))
        page.close()
        pages = []
        if profile_pages:
            for _ in range(repeats):
                page = fresh_page()
                pages.append(_overview(page, base, responses, fast))
                page.close()
        # Exercise additional time axes outside the measured step-view trials.
        time_zooms = {}
        if fast and profile_pages:
            # A local rescale of the already-rendered points can look correct
            # even if Plotly lost its event handlers during the first redraw.
            # Require a second HTTP request and verify its original raw rows.
            page = fresh_page()
            _chart(page, base, tuple(RUNS[1:6]), responses, True)
            _, outer, _ = _zoom(page, True)
            elapsed, inner, digest = _zoom(page, True)
            assert 1000 < inner < outer
            time_zooms["step_again"] = {
                "ms": elapsed,
                "points": inner * 5,
                "selected_sha256": digest,
            }
            page.close()
            for axis in ("timestamp", "elapsed"):
                page = fresh_page()
                _chart(page, base, tuple(RUNS[1:6]), responses, True)
                time_zooms[axis] = _time_zoom(page, axis)
                page.close()
        assert not errors, json.dumps(errors)
        return {
            "time_zooms": time_zooms,
            "version": browser.version,
            **first,
            "zoom_steps_per_run": zooms[0][1],
            "first_zoom_ms": zooms[0][0],
            "zoom_ms": [elapsed for elapsed, _, _ in zooms[1:]],
            "zoom_counts": [count for _, count, _ in zooms],
            "zoom_sha256": [digest for _, _, digest in zooms],
            "first_view_ms": times[0]["elapsed"],
            "ms": [item["elapsed"] for item in times[1:]],
            "phases_ms": times,
            "fresh_pages": pages,
        }
