import gzip
import json
import sys
from unittest.mock import patch

import pytest

from mlflow.entities import ExperimentTag, Metric, Param, RunStatus, RunTag
from mlflow.server import app, auth
from mlflow.store.tracking.fast.sampling import interval, lttb

pytest.importorskip("orjson")
zstd = pytest.importorskip("zstandard")

API = "/api/2.0/mlflow"
MULTI = "/ajax-api/2.0/mlflow/metrics/get-history-multi"


def _seed(store):
    eid = store.create_experiment("speed", tags=[ExperimentTag("team", "test")])
    ids = []
    for i in range(3):
        rid = store.create_run(
            eid, "research", 10 + i, [RunTag("team", "test")], f"r{i}"
        ).info.run_id
        metrics = [
            Metric("val/loss", i * 0.125, 100 + i, i),
            Metric("system/rank_7/cpu", 19.0, 100, 2),
            Metric("nan", float("nan"), 100, 1),
            Metric("zero", -0.0, 2**53 + 1, -(2**53 + 1)),
            *[Metric("loss", j * 0.1, 200 - j, j) for j in range(70)],
        ]
        store.log_batch(rid, metrics, [Param("p", str(i))], [RunTag("note", "λ")])
        store.update_run_info(rid, RunStatus.FINISHED, 1000, None)
        ids.append(rid)
    return eid, ids


def test_rest_roundtrip(client, local_store, monkeypatch):
    eid, ids = _seed(local_store)
    requests = [
        ("POST", "experiments/search", {"filter": "tags.team = 'test'", "max_results": 1}),
        ("POST", "experiments/search", {"order_by": ["name DESC"], "max_results": 1}),
        ("GET", "runs/get", {"run_id": ids[0]}),
        ("GET", "metrics/get-history", {"run_id": ids[0], "metric_key": "nan"}),
        ("GET", "metrics/get-history", {"run_id": ids[0], "metric_key": "missing"}),
        ("GET", "metrics/get-history", {"run_id": ids[0], "metric_key": "loss", "max_results": 8}),
        (
            "GET",
            "metrics/get-history-bulk-interval",
            {"run_ids": ids, "metric_key": "loss", "max_results": 7},
        ),
    ]
    for expr, order in (
        ("attributes.status = 'FINISHED'", "metrics.`val/loss` ASC"),
        ("tags.team = 'test' AND params.p != '7'", "params.p DESC"),
        ("metrics.`val/loss` > 0", "tags.note ASC"),
        ("tags.missing IS NULL", "metrics.missing DESC"),
        ("params.p = 'nothing'", "attributes.start_time ASC"),
    ):
        requests.append((
            "POST",
            "runs/search",
            {
                "experiment_ids": [eid],
                "filter": expr,
                "max_results": 2,
                "order_by": [order],
            },
        ))
    for method, route, args in requests:

        def read(enabled):
            monkeypatch.setenv("MLFLOW_FAST_READS", str(enabled))
            kwargs = {"query_string": args} if method == "GET" else {"json": args}
            response = client.open(f"{API}/{route}", method=method, **kwargs)
            assert response.status_code == 200, response.data
            return response.json

        baseline = read(False)
        assert read(True) == baseline
        if token := baseline.get("next_page_token"):
            args["page_token"] = token
            assert read(True) == read(False)


def test_projection_is_request_scoped(client, local_store):
    eid, ids = _seed(local_store)
    path = f"{API}/runs/get?run_id={ids[0]}"

    def keys(run):
        return {metric["key"] for metric in run["data"]["metrics"]}

    full = keys(client.get(path).json["run"])
    assert "system/rank_7/cpu" in full
    projected = full - {"system/rank_7/cpu"}
    assert keys(client.get(path + "&exclude_system_metrics=true").json["run"]) == projected
    assert (
        keys(client.get(path, headers={"X-MLflow-Exclude-System-Metrics": "true"}).json["run"])
        == projected
    )
    result = client.post(
        f"{API}/runs/search",
        json={
            "experiment_ids": [eid],
            "exclude_system_metrics": True,
            "filter": "metrics.`system/rank_7/cpu` > 2",
        },
    ).json
    assert len(result["runs"]) == 3
    assert all(keys(run) == projected for run in result["runs"])
    assert keys(client.get(path).json["run"]) == full
    assert local_store.get_run(ids[0]).data.metrics.keys() == full


@pytest.mark.parametrize(
    ("accept", "encoding"),
    [
        ("gzip", "gzip"),
        ("gzip, zstd", "zstd"),
        ("gzip, zstd;q=0", "gzip"),
        ("identity", None),
        ("gzip;q=0, zstd;q=0", None),
        ("", None),
    ],
)
def test_compression_and_revalidation(client, local_store, accept, encoding):
    _, ids = _seed(local_store)
    path = f"{API}/metrics/get-history?run_id={ids[0]}&metric_key=loss"
    baseline = client.get(path).json
    headers = {"Accept-Encoding": accept}
    response = client.get(path, headers=headers)
    assert response.headers.get("Content-Encoding") == encoding
    assert "Accept-Encoding" in response.vary
    assert response.cache_control.private
    assert response.cache_control.no_cache
    if encoding:
        decompress = gzip.decompress if encoding == "gzip" else zstd.ZstdDecompressor().decompress
        assert json.loads(decompress(response.data)) == baseline
    headers["If-None-Match"] = response.headers["ETag"]
    assert client.get(path, headers=headers).status_code == 304
    local_store.log_metric(ids[0], Metric("loss", 100, 201, 72))
    again = client.get(path, headers=headers)
    assert again.status_code == 200
    assert again.headers["ETag"] != headers["If-None-Match"]


def test_column_format_matches_every_flat_point(client, local_store):
    _, ids = _seed(local_store)
    request = {"run_ids": ids, "metric_keys": ["nan", "missing", "loss"], "max_points": 8}
    for options in ({}, {"x_range": [0, 68], "detail_offset": 8}):
        body = request | options
        flat = client.post(MULTI, json=body).json
        columns = client.post(MULTI, json={**body, "format": "columns"}).json
        assert columns.get("next_offset") == flat.get("next_offset")
        assert flat["metrics"] == [
            {"run_id": s["run_id"], "key": s["key"], "step": step, "timestamp": ts, "value": v}
            for s in columns["series"]
            for step, ts, v in zip(s["steps"], s["timestamps"], s["values"], strict=True)
        ]


def test_multi_and_exact_zoom(client, local_store):
    _, ids = _seed(local_store)
    body = {"run_ids": ids, "metric_keys": ["loss", "nan"], "max_points": 8}
    response = client.post(MULTI, json=body)
    assert response.status_code == 200, response.data
    rows = response.json["metrics"]
    assert len(rows) == 3 * 9
    for rid in ids:
        points = [p for p in rows if p["run_id"] == rid]
        assert points[0]["step"] == 0
        assert points[-2]["step"] == 69
        assert points[-1]["value"] == "NaN"
    body.update(x_range=[4, 33], detail_offset=0)
    detail = []
    while True:
        response = client.post(MULTI, json=body).json
        detail.extend(response["metrics"])
        if "next_offset" not in response:
            break
        body["detail_offset"] = response["next_offset"]
    for rid in ids:
        assert [p["step"] for p in detail if p["run_id"] == rid] == list(range(4, 34))


@pytest.mark.parametrize(
    "change",
    [
        {"format": "bad"},
        {"x_axis": "timestamp", "x_range": [1, 2]},
        {"x_axis": "timestamp"},
        {"x_axis": "elapsed", "x_range": [1, 2]},
        {"x_axis": "elapsed", "detail_offset": 0},
        {"x_axis": [], "detail_offset": 0, "x_range": [1, 2]},
        {"x_axis": "unknown", "detail_offset": 0, "x_range": [1, 2]},
        {"run_ids": []},
        {"run_ids": [None]},
        {"metric_keys": "loss"},
        {"run_ids": ["one", "one"]},
        {"metric_keys": ["../a"]},
        {"max_points": True},
        {"max_points": 0},
        {"max_points": 25001},
        {"x_range": [3, 2]},
        {"x_range": [1.5, 2]},
        {"x_range": [0, 2**63]},
        {"detail_token": "0" * 64},
        {"detail_offset": 0, "x_range": [1, 2], "detail_token": "0" * 64},
        {"detail_offset": 2, "x_range": [1, 2], "detail_token": []},
        {"detail_offset": 2, "x_range": [1, 2], "detail_token": "invalid"},
        {"detail_offset": -1},
        {"detail_offset": 0},
        {"detail_offset": 2**63, "x_range": [1, 2]},
        {"run_ids": [str(i) for i in range(100)], "metric_keys": ["a", "b", "c"], "max_points": 1},
        {"run_ids": ["a" + str(i) for i in range(100)], "max_points": 2501},
    ],
)
def test_multi_rejects_bad_requests(client, change):
    result = client.post(MULTI, json={"run_ids": ["one"], "metric_keys": ["loss"], **change})
    assert result.status_code == 400
    assert result.json["error_code"] == "INVALID_PARAMETER_VALUE"


def test_multi_authorizes_every_run():
    ids = ["one", "two"]
    with app.test_request_context(
        MULTI, method="POST", json={"run_ids": ids, "metric_keys": ["a"]}
    ):
        with patch.object(
            auth, "validate_can_read_metric_history_bulk", return_value=False
        ) as gate:
            assert not auth.validate_can_read_metric_history_multi()
            gate.assert_called_once_with(ids)


def test_sampling():
    points = [(i, 900 - i, 0.0, i == 42) for i in range(100)]
    points[13] = (13, 887, 100.0, False)
    points[14] = (14, 886, -100.0, False)
    assert lttb(points, 1) == [points[-1]]
    assert lttb(points, 2) == [points[0], points[-1]]
    assert interval(points, 6) == [points[i] for i in (0, 17, 34, 51, 68, 99)]
    for limit in range(5, 105):
        sample = lttb(points, limit)
        assert len(sample) == min(limit, len(points))
        assert sample == sorted(set(sample))
        assert {points[i] for i in (0, 13, 14, 42, 99)} <= set(sample)
        assert lttb(points, limit) == sample


def test_custom_app_must_authorize_batch(client, local_store, monkeypatch):
    _, ids = _seed(local_store)
    body = {"run_ids": ids, "metric_keys": ["loss"]}
    monkeypatch.setenv("_MLFLOW_CUSTOM_SERVER_APP", "true")
    assert client.post(MULTI, json=body).status_code == 404
    seen = []

    def authorize(requested):
        seen.extend(requested)
        return all(rid == ids[0] for rid in requested)

    monkeypatch.setitem(app.config, "MLFLOW_FAST_AUTHORIZE_RUNS", authorize)
    for attempts in (ids, ids[::-1]):
        result = client.post(MULTI, json={**body, "run_ids": attempts})
        assert result.status_code == 403
        assert not result.data
    assert seen == ids + ids[::-1]
    result = client.post(MULTI, json={**body, "run_ids": [ids[0]]})
    assert result.status_code == 200
    assert result.json["metrics"]


def test_postgres_interval_direct_json_matches_legacy(postgres_store, monkeypatch):
    from mlflow.server import handlers

    _, ids = _seed(postgres_store)
    monkeypatch.setattr(handlers, "_tracking_store", postgres_store)
    with app.test_client() as client:
        for key in ("loss", "nan", "empty"):
            for bounds in ({}, {"start_step": 2, "end_step": 42}, {"start_step": 5}):
                args = {"run_ids": ids[::-1], "metric_key": key, "max_results": 9, **bounds}

                def get(enabled):
                    monkeypatch.setenv("MLFLOW_FAST_READS", str(enabled))
                    reply = client.get(
                        f"{API}/metrics/get-history-bulk-interval", query_string=args
                    )
                    return reply.status_code, reply.json

                before = get(False)
                assert before[0] == (400 if len(bounds) == 1 else 200)
                assert get(True) == before


def test_disabled_endpoint_never_opens_store(monkeypatch):
    monkeypatch.setenv("MLFLOW_FAST_READS", "false")
    with (
        app.test_client() as client,
        patch("mlflow.server.handlers._get_tracking_store", side_effect=AssertionError),
    ):
        assert client.post(MULTI, json={}).status_code == 404


def test_http_history_batch_boundaries(postgres_store, monkeypatch):
    from mlflow.server import handlers

    store = postgres_store
    rid = store.create_run("0", "reader", 1, [], "pages").info.run_id
    key = "loss/λ"
    metrics = [Metric(key, i / 37, i, i) for i in range(4097)]
    for start in range(0, len(metrics), 500):
        store.log_batch(rid, metrics[start : start + 500], [], [])
    monkeypatch.setattr(handlers, "_tracking_store", store)
    with app.test_client() as http:
        for enabled in (False, True):
            monkeypatch.setenv("MLFLOW_FAST_READS", str(enabled))

            def read(**kwargs):
                response = http.get(
                    f"{API}/metrics/get-history",
                    query_string={"run_id": rid, "metric_key": key, **kwargs},
                )
                assert response.status_code == 200
                return response.json

            complete = read()
            assert [v["value"].hex() for v in complete["metrics"]] == [
                m.value.hex() for m in metrics
            ]
            for size in (511, 512, 513, 1024, 4095, 4096, 4097, 4098):
                page = read(max_results=size)
                assert page["metrics"] == complete["metrics"][:size]
                if size >= len(metrics):
                    assert "next_page_token" not in page
                else:
                    rest = read(max_results=size, page_token=page["next_page_token"])
                    assert rest["metrics"] == complete["metrics"][size : size * 2]
                    assert ("next_page_token" in rest) == (size * 2 < len(metrics))


@pytest.mark.parametrize("key", ["loss", "nan", "empty", "zero"])
def test_bulk_http_matches_flask(client, local_store, monkeypatch, key):
    _, ids = _seed(local_store)

    def read(enabled):
        monkeypatch.setenv("MLFLOW_FAST_READS", str(enabled))
        response = client.get(
            "/ajax-api/2.0/mlflow/metrics/get-history-bulk",
            query_string={"run_id": ids[::-1], "metric_key": key, "max_results": 80},
        )
        assert response.status_code == 200
        return json.dumps(response.json, sort_keys=True)

    assert read(True) == read(False)


def test_rest_projection_does_not_change_objects_outside_request(local_store, monkeypatch):
    from mlflow.entities import RunData
    from mlflow.store.tracking.fast.search import ResponseData, project_metrics

    _, ids = _seed(local_store)
    monkeypatch.setenv("MLFLOW_FAST_READS", "true")
    ordinary = local_store.get_run(ids[0])
    assert type(ordinary.data) is RunData
    with project_metrics(False, direct_json=True):
        projected = local_store.get_run(ids[0])
        assert isinstance(projected.data, ResponseData)
        assert projected.to_proto().SerializeToString() == ordinary.to_proto().SerializeToString()
    assert type(local_store.get_run(ids[0]).data) is RunData


def test_bulk_permissions_only_fetch_workspace_scoped_experiment_ids(local_store, monkeypatch):
    from mlflow.exceptions import MlflowException

    eid, ids = _seed(local_store)
    monkeypatch.setenv("MLFLOW_FAST_READS", "true")
    with (
        patch.object(auth, "_get_tracking_store", return_value=local_store),
        patch.object(local_store, "get_run", side_effect=AssertionError),
        patch.object(auth, "_authorize_bulk_in_experiments", return_value=False) as gate,
    ):
        assert not auth.validate_can_read_metric_history_bulk(ids + [ids[0]])
        gate.assert_called_once_with([eid] * 4, auth.RESOURCE_TYPE_RUN, "read")
        gate.reset_mock()
        with pytest.raises(MlflowException, match="not found"):
            auth.validate_can_read_metric_history_bulk(ids + ["absent"])
        gate.assert_not_called()
        assert auth._run_requirement("absent", "read") is None


def test_json_and_compression_without_optional_accelerators(client, local_store, monkeypatch):
    _, ids = _seed(local_store)
    query = {"run_id": ids[0]}
    original = client.get(f"{API}/runs/get", query_string=query).json
    monkeypatch.setitem(sys.modules, "orjson", None)
    monkeypatch.setitem(sys.modules, "zstandard", None)
    reply = client.get(
        f"{API}/runs/get",
        query_string=query,
        headers={"Accept-Encoding": "zstd, gzip"},
    )
    assert reply.headers["Content-Encoding"] == "gzip"
    assert json.loads(gzip.decompress(reply.data)) == original
    body = {"run_ids": ids, "metric_keys": ["nan", "loss"], "format": "columns"}
    result = client.post(MULTI, json=body)
    assert result.status_code == 200
    assert result.json["series"][0]["values"] == ["NaN"]


@pytest.mark.parametrize("layout", ["metrics", "columns"])
def test_zoom_rechecks_entire_prefix_before_joining_pages(postgres_store, layout, monkeypatch):
    import sqlalchemy as sa

    from mlflow.server import handlers
    from mlflow.store.tracking.dbmodels.models import SqlMetric

    store = postgres_store
    ids = [store.create_run("0", "test", 0, [], f"zoom-{i}").info.run_id for i in range(2)]
    for rid in ids:
        store.log_batch(
            rid,
            [Metric("m", i / 3, 10 + i, i) for i in range(15)] + [Metric("short", -0.0, 0, 1)],
            [],
            [],
        )
    monkeypatch.setattr(handlers, "_tracking_store", store)
    monkeypatch.setenv("MLFLOW_FAST_READS", "true")
    query = {
        "run_ids": ids,
        "metric_keys": ["m", "short"],
        "x_range": [0, 30],
        "max_points": 5,
        "detail_offset": 0,
        "format": layout,
    }

    def continuation(page):
        assert page.status_code == 200
        return {
            **query,
            "detail_token": page.json["next_detail_token"],
            "detail_offset": page.json["next_offset"],
        }

    with app.test_client() as http:
        second = continuation(http.post(MULTI, json=query))
        # A strict append is visible in the final page. It does not move the prefix.
        store.log_metric(ids[0], Metric("m", 15.0, 25, 15))
        third = continuation(http.post(MULTI, json=second))
        last = continuation(http.post(MULTI, json=third))
        end = http.post(MULTI, json=last)
        assert end.status_code == 200
        assert "next_offset" not in end.json
        if layout == "columns":
            assert end.json["series"][0]["steps"] == [15]
        else:
            assert end.json["metrics"][0]["step"] == 15
        # A new row in a previously exhausted series would otherwise disappear.
        store.log_metric(ids[1], Metric("short", 0.3, 50, 3))
        assert http.post(MULTI, json=last).status_code == 409
        again = continuation(http.post(MULTI, json=query))
        # A different request cannot reuse this continuation.
        assert http.post(MULTI, json={**again, "run_ids": ids[::-1]}).status_code == 409
        assert http.post(MULTI, json={**again, "detail_offset": 6}).status_code == 409
        # A same-count edit does not alter the previous page's last point.
        with store.engine.begin() as writer:
            writer.execute(
                sa
                .update(SqlMetric)
                .where(SqlMetric.run_uuid == ids[0], SqlMetric.key == "m", SqlMetric.step == 1)
                .values(value=99)
            )
        assert http.post(MULTI, json=again).status_code == 409
        after_edit = continuation(http.post(MULTI, json=query))
        store.log_metric(ids[0], Metric("m", float("nan"), 11, 1))
        assert http.post(MULTI, json=after_edit).status_code == 409
        # Offset-only older clients remain compatible.
        assert http.post(MULTI, json={**query, "detail_offset": 5}).status_code == 200


def test_time_zoom_out_of_order_timestamps_and_late_origins(postgres_store, monkeypatch):
    from mlflow.server import handlers

    store = postgres_store
    ids = [store.create_run("0", "test", 0, [], f"time-{i}").info.run_id for i in range(2)]
    for rid, origin in zip(ids, [100, 200]):
        # Step bounds inferred from the first and last sample would miss 400.
        store.log_batch(
            rid,
            [
                Metric("m", 1.0, origin, 50),
                Metric("m", 2.0, origin + 2, 400),
                Metric("m", 3.0, origin + 2, 3),
                Metric("m", 4.0, origin + 3, 5),
                Metric("m", 5.0, origin + 4, 6),
                Metric("other", 1.0, origin + 100, 1),
                Metric("other", 2.0, origin + 102, 2),
            ],
            [],
            [],
        )
    monkeypatch.setattr(handlers, "_tracking_store", store)
    monkeypatch.setenv("MLFLOW_FAST_READS", "true")
    query = {
        "run_ids": ids,
        "metric_keys": ["m", "other", "absent"],
        "x_range": [2, 3],
        "x_axis": "elapsed",
        "detail_offset": 0,
        "max_points": 2,
        "format": "columns",
    }
    with app.test_client() as http:
        first = http.post(MULTI, json=query)
        assert first.status_code == 200
        assert first.json["time_origins"] == sorted([
            [ids[0], "m", 100],
            [ids[0], "other", 200],
            [ids[1], "m", 200],
            [ids[1], "other", 300],
        ])
        assert [s["steps"] for s in first.json["series"]] == [[3, 400], [2], [3, 400], [2]]
        overview = {k: v for k, v in query.items() if k not in ("x_range", "detail_offset")}
        sample = http.post(MULTI, json=overview).json
        assert sample["time_origins"] == first.json["time_origins"]
        # The earliest timestamp (step 50) lies outside the sample.
        assert [s["steps"] for s in sample["series"] if s["key"] == "m"] == [[3, 400]] * 2
        steps = http.post(MULTI, json={**overview, "x_axis": "step"}).json
        assert "time_origins" not in steps
        assert steps["series"] == sample["series"]
        second = {
            **query,
            "detail_token": first.json["next_detail_token"],
            "detail_offset": first.json["next_offset"],
        }
        page = http.post(MULTI, json=second)
        assert page.status_code == 200
        assert [s["steps"] for s in page.json["series"]] == [[5], [5]]
        assert page.json["time_origins"] == first.json["time_origins"]
        assert "next_offset" not in page.json
        assert http.post(MULTI, json={**second, "x_axis": "timestamp"}).status_code == 409
        absolute = {**query, "x_axis": "timestamp", "x_range": [102, 103], "format": "metrics"}
        absolute["max_points"] = 10
        raw = http.post(MULTI, json=absolute).json
        assert "time_origins" not in raw
        assert [row["step"] for row in raw["metrics"]] == [3, 400, 5]
        assert all(row["run_id"] == ids[0] for row in raw["metrics"])
        # Absolute bounds can overflow int64 when the origin is added.
        empty = http.post(MULTI, json={**query, "x_range": [2**63 - 5, 2**63 - 1]})
        assert empty.json["series"] == []
        # A late measurement before the visible range moves the origin.
        store.log_metric(ids[1], Metric("other", 9.0, 40, 4))
        assert http.post(MULTI, json=second).status_code == 409


@pytest.mark.parametrize("storage", ["local_store", "postgres_store"])
def test_system_projection_matches_ui_case_and_prefix(storage, request, monkeypatch):
    from mlflow.server import handlers

    store = request.getfixturevalue(storage)
    monkeypatch.setattr(handlers, "_tracking_store", store)
    monkeypatch.setenv("MLFLOW_FAST_READS", "true")
    eid = store.create_experiment("case-sensitive-metric-keys")
    rid = store.create_run(eid, "test", 0, [], "prefix").info.run_id
    custom = {"System/accuracy", "SYSTEM/aux", "systematic/loss", "system", "val/system/loss"}
    names = custom | {"system/cpu", "system/gpu/0"}
    store.log_batch(rid, [Metric(k, 0.125, 123, 0) for k in sorted(names)], [], [])
    with app.test_client() as client:
        for exclude, expected in ((True, custom), (False, names)):
            options = {"exclude_system_metrics": exclude}
            run = client.get(f"{API}/runs/get", query_string={"run_id": rid, **options}).json["run"]
            result = client.post(
                f"{API}/runs/search", json={"experiment_ids": [eid], **options}
            ).json
            assert {m["key"] for m in run["data"]["metrics"]} == expected
            assert {m["key"] for m in result["runs"][0]["data"]["metrics"]} == expected
    assert set(store.get_run(rid).data.metrics) == names
