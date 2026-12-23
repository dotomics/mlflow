import hashlib
import json
import math
import os
import random
import struct
import sys
from unittest.mock import patch

import pytest

from mlflow.entities import ExperimentTag, Metric, Param, RunStatus, RunTag
from mlflow.server import app, handlers
from mlflow.store.tracking.fast import blood, packed, sampling
from mlflow.store.tracking.fast.compact import Compactor
from mlflow.store.tracking.fast.search import project_metrics
from mlflow.utils import fast_blood

MODULE = "MLFLOW_FAST_BLOOD_MODULE"
DIGEST = "MLFLOW_FAST_BLOOD_SHA256"
API = "/api/2.0/mlflow"
AJAX = "/ajax-api/2.0/mlflow/metrics"


@pytest.fixture
def compiled():
    if not os.environ.get(MODULE):
        pytest.skip("Set the path and SHA-256 of the test Blood module")
    assert fast_blood.available()
    before = fast_blood.counters()
    yield before
    _assert_no_failures(before)


def _assert_no_failures(before):
    for name, count in fast_blood.counters().items():
        if name.startswith(("failed_", "busy_", "oversize_")):
            assert count == before.get(name, 0), name


def _calls(name, before):
    return fast_blood.counters().get(name, 0) - before.get(name, 0)


def test_absent_or_invalid_config_never_requires_the_runtime(tmp_path, monkeypatch):
    monkeypatch.delenv(MODULE, raising=False)
    monkeypatch.delenv(DIGEST, raising=False)
    before = fast_blood.counters()
    assert fast_blood.invoke("page", b"test", 4, 1) is None
    assert fast_blood.counters() == before
    file = tmp_path / "module.wasm"
    file.write_bytes(b"invalid")
    for path in (file.name, str(tmp_path), str(file), str(tmp_path / "missing")):
        monkeypatch.setenv(MODULE, path)
        assert not fast_blood.available()
    monkeypatch.setenv(MODULE, str(file))
    monkeypatch.setenv(DIGEST, hashlib.sha256(file.read_bytes()).hexdigest())
    assert not fast_blood.available()
    data = [(i, i, 0.1 * i, False) for i in range(20)]
    with patch.dict(sys.modules, {"wasmtime": None}):
        monkeypatch.setenv(DIGEST, "bad")
        assert packed.select(_wire(data), 7, False) == sampling.lttb(data, 7)


def _wire(rows):
    return b"".join(struct.pack(">qqd?", *row) for row in rows)


@pytest.mark.parametrize(
    ("header", "abi", "items", "enabled"),
    [
        ('(import "wasi_snapshot_preview1" "clock_time_get" (func))', 1, "i32", False),
        ("", 42, "i32", False),
        ("", 1, "i64", False),
        ("", 1, "", False),
        ("", 1, "i32", True),
    ],
)
def test_module_constraints(header, abi, items, enabled, tmp_path, monkeypatch):
    wasm = pytest.importorskip("wasmtime")
    path = tmp_path / "test.wasm"
    objects = (
        f'(func (export "mlflow_objects") (param i32 i32 i32 {items}) (result i32) unreachable)'
        if items
        else ""
    )
    path.write_bytes(
        wasm.wat2wasm(f"""
        (module
            {header}
            (memory (export "memory") 1)
            (func (export "__wasm_call_ctors"))
            (global $base (mut i32) (i32.const 0))
            (func (export "blood_alloc") (param i32 i32) (result i32)
                global.get $base i32.const 16 i32.add global.set $base global.get $base)
            (func (export "mlflow_abi") (result i32) (i32.const {abi}))
            (func (export "mlflow_catalog") (param i32 i32 i32 i32) (result i32) unreachable)
            (func (export "mlflow_chronological") (param i32 i32 i32 i32) (result i32) unreachable)
            (func (export "mlflow_page") (param i32 i32 i32 i32 i32) (result i32) unreachable)
            (func (export "mlflow_render") (param i32 i32 i32 i32 i32) (result i32) unreachable)
            (func (export "mlflow_select") (param i32 i32 i32 i32 i32 i32) (result i32) unreachable)
            (func (export "mlflow_gather") (param i32 i32 i32 i32 i32 i32) (result i32) unreachable)
            {objects}
            (func (export "mlflow_echo") (param i32 i32 i32 i32) (result i32) (i32.const 1))
            (func (export "mlflow_trap") (param i32 i32 i32 i32) (result i32)
                unreachable)
            (func (export "mlflow_too_long") (param i32 i32 i32 i32) (result i32)
                (i32.const 500))
            (func (export "mlflow_forever") (param i32 i32 i32 i32) (result i32)
                (loop $x (br $x)) (i32.const 0))
            (func (export "mlflow_grow") (param i32 i32 i32 i32) (result i32)
                (memory.grow (i32.const 3000)))
        )
    """)
    )
    monkeypatch.setenv(MODULE, str(path))
    monkeypatch.setenv(DIGEST, "0" * 64)
    assert not fast_blood.available()
    monkeypatch.setenv(DIGEST, hashlib.sha256(path.read_bytes()).hexdigest())
    assert fast_blood.available() is enabled
    if enabled:
        assert fast_blood.invoke("echo", b"value", 1) == b"\x00"
        # This test allocator advances only 16 bytes, causing overlapping buffers.
        assert fast_blood.invoke("echo", b"x" * 17, 1) is None
        for op in ("trap", "too_long", "forever", "grow", "missing"):
            assert fast_blood.invoke(op, b"value", 8) is None
        assert fast_blood.invoke("too_long", b"1", 1 << 30) is None
    link = tmp_path / "link"
    link.symlink_to(path)
    monkeypatch.setenv(MODULE, str(link))
    assert not fast_blood.available()


def test_selection_matches_reference_including_float_and_int64_extremes(compiled):
    rng = random.Random(1385)

    def axis(i, kind):
        return [
            rng.randint(-(2**63), 2**63 - 1),
            0,
            i,
            i // 2,
            rng.randint(-(2**55), 2**55),
            rng.randint(0, 4),
        ][kind % 6]

    for case in range(200):
        n = rng.randint(1, 1500)
        limit = rng.choice([1, 2, 3, 5, rng.randint(4, n + 4), 256, 1024])
        points = []
        for i in range(n):
            gap = rng.random() < 0.1
            y = rng.choice([rng.uniform(-1e100, 1e100), -0.0, 0.0, rng.uniform(-5, 5), 1e-310])
            if case % 12 == 2 and i % 7 == 0:
                y = rng.choice([sys.float_info.max, -sys.float_info.max])
            points.append((axis(i, case), axis(i, case // 6), 0.0 if gap else y, gap))
        wire = _wire(points)
        for legacy, fn in [(True, sampling.interval), (False, sampling.lttb)]:
            reference = _wire(fn(sorted(points), limit))
            assert _wire(packed.select(wire, limit, legacy)) == reference
            assert blood.gather(wire, limit, legacy).raw == reference
        assert blood.chronological(blood.Records(wire)).raw == _wire(
            sorted(points, key=lambda p: p[1])
        )
    assert _calls("select", compiled) == _calls("gather", compiled) == 400
    assert _calls("chronological", compiled) == 200


@pytest.mark.parametrize("columns", [False, True])
def test_json_round_trip_all_coordinate_bits(compiled, columns):
    rng = random.Random(9954566)
    points = []
    for i in range(25000):
        val = struct.unpack(">d", rng.randbytes(8))[0]
        if i % 100 == 0:
            val = rng.choice([-0.0, 0.0, math.nan, math.inf, -math.inf])
        points.append((rng.getrandbits(64) - 2**63, rng.getrandbits(64) - 2**63, val, i % 499 == 0))
    key = 'loss/加ø\n"🥇'
    data = blood.Records(_wire(points))
    raw = blood.render([("123", key, data)], columns=columns)
    rows = json.loads(raw)
    for i, (step, ts, value, gap) in enumerate(points):
        row = rows[0] if columns else rows[i]
        assert row["run_id"] == "123"
        assert row["key"] == key
        assert (row["steps"][i] if columns else row["step"]) == step
        assert (row["timestamps"][i] if columns else row["timestamp"]) == ts
        actual = row["values"][i] if columns else row["value"]
        if gap or math.isnan(value):
            assert actual == "NaN"
        elif math.isinf(value):
            assert actual == ("Infinity" if value > 0 else "-Infinity")
        else:
            assert struct.pack(">d", actual) == struct.pack(">d", value)
    assert _calls("render", compiled) == 1


def test_saturation_falls_back_without_waiting(compiled, monkeypatch):
    points = [(i, i, i / 3, False) for i in range(75)]
    with fast_blood._compile:
        assert not fast_blood.available()
    assert _calls("busy_load", compiled) == 1
    compiled["busy_load"] = fast_blood.counters()["busy_load"]
    with fast_blood._slots, fast_blood._slots:
        assert packed.select(_wire(points), 17, False) == sampling.lttb(points, 17)
    assert _calls("busy_select", compiled) == 1
    compiled["busy_select"] = fast_blood.counters()["busy_select"]
    assert _calls("select", compiled) == 0
    monkeypatch.delenv(MODULE)
    assert not fast_blood.available()


def _normalized(payload):
    for run in payload.get("runs", [payload.get("run")]):
        if run:
            for field in ("tags", "params", "metrics"):
                run["data"].get(field, []).sort(key=lambda item: item["key"])
    return json.dumps(payload, sort_keys=True)


@pytest.mark.parametrize("driver", ["psycopg2", "psycopg"])
def test_authorized_pages_across_databases_and_snapshots(
    compiled, postgres_store, tmp_path, monkeypatch, driver
):
    from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

    pytest.importorskip(driver)
    uri = postgres_store.db_uri.replace("postgresql+psycopg2", f"postgresql+{driver}")
    store = SqlAlchemyStore(uri, tmp_path.as_uri())
    monkeypatch.setattr(handlers, "_tracking_store", store)
    monkeypatch.setenv("MLFLOW_FAST_READS", "true")
    monkeypatch.delenv("MLFLOW_FAST_ARCHIVE_ROOT", raising=False)
    eid = store.create_experiment(f"λ-{driver}", tags=[ExperimentTag("team", 'a"b')])
    ids = []
    for i in range(3):
        rid = store.create_run(eid, "reader", 1, [RunTag("team", 'Q"λ')], f"run-{i}").info.run_id
        series = [Metric("val/λ", step / 11, 500 - step // 2, step // 3) for step in range(370)]
        series.extend([
            Metric("loss", i / 3, 300, -(2**53 + 17)),
            Metric("gap", math.nan, 2**53 + 1, -3),
            Metric("system/gpu", 7.0, 100, -1),
            Metric("zero", -0.0, 1, -4),
        ])
        store.log_batch(rid, series, [Param("p", str(i))], [RunTag("extra", "one\ntwo")])
        store.update_run_info(rid, RunStatus.FINISHED, 1500, None)
        ids.append(rid)

    with project_metrics(False, direct_json=True):
        projected = store.get_run(ids[0])
    assert projected.data.block
    assert math.isnan(projected.data.metrics["gap"])
    assert len(projected.data.to_proto().metrics) == 5
    assert not projected.data.block

    def snapshot(http):
        results = []

        def request(path, **kwargs):
            if "json" in kwargs:
                result = http.post(path, **kwargs)
            else:
                result = http.get(path, query_string=kwargs)
            assert result.status_code == 200, (path, result.data[:400])
            results.append(_normalized(result.json))
            return result.json

        request(f"{API}/runs/get", run_id=ids[0])
        overview = request(f"{API}/runs/get", run_id=ids[0], exclude_system_metrics="true")
        assert len(overview["run"]["data"]["metrics"]) == 4
        request(
            f"{API}/experiments/search",
            json={"filter": f"name = 'λ-{driver}'", "order_by": ["name DESC"], "max_results": 30},
        )
        search = {
            "experiment_ids": [eid],
            "filter": "metrics.`system/gpu` > 0",
            "order_by": ["metrics.loss DESC"],
            "max_results": 2,
            "exclude_system_metrics": True,
        }
        page = request(f"{API}/runs/search", json=search)
        assert [row["info"]["run_id"] for row in page["runs"]] == ids[:0:-1]
        request(f"{API}/runs/search", json={**search, "page_token": page["next_page_token"]})
        for key in ("val/λ", "gap", "zero", "missing"):
            args = {"run_id": ids[0], "metric_key": key}
            request(f"{API}/metrics/get-history", **args)
            page = request(f"{API}/metrics/get-history", **args, max_results=55)
            if token := page.get("next_page_token"):
                request(f"{API}/metrics/get-history", **args, max_results=55, page_token=token)
            request(f"{AJAX}/get-history-bulk", run_id=ids[::-1], metric_key=key, max_results=441)
            request(
                f"{AJAX}/get-history-bulk-interval",
                run_ids=ids,
                metric_key=key,
                max_results=33,
            )
        for fmt in ("metrics", "columns"):
            args = {"run_ids": ids, "metric_keys": ["val/λ", "loss", "gap"], "format": fmt}
            request(f"{AJAX}/get-history-multi", json={**args, "max_points": 256})
            for axis, bounds in (
                ("step", [1, 120]),
                ("timestamp", [300, 490]),
                ("elapsed", [0, 170]),
            ):
                detail = {
                    **args,
                    "x_axis": axis,
                    "x_range": bounds,
                    "detail_offset": 0,
                    "max_points": 99,
                }
                page = request(f"{AJAX}/get-history-multi", json=detail)
                assert page.get("next_detail_token")
                while token := page.get("next_detail_token"):
                    detail.update(detail_offset=page["next_offset"], detail_token=token)
                    page = request(f"{AJAX}/get-history-multi", json=detail)
        return results

    with app.test_client() as http:
        with monkeypatch.context() as disabled:
            disabled.delenv(MODULE)
            baseline = snapshot(http)
        assert snapshot(http) == baseline
        assert _calls("page", compiled) >= 5
        assert _calls("gather", compiled) > 0
        assert _calls("render", compiled) > 0

        root = tmp_path / "archive"
        job = Compactor(store.engine, root)
        for rid in ids:
            assert job.export(rid) == job.verify(rid) == 374
        monkeypatch.setenv("MLFLOW_FAST_ARCHIVE_ROOT", str(root))
        assert snapshot(http) == baseline
        assert _calls("chronological", compiled) > 0
        assert _calls("catalog", compiled) > 0
        # Simulate another writer after both a cache hit and a verified export.
        with monkeypatch.context() as disabled:
            disabled.delenv(MODULE)
            disabled.setenv("MLFLOW_FAST_READS", "false")
            store.log_metric(ids[0], Metric("val/λ", 4.0, 0, 2))
        latest = snapshot(http)
        assert latest != baseline
        with monkeypatch.context() as disabled:
            disabled.delenv(MODULE)
            disabled.delenv("MLFLOW_FAST_ARCHIVE_ROOT")
            assert snapshot(http) == latest
        _assert_no_failures(compiled)
        with patch.object(fast_blood._Module, "run", side_effect=RuntimeError):
            assert snapshot(http) == latest
        for key, count in fast_blood.counters().items():
            if key.startswith("failed_"):
                compiled[key] = count
        assert snapshot(http) == latest

    store.engine.dispose()


def test_cas_plan_reuses_only_verified_identical_objects(compiled, tmp_path, monkeypatch):
    from mlflow.store.artifact.cas_artifact_repo import CasArtifactRepository
    from mlflow.store.artifact.cas_snapshot import snapshot

    root = tmp_path / "raw"
    root.mkdir()
    raw = {"labels": b"xx", "second": b"xx", "unique": b"xy", "empty": b""}
    for path, data in raw.items():
        (root / path).write_bytes(data)
    repo = CasArtifactRepository(root.as_uri(), tmp_path / "mirror")
    with patch.object(repo.backend, "writer", wraps=repo.backend.writer) as writer:
        assert set(snapshot(repo, "export")) == raw.keys()
        assert writer.call_count == len(set(raw.values()))
        assert set(snapshot(repo, "export")) == raw.keys()
        assert writer.call_count == len(set(raw.values()))
    assert _calls("objects", compiled) == 2
    with monkeypatch.context() as disabled:
        disabled.delenv(MODULE)
        assert set(snapshot(repo, "verify")) == raw.keys()
        copy = tmp_path / "expanded"
        assert set(snapshot(repo, "expand", copy)) == raw.keys()
        assert {file.name: file.read_bytes() for file in copy.iterdir()} == raw
        expected = {p.name: p.read_bytes() for p in repo.refs.iterdir()}
        list(snapshot(repo, "export"))
        assert {p.name: p.read_bytes() for p in repo.refs.iterdir()} == expected
    assert set(snapshot(repo, "verify")) == raw.keys()
    repo.close()
