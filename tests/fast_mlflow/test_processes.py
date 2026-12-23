import os
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import pytest

from dev.fast_mlflow.loopback import installed_server
from dev.fast_mlflow.postgres import local_postgres, require_fixture
from mlflow.entities import Metric
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore


@pytest.mark.skipif(os.name == "nt", reason="Gunicorn and descriptor passing require POSIX")
def test_installed_asgi_wsgi_rollback(tmp_path):
    if not (python := os.environ.get("MLFLOW_TEST_WHEEL_PYTHON")):
        pytest.skip("Set MLFLOW_TEST_WHEEL_PYTHON to the independently installed wheel.")
    with local_postgres() as uri:
        # Initialize a new schema once before starting workers.
        store = SqlAlchemyStore(uri, "mlflow-artifacts:/")
        store.engine.dispose()
        data = bytes(range(256)) * 1000
        multi = "/ajax-api/2.0/mlflow/metrics/get-history-multi"
        steps = []
        for i, (sgi, fast) in enumerate([
            ("uvicorn", True),
            ("gunicorn", True),
            ("uvicorn", False),
        ]):
            with installed_server(python, uri, tmp_path, sgi, fast) as (http, client):
                assert (b'name="mlflow-fast-reads"' in http.get("/").content) is fast
                if i == 0:
                    rid = client.create_run("0", run_name="restart").info.run_id
                    client.log_param(rid, "start", "asgi")
                else:
                    assert client.get_run(rid).data.params["start"] == "asgi"
                batch = [Metric("loss", k / 37, 1000 + k, k) for k in range(i * 500, i * 500 + 500)]
                client.log_batch(rid, metrics=batch)
                steps.extend((m.step, m.timestamp, m.value.hex()) for m in batch)
                assert [
                    (m.step, m.timestamp, m.value.hex())
                    for m in client.get_metric_history(rid, "loss")
                ] == steps
                r = http.get(
                    "/api/2.0/mlflow/metrics/get-history",
                    params={"run_id": rid, "metric_key": "loss"},
                    headers={"Accept-Encoding": "gzip"},
                )
                assert r.status_code == 200
                assert len(r.json()["metrics"]) == len(steps)
                assert (r.headers.get("Content-Encoding") == "gzip") is fast
                response = http.post(multi, json={"run_ids": [rid], "metric_keys": ["loss"]})
                assert response.status_code == (200 if fast else 404)
                if fast:
                    assert len(response.json()["metrics"]) == len(steps)
                for j in range(i + 1):
                    name = f"0/{rid}/artifacts/file-{j}"
                    path = "/api/2.0/mlflow-artifacts/artifacts/" + name
                    if j == i:
                        http.put(path, content=data).raise_for_status()
                    assert http.get(path).content == data
                    assert (tmp_path / "raw" / name).read_bytes() == data
        assert len(list((tmp_path / "cas").rglob("*.zst"))) == 1
        for i in (0, 1):
            assert (tmp_path / "cas" / "refs" / "0" / rid / "artifacts" / f"file-{i}").is_file()


def test_harness_rejects_modified_and_expired_urls(monkeypatch):
    with local_postgres() as uri:
        require_fixture(uri)
        require_fixture(uri.replace("/postgres?", "/fixture_clone?"))
        with pytest.raises(ValueError, match="live temporary database"):
            require_fixture(uri + "&hostaddr=127.0.0.1")
        with monkeypatch.context() as mp:
            mp.setenv("PGHOSTADDR", "127.0.0.1")
            with pytest.raises(ValueError, match="live temporary database"):
                require_fixture(uri)
    with pytest.raises(ValueError, match="live temporary database"):
        require_fixture(uri)


_ASYNC_WRITER = """
import os
import sys
import time
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

rank, version, run_id = sys.argv[1:]
assert mlflow.__version__ == version
assert os.environ["MLFLOW_TRACKING_URI"].startswith("http://127.0.0.1:")
client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
tag = f"worker-{rank}"
(Path.cwd() / "ready").touch()
start = time.monotonic()
while not (Path.cwd().parent / "start").exists():
    assert time.monotonic() - start < 60
    time.sleep(0.01)
for batch in range(6):
    metrics = [
        Metric(f"{tag}/{key}", (i + int(rank)) / d, 1700100000000 + i, i)
        for i in range(batch * 200, batch * 200 + 200)
        for key, d in (("loss", 13), ("score", 37))
    ]
    ticket = client.log_batch(
        run_id,
        metrics=metrics,
        params=[Param(tag, version)] if batch == 0 else [],
        tags=[RunTag(f"{tag}-batch", str(batch))],
        synchronous=False,
    )
    ticket.wait()
    if batch == 0:
        (Path.cwd() / "weights.bin").write_bytes(bytes(range(256)) * 100)
        client.log_artifact(run_id, "weights.bin", artifact_path=tag)
    time.sleep(0.015)
"""


@pytest.mark.skipif(os.name == "nt", reason="Gunicorn and descriptor passing require POSIX")
def test_three_sdk_versions_log_asynchronously_to_one_run(tmp_path, monkeypatch, artifact_cache):
    from mlflow.version import VERSION

    versions = (
        (os.environ.get("MLFLOW_TEST_2_PYTHON"), "2.22.2"),
        (os.environ.get("MLFLOW_TEST_310_PYTHON"), "3.1.0"),
        (os.environ.get("MLFLOW_TEST_WHEEL_PYTHON"), VERSION),
    )
    if any(not interpreter for interpreter, _ in versions):
        pytest.skip("Set all three independent SDK interpreters.")
    wheel = versions[-1][0]
    with local_postgres() as uri:
        store = SqlAlchemyStore(uri, "mlflow-artifacts:/")
        store.engine.dispose()
        work = tmp_path / "server"
        with installed_server(wheel, uri, work, "gunicorn", True, threads=8) as (http, client):
            rid = client.create_run("0", run_name="three-writers").info.run_id
            keys = [f"worker-{i}/{key}" for i in range(3) for key in ("loss", "score")]
            limits = [0, 0, 0]

            def read_snapshot():
                response = http.post(
                    "/ajax-api/2.0/mlflow/metrics/get-history-multi",
                    json={
                        "run_ids": [rid],
                        "metric_keys": keys,
                        "max_points": 1200,
                        "format": "columns",
                    },
                )
                response.raise_for_status()
                result = {s["key"]: s for s in response.json()["series"]}
                for i in range(3):
                    count = len(result.get(f"worker-{i}/loss", {}).get("steps", []))
                    assert limits[i] <= count <= 1200
                    assert count % 200 == 0
                    limits[i] = count
                    for key, divisor in (("loss", 13), ("score", 37)):
                        name = f"worker-{i}/{key}"
                        if not count:
                            assert name not in result
                            continue
                        series = result[name]
                        assert series["steps"] == list(range(count))
                        assert series["timestamps"] == [1700100000000 + j for j in range(count)]
                        assert series["values"] == [(j + i) / divisor for j in range(count)]

            processes = []
            try:
                for i, (interpreter, version) in enumerate(versions):
                    home = tmp_path / str(i)
                    home.mkdir()
                    processes.append(
                        subprocess.Popen(
                            [interpreter, "-I", "-c", _ASYNC_WRITER, str(i), version, rid],
                            cwd=home,
                            env={
                                "HOME": str(home),
                                "PATH": str(Path(interpreter).parent),
                                "TMPDIR": str(home),
                                "NO_PROXY": "127.0.0.1,localhost",
                                "MLFLOW_TRACKING_URI": str(http.base_url).rstrip("/"),
                                "MLFLOW_DISABLE_TELEMETRY": "true",
                                "DO_NOT_TRACK": "true",
                                "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
                                "AWS_EC2_METADATA_DISABLED": "true",
                                "MLFLOW_MODEL_CATALOG_URI": "",
                            },
                        )
                    )
                deadline = time.monotonic() + 60
                while not all((tmp_path / str(i) / "ready").exists() for i in range(3)):
                    assert all(p.poll() is None for p in processes)
                    assert time.monotonic() < deadline
                    time.sleep(0.02)
                read_snapshot()
                assert limits == [0] * 3
                (tmp_path / "start").touch()
                observations = 0
                while any(p.poll() is None for p in processes):
                    assert time.monotonic() < deadline
                    read_snapshot()
                    observations += 1
                    time.sleep(0.01)
                assert [p.wait() for p in processes] == [0] * 3
                assert observations > 0
                read_snapshot()
                assert limits == [1200] * 3
            finally:
                for p in processes:
                    if p.poll() is None:
                        p.kill()
                    p.wait(timeout=10)
        # Reopen through the ordinary reader after a real process boundary.
        monkeypatch.setenv("MLFLOW_FAST_READS", "false")
        with installed_server(wheel, uri, work, "uvicorn", False) as (_, client):
            run = client.get_run(rid)
            assert run.info.status == "RUNNING"
            for i, (_, version) in enumerate(versions):
                name = f"worker-{i}"
                assert run.data.params[name] == version
                assert run.data.tags[f"{name}-batch"] == "5"
                for key, divisor in (("loss", 13), ("score", 37)):
                    actual = client.get_metric_history(rid, f"{name}/{key}")
                    assert [(p.step, p.timestamp, p.value.hex()) for p in actual] == [
                        (j, 1700100000000 + j, ((j + i) / divisor).hex()) for j in range(1200)
                    ]
                path = client.download_artifacts(rid, f"{name}/weights.bin", str(tmp_path))
                assert Path(path).read_bytes() == bytes(range(256)) * 100
            client.set_terminated(rid)


@pytest.mark.skipif(os.name == "nt", reason="Gunicorn and descriptor passing require POSIX")
def test_mixed_workers_can_continue_each_others_pages(tmp_path, monkeypatch):
    from mlflow.store.artifact.cas_artifact_repo import CasArtifactRepository
    from mlflow.store.artifact.cas_snapshot import snapshot
    from mlflow.store.tracking.fast.compact import Compactor
    from mlflow.utils import fast_blood

    wheel = os.environ.get("MLFLOW_TEST_WHEEL_PYTHON")
    if not wheel or not os.environ.get("MLFLOW_FAST_BLOOD_MODULE"):
        pytest.skip("Requires the installed wheel and the Blood module")
    assert fast_blood.available()
    parent = os.environ.get("MLFLOW_TEST_PARENT_WHEEL_PYTHON", wheel)
    api = "/ajax-api/2.0/mlflow/metrics/get-history-multi"
    content = bytes(range(256)) * 300
    with local_postgres() as uri:
        store = SqlAlchemyStore(uri, "mlflow-artifacts:/")
        job = Compactor(store.engine, tmp_path / "archive")
        with ExitStack() as servers:
            with monkeypatch.context() as disabled:
                disabled.delenv("MLFLOW_FAST_BLOOD_MODULE")
                disabled.delenv("MLFLOW_FAST_BLOOD_SHA256")
                python, writer = servers.enter_context(
                    installed_server(parent, uri, tmp_path, "uvicorn", True, archive=True)
                )
                rid = writer.create_run("0", run_name="mixed-workers").info.run_id
                for start in range(0, 1500, 500):
                    writer.log_batch(
                        rid,
                        metrics=[
                            Metric("loss", i / 37, 5000 - i, i) for i in range(start, start + 500)
                        ],
                    )
                writer.set_terminated(rid, "FINISHED", end_time=1700001000000)
                assert job.export(rid) == 1500
            assert job.verify(rid) == 1500
            blood, other = servers.enter_context(
                installed_server(wheel, uri, tmp_path, "gunicorn", True, archive=True)
            )
            base = {"run_ids": [rid], "metric_keys": ["loss"], "format": "columns"}
            sampled = {**base, "max_points": 256}
            expected = python.post(api, json=sampled).raise_for_status().json()
            assert len(expected["series"][0]["steps"]) == 256
            assert blood.post(api, json=sampled).raise_for_status().json() == expected
            # Reverse the producer and verifier, leaving both workers running.
            assert job.export(rid) == 1500
            with monkeypatch.context() as disabled:
                disabled.delenv("MLFLOW_FAST_BLOOD_MODULE")
                assert job.verify(rid) == 1500
            for http in (blood, python):
                assert http.post(api, json=sampled).raise_for_status().json() == expected
            artifact = f"/api/2.0/mlflow-artifacts/artifacts/0/{rid}/artifacts/"
            for i, (src, dst) in enumerate(((python, blood), (blood, python))):
                path = artifact + f"copy-{i}"
                src.put(path, content=content).raise_for_status()
                assert dst.get(path).raise_for_status().content == content

            rows = [(i, 5000 - i, i / 37) for i in range(1500)]
            stale = {}
            for axis, bounds in (
                ("step", [0, 1499]),
                ("timestamp", [3501, 5000]),
                ("elapsed", [0, 1499]),
            ):
                args = {**base, "x_range": bounds, "x_axis": axis, "max_points": 500}
                continuation = {"detail_offset": 0}
                seen = []
                for i, worker in enumerate((python, blood, python)):
                    page = worker.post(api, json=args | continuation).raise_for_status().json()
                    (curve,) = page["series"]
                    seen.extend(
                        zip(curve["steps"], curve["timestamps"], curve["values"], strict=True)
                    )
                    if i < 2:
                        continuation = {
                            "detail_offset": page["next_offset"],
                            "detail_token": page["next_detail_token"],
                        }
                        if i == 0 and axis == "step":
                            stale = args | continuation
                    else:
                        assert "next_offset" not in page
                assert seen == (rows if axis == "step" else rows[::-1])

            other.log_metric(rid, "loss", -1.0, timestamp=4999, step=1)
            for http in (python, blood):
                assert http.post(api, json=stale).status_code == 409
            expected_rows = sorted([*rows, (1, 4999, -1.0)], key=lambda p: (p[1], p[0], p[2]))
            for client in (writer, other):
                points = client.get_metric_history(rid, "loss")
                assert [(m.step, m.timestamp, m.value) for m in points] == expected_rows

        repo = CasArtifactRepository((tmp_path / "raw").as_uri(), tmp_path / "cas")
        try:
            assert len(list(snapshot(repo, "verify"))) == 2
            assert len(list(repo.root.rglob("*.zst"))) == 1
        finally:
            repo.close()
            store.engine.dispose()
