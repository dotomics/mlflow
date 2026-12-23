import os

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
