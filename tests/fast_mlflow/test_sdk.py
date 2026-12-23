import os
import subprocess

import pytest

from dev.fast_mlflow.loopback import serve
from mlflow import MlflowClient
from mlflow.entities import Metric
from mlflow.server import handlers
from mlflow.store.artifact.local_artifact_repo import LocalArtifactRepository


@pytest.mark.parametrize("variable", ["MLFLOW_TEST_310_PYTHON", "MLFLOW_TEST_2_PYTHON"])
def test_stock_sdk_both_directions(postgres_store, tmp_path, monkeypatch, variable):
    if not (python := os.environ.get(variable)):
        pytest.skip(f"Install a stock client and set {variable}")
    monkeypatch.setenv("MLFLOW_FAST_CAS_ROOT", str(tmp_path / "cas"))
    raw = tmp_path / "artifacts"
    raw.mkdir()
    with serve(postgres_store, raw) as url:
        client = MlflowClient(tracking_uri=url)
        eid = client.create_experiment(
            f"sdk-{variable}", artifact_location="mlflow-artifacts:/test"
        )
        rid = client.create_run(eid, run_name="sdk-test").info.run_id

        def run_old(phase):
            subprocess.run(
                [
                    python,
                    "-I",
                    "-c",
                    """
import os
import sys
import math
from pathlib import Path
import mlflow
from mlflow import MlflowClient
from mlflow.entities import Metric

eid, rid, phase, version = sys.argv[1:]
assert mlflow.__version__ == version
uri = os.environ["MLFLOW_TRACKING_URI"]
assert uri.startswith("http://127.0.0.1:")
client = MlflowClient(tracking_uri=uri)
assert client.get_experiment(eid).name.startswith("sdk-")
if phase == "write":
    with mlflow.start_run(run_id=rid):
        mlflow.log_param("lr", "0.001")
        mlflow.set_tag("stock", "yes")
        mlflow.log_metric("system/cpu", 7.0)
        mlflow.log_metric("nan", float("nan"))
        client.log_batch(rid, [Metric("loss", i / 37.0, 1700000000000 + i, i) for i in range(500)])
        Path("legacy.bin").write_bytes(bytes(range(256)) * 500)
        mlflow.log_artifact("legacy.bin")
else:
    assert math.isnan(client.get_run(rid).data.metrics["nan"])
    assert client.get_run(rid).data.metrics["system/cpu"] == 7.0
    assert client.search_runs([eid], "params.lr = '0.001'")[0].data.tags["stock"] == "yes"
    assert [m.value.hex() for m in client.get_metric_history(rid, "loss")] == [
        (i / 37.0).hex() for i in range(500)
    ] + [(-1.25).hex()]
    for path in ["legacy.bin", "new.bin"]:
        assert Path(client.download_artifacts(rid, path)).read_bytes() == bytes(range(256)) * 500
    client.log_metric(rid, "resume", 2.0)
""",
                    eid,
                    rid,
                    phase,
                    "3.1.0" if variable == "MLFLOW_TEST_310_PYTHON" else "2.22.2",
                ],
                check=True,
                cwd=tmp_path,
                timeout=100,
                env={
                    "HOME": str(tmp_path),
                    "PATH": os.environ["PATH"],
                    "MLFLOW_TRACKING_URI": url,
                    "MLFLOW_DISABLE_TELEMETRY": "true",
                    "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0",
                    "AWS_EC2_METADATA_DISABLED": "true",
                    "DO_NOT_TRACK": "true",
                    "NO_PROXY": "127.0.0.1,localhost",
                },
            )

        monkeypatch.setenv("MLFLOW_FAST_READS", "false")
        run_old("write")
        monkeypatch.setenv("MLFLOW_FAST_READS", "true")
        assert client.get_run(rid).data.params["lr"] == "0.001"
        assert [m.value for m in client.get_metric_history(rid, "loss")] == [
            i / 37 for i in range(500)
        ]
        client.log_batch(rid, metrics=[Metric("loss", -1.25, 1700000000500, 500)])
        new_file = tmp_path / "new.bin"
        new_file.write_bytes(bytes(range(256)) * 500)
        client.log_artifact(rid, new_file)
        run_old("read")
        assert client.get_run(rid).data.metrics["resume"] == 2.0
        handlers._artifact_repo.close()
        assert len(list((tmp_path / "cas").rglob("*.zst"))) == 1
        monkeypatch.setenv("MLFLOW_FAST_READS", "false")
        monkeypatch.setattr(handlers, "_artifact_repo", LocalArtifactRepository(raw.as_uri()))
        run_old("rollback")
        assert len(postgres_store.get_metric_history(rid, "loss")) == 501
