import os
import subprocess

import pytest

from dev.fast_mlflow.postgres import local_postgres


@pytest.mark.parametrize("driver", ["psycopg2", "psycopg"])
def test_wheel_in_clean_environment(tmp_path, driver):
    if not (python := os.environ.get("MLFLOW_TEST_WHEEL_PYTHON")):
        pytest.skip("Set MLFLOW_TEST_WHEEL_PYTHON to a clean installation of the wheel.")
    with local_postgres() as uri:
        db = uri.replace("+psycopg2:", f"+{driver}:")
        subprocess.run(
            [
                python,
                "-I",
                "-c",
                """
import os
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Metric
from mlflow.server import app, handlers
from mlflow.store.artifact.cas_artifact_repo import CasArtifactRepository
from mlflow.store.tracking.fast.compact import Compactor
from mlflow.store.tracking.fast.history import series
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

assert Path(mlflow.__file__).is_relative_to(Path(sys.prefix))
uri = os.environ["MLFLOW_TRACKING_URI"]
assert "host=/tmp/mlflow-pg-" in uri
root = Path.cwd()
store = SqlAlchemyStore(uri, (root / "artifacts").as_uri())
client = MlflowClient(tracking_uri=uri)
rid = client.create_run("0", run_name="wheel").info.run_id
for start in (0, 500, 1000):
    client.log_batch(rid, [
        Metric("m", i / 37.0, i, i) for i in range(start, start + 500)
    ])
client.set_terminated(rid, "FINISHED", end_time=1700000200000)
handlers._tracking_store = store
active = client.create_run("0", run_name="active").info.run_id
keys = ["a", "b", "c", "d", "e"]
for key in keys:
    client.log_batch(active, [Metric(key, i / 37.0, i, i) for i in range(300)])
initial = series(store, [active], keys, 256)
assert len(initial) == 5 and all(len(group) == 256 for group in initial.values())
assert series(store, [active], keys, 256) == initial
client.log_batch(active, [Metric(key, 123.25, 300, 300) for key in keys])
updated = series(store, [active], keys, 256)
assert all(updated[active, key][-1] == (300, 300, 123.25, False) for key in keys)
assert series(store, [active], keys, 256) == updated
client.set_terminated(active)
baseline = series(store, [rid], ["m"], 1000)[rid, "m"]
assert len(baseline) == 1000
job = Compactor(store.engine, root / "metrics")
assert job.export(rid) == 1500
assert job.verify(rid) == 1500
os.environ["MLFLOW_FAST_ARCHIVE_ROOT"] = str(root / "metrics")
assert series(store, [rid], ["m"], 1000)[rid, "m"] == baseline
repo = CasArtifactRepository((root / "artifacts").as_uri(), root / "cas")
source = root / "example"
source.write_bytes(bytes(range(256)) * 100)
client.log_artifact(rid, str(source))
logical = "0/" + rid + "/artifacts/example"
repo.snapshot_file(logical)
assert b"".join(repo.snapshot_chunks(logical)) == source.read_bytes()
with app.test_client() as http:
    assert b'mlflow-fast-reads' in http.get("/").data
    for ext in ("js", "css"):
        file, = (Path(app.static_folder) / "static" / ext).glob(f"main.*.{ext}")
        for encoding in ("br", "zstd", "gzip"):
            response = http.get(
                f"/static-files/static/{ext}/{file.name}", headers={"Accept-Encoding": encoding}
            )
            assert response.headers["Content-Encoding"] == encoding
            response.close()
    r = http.post("/ajax-api/2.0/mlflow/metrics/get-history-multi",
                  json={"run_ids": [rid], "metric_keys": ["m"]})
    assert [(m["step"], m["timestamp"], m["value"], False) for m in r.json["metrics"]] == baseline
    if os.getenv("MLFLOW_FAST_BLOOD_MODULE"):
        from mlflow.utils.fast_blood import counters
        assert http.get("/api/2.0/mlflow/runs/get", query_string={"run_id": rid}).status_code == 200
        assert http.get("/api/2.0/mlflow/metrics/get-history",
                        query_string={"run_id": rid, "metric_key": "m"}).status_code == 200
        stats = counters()
        for op in ("page", "select", "objects", "catalog", "chronological", "render"):
            assert stats[op] > 0, stats
        assert not any(key.startswith("failed_") for key in stats)
os.environ["MLFLOW_FAST_READS"] = "false"
assert [p.value.hex() for p in client.get_metric_history(rid, "m")] == [
    (i / 37).hex() for i in range(1500)
]
assert Path(client.download_artifacts(rid, "example")).read_bytes() == source.read_bytes()
repo.close()
store.engine.dispose()
""",
            ],
            check=True,
            cwd=tmp_path,
            timeout=90,
            env={
                **{
                    k: os.environ[k]
                    for k in ("MLFLOW_FAST_BLOOD_MODULE", "MLFLOW_FAST_BLOOD_SHA256")
                    if k in os.environ
                },
                "HOME": str(tmp_path),
                "PATH": os.environ["PATH"],
                "MLFLOW_TRACKING_URI": db,
                "MLFLOW_FAST_READS": "true",
                "MLFLOW_DISABLE_TELEMETRY": "true",
                "DO_NOT_TRACK": "true",
                "MLFLOW_MODEL_CATALOG_URI": "",
                "AWS_EC2_METADATA_DISABLED": "true",
            },
        )
