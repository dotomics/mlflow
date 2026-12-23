import io
import json
import os
import select
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest
import sqlalchemy as sa

from dev.fast_mlflow.postgres import local_postgres
from mlflow import MlflowClient
from mlflow.entities import Metric
from mlflow.exceptions import MlflowException
from mlflow.store.artifact.artifact_repo import ArtifactRepository
from mlflow.store.db import utils
from mlflow.store.tracking.fast.compact import Compactor
from mlflow.store.tracking.fast.legacy import Legacy310Reader
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracking._tracking_service import utils as tracking_utils


def _stock(python, uri, work, action, rid="", source=""):
    result = subprocess.run(
        [
            python,
            "-I",
            "-c",
            """
import json
import math
import sys
from pathlib import Path
uri, action, rid, source = sys.argv[1:]
if source:
    sys.path.insert(0, source)
import mlflow
from mlflow import MlflowClient
from mlflow.entities import Dataset, DatasetInput, InputTag, LoggedModelInput
from mlflow.entities import LoggedModelOutput, Metric

if source:
    from mlflow.store.tracking import sqlalchemy_store
    assert Path(mlflow.__file__).resolve().is_relative_to(Path(source).resolve())
    assert Path(sqlalchemy_store.__file__).resolve().is_relative_to(Path(source).resolve())
    assert not hasattr(sqlalchemy_store.SqlAlchemyStore, "_use_fast_reads")
else:
    assert mlflow.__version__ == "3.1.0"
assert "host=/tmp/mlflow-pg-" in uri
client = MlflowClient(tracking_uri=uri)
if action == "seed":
    eid = client.create_experiment("legacy", Path("raw").resolve().as_uri(), tags={"origin": "old"})
    rid = client.create_run(eid, tags={"tag": "original"}, run_name="first").info.run_id
    client.log_param(rid, "lr", "0.001")
    model = client.create_logged_model(eid, name="checkpoint", source_run_id=rid)
    dataset = Dataset("training", "abc123", "local", '{"path":"synthetic"}')
    client.log_inputs(
        rid, datasets=[DatasetInput(dataset, [InputTag("mlflow.data.context", "train")])],
        models=[LoggedModelInput(model.model_id)],
    )
    client.log_outputs(rid, [LoggedModelOutput(model.model_id, step=42)])
    client.log_batch(rid, [
        Metric("loss", i / 37.0, 1700000000000 + i, i - 11)
        for i in range(500)
    ] + [Metric("system/λ", float("nan"), 1700000000000, -1)])
    Path("raw.bin").write_bytes(bytes(range(256)) * 100)
    client.log_artifact(rid, "raw.bin", "dir")
    client.set_terminated(rid, "FINISHED", end_time=1700000200000)
elif action == "append":
    client.log_metric(rid, "loss", -1.0, timestamp=1700000999999, step=600)
if source and action != "seed":
    assert Path(client.download_artifacts(rid, "dir/new.bin")).read_bytes() == bytes(range(254))
run = client.get_run(rid)
assert run.data.params["lr"] == "0.001"
assert run.data.tags["tag"] == "original"
assert math.isnan(run.data.metrics["system/λ"])
assert Path(client.download_artifacts(rid, "dir/raw.bin")).read_bytes() == bytes(range(256)) * 100
assert not client.search_runs([run.info.experiment_id])[0].inputs.model_inputs
print(json.dumps({
    "eid": run.info.experiment_id,
    "rid": rid,
    "uri": run.info.artifact_uri,
    "input_model": run.inputs.model_inputs[0].model_id,
    "output_model": run.outputs.model_outputs[0].model_id,
    "points": [
        (m.step, m.timestamp, m.value.hex()) for m in client.get_metric_history(rid, "loss")
    ],
}))
""",
            uri,
            action,
            rid,
            source,
        ],
        cwd=work,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        env={
            "HOME": str(work),
            "PATH": os.environ["PATH"],
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "DO_NOT_TRACK": "true",
            "MLFLOW_TRACKING_URI": uri,
            "AWS_EC2_METADATA_DISABLED": "true",
        },
    )
    return json.loads(result.stdout.splitlines()[-1])


def _psql(uri, file):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
    subprocess.run(
        [
            "psql",
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-f",
            f"dev/fast_mlflow/{file}",
            uri.replace("postgresql+psycopg2:", "postgresql:"),
        ],
        env=env,
        check=True,
    )


def _dump(uri):
    """Compare every column, constraint, index, sequence and row in the old database.

    Exclude the test role's grants and pg_dump's random psql restriction key.
    """
    assert "host=/tmp/mlflow-pg-" in uri
    raw = subprocess.check_output(
        ["pg_dump", "--no-owner", "--no-acl", uri.replace("postgresql+psycopg2:", "postgresql:")],
        env={k: v for k, v in os.environ.items() if not k.startswith("PG")},
    )
    return [s for s in raw.splitlines() if not s.startswith((b"\\restrict ", b"\\unrestrict "))]


def _assert_matches(reader, data):
    rid = data["rid"]
    eid = data["eid"]
    experiment = reader.get_experiment(eid)
    assert experiment.name == "legacy"
    assert experiment.tags == {"origin": "old"}
    experiments = reader.search_experiments(filter_string="tags.origin = 'old'")
    assert [e.experiment_id for e in experiments] == [eid]
    run = reader.get_run(rid)
    assert run.info.artifact_uri == data["uri"]
    assert run.data.params == {"lr": "0.001"}
    assert run.data.tags["tag"] == "original"
    assert run.data.metrics["system/λ"] != run.data.metrics["system/λ"]
    runs = reader.search_runs([eid], "params.lr = '0.001'", 1, order_by=["metrics.loss DESC"])
    assert [r.info.run_id for r in runs] == [rid]
    # As in both stock servers, get_run includes input models while the
    # paged search result includes dataset inputs and omits input models.
    assert [m.model_id for m in run.inputs.model_inputs] == [data["input_model"]]
    assert not runs[0].inputs.model_inputs
    for found in [run, runs[0]]:
        (dataset,) = found.inputs.dataset_inputs
        assert dataset.dataset.name == "training"
        assert dataset.dataset.digest == "abc123"
        assert [(t.key, t.value) for t in dataset.tags] == [("mlflow.data.context", "train")]
        assert [(m.model_id, m.step) for m in found.outputs.model_outputs] == [
            (data["output_model"], 42)
        ]
    assert [
        [m.step, m.timestamp, m.value.hex()] for m in reader.get_metric_history(rid, "loss")
    ] == data["points"]
    assert len(reader.get_metric_history_bulk([rid], "loss", 1000)) == len(data["points"])
    assert len(reader.get_metric_history_bulk_interval([rid], "loss", 120, None, None)) == 120


@pytest.mark.skipif(
    not os.environ.get("MLFLOW_TEST_310_PYTHON"), reason="requires stock MLflow 3.1.0"
)
def test_read_back_without_migration_and_on_independent_upgrade(tmp_path, monkeypatch):
    assert shutil.which("psql")
    python = os.environ["MLFLOW_TEST_310_PYTHON"]
    with local_postgres() as uri:
        original = _stock(python, uri, tmp_path, "seed")
        rid = original["rid"]
        engine = sa.create_engine(uri, poolclass=sa.pool.NullPool)
        assert utils._get_schema_version(engine) == utils.MLFLOW_310_REVISION
        initial_dump = _dump(uri)
        for enabled in ("false", "true"):
            monkeypatch.setenv("MLFLOW_FAST_READS", enabled)
            with pytest.raises(MlflowException, match="Refusing to automatically migrate"):
                SqlAlchemyStore(uri, tmp_path.as_uri())
        SqlAlchemyStore._engine_map.pop(uri).dispose()
        # Exercise the actual startup boundary in a fresh process, without
        # opening a listening socket or inheriting a cached store.
        if wheel := os.environ.get("MLFLOW_TEST_WHEEL_PYTHON"):
            subprocess.run(
                [
                    wheel,
                    "-I",
                    "-c",
                    """
import os
from mlflow.exceptions import MlflowException
from mlflow.server.handlers import initialize_backend_stores

uri = os.environ["MLFLOW_TRACKING_URI"]
assert "host=/tmp/mlflow-pg-" in uri
try:
    initialize_backend_stores(uri, uri, "mlflow-artifacts:/")
except MlflowException as exc:
    assert "Refusing to automatically migrate" in str(exc)
    assert "6953534de441" in str(exc)
else:
    raise AssertionError("Startup accepted the old schema")
""",
                ],
                cwd=tmp_path,
                timeout=60,
                check=True,
                env={
                    "PATH": str(Path(wheel).parent),
                    "HOME": str(tmp_path),
                    "TMPDIR": str(tmp_path),
                    "MLFLOW_TRACKING_URI": uri,
                    "MLFLOW_FAST_READS": "true",
                    "MLFLOW_DISABLE_TELEMETRY": "true",
                    "MLFLOW_MODEL_CATALOG_URI": "",
                    "DO_NOT_TRACK": "true",
                    "AWS_EC2_METADATA_DISABLED": "true",
                },
            )
            assert _dump(uri) == initial_dump
        # Use a real non-owner with no UPDATE, INSERT, DDL or DELETE grants.
        with engine.begin() as conn:
            conn.execute(sa.text("CREATE ROLE legacy_reader LOGIN"))
            conn.execute(sa.text("GRANT SELECT ON ALL TABLES IN SCHEMA public TO legacy_reader"))
        legacy = Legacy310Reader(uri.replace("postgres@", "legacy_reader@"))
        _assert_matches(legacy, original)
        assert not hasattr(legacy, "log_metric")
        with pytest.raises(MlflowException, match="read-only"):
            with legacy._store.ManagedSessionMaker(read_only=False):
                pytest.fail("unexpected write access")
        with legacy._store.ManagedSessionMaker() as session:
            assert session.scalar(sa.text("SHOW transaction_read_only")) == "on"
            assert session.scalar(sa.text("SELECT current_user")) == "legacy_reader"
            assert not session.scalar(
                sa.text("SELECT has_table_privilege('metrics', 'INSERT, UPDATE, DELETE, TRUNCATE')")
            )
        root = tmp_path / "archive"
        job = Compactor(engine, root)
        job.export(rid)
        job.verify(rid)
        monkeypatch.setenv("MLFLOW_FAST_ARCHIVE_ROOT", str(root))
        _assert_matches(legacy, original)
        chart = legacy.get_metric_history_multi([rid], ["loss", "system/λ"], 1000)
        assert [[p.step, p.timestamp, p.value.hex()] for p in chart[rid, "loss"]] == original[
            "points"
        ]
        assert _dump(uri) == initial_dump
        assert _stock(python, uri, tmp_path, "read", rid) == original
        # Independently test index installation twice and ensure the old
        # server can still write after both index creation and verification.
        _psql(uri, "inspect.sql")
        for _ in range(2):
            _psql(uri, "online.sql")
        updated = _stock(python, uri, tmp_path, "append", rid)
        assert updated["points"][:-1] == original["points"]
        _assert_matches(legacy, updated)
        chart = legacy.get_metric_history_multi([rid], ["loss"], 1000)
        assert [[p.step, p.timestamp, p.value.hex()] for p in chart[rid, "loss"]] == updated[
            "points"
        ]
        assert utils._get_schema_version(engine) == utils.MLFLOW_310_REVISION
        # PostgreSQL clones the disposable database. Only the clone is upgraded.
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(sa.text("CREATE DATABASE upgrade_test TEMPLATE postgres"))
        clone_uri = uri.replace("/postgres?", "/upgrade_test?")
        assert clone_uri != uri
        clone = sa.create_engine(clone_uri)
        utils._upgrade_db(clone)
        with pytest.raises(MlflowException, match="3.1.0"):
            Legacy310Reader(clone_uri)
        store = SqlAlchemyStore(clone_uri, tmp_path.as_uri())
        try:
            _assert_matches(store, updated)
            assert _stock(python, uri, tmp_path, "read", rid) == updated
            assert utils._get_schema_version(engine) == utils.MLFLOW_310_REVISION
        finally:
            store.engine.dispose()
            clone.dispose()


@pytest.fixture
def artifact_cache(monkeypatch):
    # The SDK also creates temporary download repositories outside its cache.
    pools = []
    create = ArtifactRepository._create_thread_pool

    def pool_for_test(repo):
        pool = create(repo)
        pools.append(pool)
        return pool

    monkeypatch.setattr(ArtifactRepository, "_create_thread_pool", pool_for_test)
    cache = OrderedDict()
    monkeypatch.setattr(tracking_utils, "_artifact_repos_cache", cache)
    yield cache
    for pool in pools:
        pool.shutdown(wait=True)


@contextmanager
def _old_server(python, uri, work):
    with subprocess.Popen(
        [
            python,
            "-I",
            "-c",
            """
import os
import sys
import threading
from pathlib import Path
import mlflow
from mlflow import server
from werkzeug.serving import make_server

assert mlflow.__version__ == "3.1.0"
uri = os.environ["MLFLOW_TRACKING_URI"]
assert "host=/tmp/mlflow-pg-" in uri
os.environ[server.BACKEND_STORE_URI_ENV_VAR] = uri
os.environ[server.REGISTRY_STORE_URI_ENV_VAR] = uri
os.environ[server.ARTIFACT_ROOT_ENV_VAR] = "mlflow-artifacts:/"
os.environ[server.SERVE_ARTIFACTS_ENV_VAR] = "true"
os.environ[server.ARTIFACTS_DESTINATION_ENV_VAR] = Path("proxy").resolve().as_uri()
with make_server("127.0.0.1", 0, server.app, threaded=True) as http:
    thread = threading.Thread(target=http.serve_forever)
    thread.start()
    try:
        print(http.server_port, flush=True)
        sys.stdin.readline()
    finally:
        http.shutdown()
        thread.join()
""",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        cwd=work,
        env={
            "HOME": str(work),
            "PATH": os.environ["PATH"],
            "MLFLOW_TRACKING_URI": uri,
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "DO_NOT_TRACK": "true",
            "AWS_EC2_METADATA_DISABLED": "true",
            "NO_PROXY": "127.0.0.1,localhost",
        },
    ) as proc:
        try:
            assert select.select([proc.stdout], [], [], 30)[0]
            port = int(proc.stdout.readline())
            yield f"http://127.0.0.1:{port}"
        finally:
            try:
                proc.communicate("\n", timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                raise
            assert proc.returncode == 0


@pytest.mark.skipif(
    not os.environ.get("MLFLOW_TEST_310_PYTHON"), reason="requires stock MLflow 3.1.0"
)
def test_new_sdk_against_legacy_server_during_index_build(tmp_path, monkeypatch, artifact_cache):
    python = os.environ["MLFLOW_TEST_310_PYTHON"]
    with local_postgres() as uri:
        initial = _stock(python, uri, tmp_path, "seed")
        with _old_server(python, uri, tmp_path) as url:
            monkeypatch.setenv("MLFLOW_TRACKING_URI", url)
            monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
            client = MlflowClient(tracking_uri=url)
            assert client.get_run(initial["rid"]).data.params["lr"] == "0.001"
            eid = client.create_experiment("reverse", artifact_location="mlflow-artifacts:/reverse")
            rid = client.create_run(eid, run_name="writing").info.run_id
            client.log_param(rid, "lr", "3e-4")
            client.set_tag(rid, "test", "reverse")
            client.log_metric(rid, "new", 0.0, timestamp=0, step=0)
            engine = sa.create_engine(uri, poolclass=sa.pool.NullPool)
            # Hold a writer's relation lock on this synthetic table, without
            # modifying any rows. CREATE INDEX CONCURRENTLY waits for it, so
            # we can exercise the old server during a real build phase.
            with (
                ThreadPoolExecutor(1, thread_name_prefix="index") as pool,
                engine.connect() as busy,
                engine.connect().execution_options(isolation_level="AUTOCOMMIT") as monitor,
            ):
                busy.execute(sa.text("UPDATE metrics SET value=value WHERE FALSE"))
                future = pool.submit(_psql, uri, "online.sql")
                deadline = time.monotonic() + 4
                while not monitor.scalar(
                    sa.text(
                        "SELECT count(*) FROM pg_stat_progress_create_index "
                        "WHERE relid='metrics'::regclass"
                    )
                ):
                    assert not future.done()
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
                client.log_batch(rid, metrics=[Metric("new", i / 37, i, i) for i in range(1, 200)])
                assert not future.done()
                busy.rollback()
                future.result(timeout=10)
            artifact = tmp_path / "reverse.bin"
            data = bytes(range(256)) * 100
            artifact.write_bytes(data)
            client.log_artifact(rid, artifact)
            client.set_terminated(rid, "FINISHED", end_time=1700000200000)
            legacy = Legacy310Reader(uri)
            assert legacy.get_run(rid).data.tags["test"] == "reverse"
            assert legacy.get_run(rid).data.params["lr"] == "3e-4"
            assert utils._get_schema_version(engine) == utils.MLFLOW_310_REVISION
            snapshot = Compactor(engine, tmp_path / "archive")
            assert snapshot.export(rid) == snapshot.verify(rid) == 200
            assert Path(client.download_artifacts(rid, artifact.name)).read_bytes() == data
            assert (
                tmp_path / "proxy" / "reverse" / rid / "artifacts" / artifact.name
            ).read_bytes() == data
            client.log_metric(rid, "new", 200 / 37, timestamp=200, step=200)
            for reader in (legacy, client):
                assert [p.value.hex() for p in reader.get_metric_history(rid, "new")] == [
                    (i / 37).hex() for i in range(201)
                ]
        # Restart the stock server on exactly the same DB and files.
        for repo in artifact_cache.values():
            repo.thread_pool.shutdown(wait=True)
        artifact_cache.clear()
        with _old_server(python, uri, tmp_path) as url:
            monkeypatch.setenv("MLFLOW_TRACKING_URI", url)
            client = MlflowClient(tracking_uri=url)
            assert len(client.get_metric_history(rid, "new")) == 201
            assert Path(client.download_artifacts(rid, artifact.name)).read_bytes() == data


@pytest.mark.skipif(
    not all(shutil.which(p) for p in ("pg_ctl", "initdb", "psql", "pg_dump")),
    reason="requires PostgreSQL binaries",
)
@pytest.mark.parametrize(
    "unexpected",
    [
        "CREATE INDEX idx_runs_exp_lifecycle_start ON runs (start_time)",
        "CREATE INDEX idx_runs_exp_lifecycle_start "
        "ON runs (experiment_id, lifecycle_stage, start_time DESC) INCLUDE (other_field)",
        "CREATE INDEX index_metrics_run_uuid_key_step "
        "ON metrics (run_uuid, key, step) INCLUDE (value)",
        "CREATE UNIQUE INDEX index_metrics_run_uuid_key_step ON metrics (run_uuid, key, step)",
        "ALTER TABLE runs RENAME COLUMN start_time TO wrong_column",
    ],
)
def test_unexpected_index_stops_both_builds(unexpected):
    pytest.importorskip("psycopg2")
    with local_postgres() as uri:
        engine = sa.create_engine(uri, poolclass=sa.pool.NullPool)
        with engine.begin() as conn:
            conn.execute(
                sa.text("""
                CREATE TABLE metrics (run_uuid text, key text, step bigint, value float8,
                                      "timestamp" bigint, is_nan boolean)
            """)
            )
            conn.execute(
                sa.text("""
                CREATE TABLE runs (experiment_id integer, lifecycle_stage text,
                                   start_time bigint, other_field integer)
            """)
            )
            conn.execute(sa.text(unexpected))
        before = _dump(uri)
        with pytest.raises(subprocess.CalledProcessError, match="non-zero exit"):
            _psql(uri, "online.sql")
        assert _dump(uri) == before


def test_unmodified_fork_round_trip_on_current_schema(tmp_path, monkeypatch):
    # Use actual pre-change code for both initial creation and final rollback.
    if not (source := os.environ.get("MLFLOW_TEST_BASE_SOURCE")):
        pytest.skip("Set MLFLOW_TEST_BASE_SOURCE to the original fork checkout.")
    from mlflow.store.artifact.cas_artifact_repo import CasArtifactRepository

    with local_postgres() as uri:
        initial = _stock(sys.executable, uri, tmp_path, "seed", source=source)
        rid = initial["rid"]
        monkeypatch.setenv("MLFLOW_FAST_READS", "true")
        store = SqlAlchemyStore(uri, tmp_path.as_uri())
        repo = CasArtifactRepository((tmp_path / "raw").as_uri(), tmp_path / "cas")
        try:
            _assert_matches(store, initial)
            store.log_metric(rid, Metric("loss", -0.75, 1700000900000, 550))
            repo.log_artifact_from_stream(
                io.BytesIO(bytes(range(254))), "new.bin", f"{rid}/artifacts/dir"
            )
            repo.drain()
            assert b"".join(repo.snapshot_chunks(f"{rid}/artifacts/dir/new.bin")) == bytes(
                range(254)
            )
            before = _dump(uri)
            job = Compactor(store.engine, tmp_path / "archive")
            assert job.export(rid) == job.verify(rid) == 502
            monkeypatch.setenv("MLFLOW_FAST_ARCHIVE_ROOT", str(job.root))
            expected = initial["points"] + [[550, 1700000900000, (-0.75).hex()]]
            assert _dump(uri) == before
            from_base = _stock(sys.executable, uri, tmp_path, "read", rid, source)
            assert from_base["points"] == expected
            _assert_matches(store, from_base)
            resumed = _stock(sys.executable, uri, tmp_path, "append", rid, source)
            assert resumed["points"] == expected + [[600, 1700000999999, (-1.0).hex()]]
            for flag in ("true", "false", "true"):
                monkeypatch.setenv("MLFLOW_FAST_READS", flag)
                _assert_matches(store, resumed)
                last = store.get_metric_history_bulk_interval([rid], "loss", 1000, None, None)[-1]
                assert (last.step, last.value) == (600, -1.0)
        finally:
            repo.close()
            store.engine.dispose()
