import shutil

import pytest

from dev.fast_mlflow.postgres import local_postgres
from mlflow.server import app, handlers
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore


@pytest.fixture
def local_store(tmp_path):
    return SqlAlchemyStore(f"sqlite:///{tmp_path}/store.db", tmp_path.as_uri())


@pytest.fixture(scope="module")
def postgres_store(tmp_path_factory):
    if not shutil.which("initdb") or not shutil.which("pg_ctl"):
        pytest.skip("PostgreSQL binaries not available")
    pytest.importorskip("psycopg2")
    with local_postgres() as uri:
        store = SqlAlchemyStore(uri, tmp_path_factory.mktemp("artifacts").as_uri())
        yield store
        store.engine.dispose()


@pytest.fixture
def client(local_store, monkeypatch):
    monkeypatch.setattr(handlers, "_tracking_store", local_store)
    monkeypatch.setenv("MLFLOW_FAST_READS", "true")
    with app.test_client() as client:
        yield client
