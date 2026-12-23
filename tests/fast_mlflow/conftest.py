import shutil
from collections import OrderedDict

import pytest

from dev.fast_mlflow.postgres import local_postgres
from mlflow.server import app, handlers
from mlflow.store.artifact.artifact_repo import ArtifactRepository
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracking._tracking_service import utils as tracking_utils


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
