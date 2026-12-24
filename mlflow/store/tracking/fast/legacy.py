"""Read the MLflow 3.1.0 tracking schema without constructing a writable store."""

from contextlib import contextmanager

import sqlalchemy as sa
from sqlalchemy.orm import Session

from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.store.db.db_types import POSTGRES
from mlflow.store.db.utils import MLFLOW_310_REVISION
from mlflow.store.tracking.dbmodels.models import SqlExperiment
from mlflow.store.tracking.fast import history, search
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore, _parse_experiment_id
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME


class _ReadOnlyStore(SqlAlchemyStore):
    def __init__(self, engine):
        # The regular initializer runs migrations and can create an experiment.
        self.engine = engine
        self.db_type = POSTGRES

    @contextmanager
    def ManagedSessionMaker(self, read_only=True):
        if not read_only:
            raise MlflowException("The legacy reader is read-only.")
        with Session(bind=self.engine, autoflush=False) as session:
            session.execute(sa.text("SET TRANSACTION READ ONLY"))
            if MLFLOW_ENABLE_WORKSPACES.get() or session.execute(
                sa.text("SELECT version_num FROM alembic_version")
            ).scalars().all() != [MLFLOW_310_REVISION]:
                raise MlflowException("Expected a single-tenant MLflow 3.1.0 PostgreSQL database.")
            yield session
            # Session.close rolls back the transaction. No implicit commit.

    def _use_fast_reads(self):
        return True

    def _get_effective_experiment_trace_archival_retention_context(self):
        return None

    def _experiment_page(self, stmt):
        columns = [c for c in SqlExperiment.__table__.c if c.name != "workspace"]
        return stmt.with_only_columns(
            *columns, sa.literal(DEFAULT_WORKSPACE_NAME).label("workspace")
        )

    def get_experiment(self, experiment_id):
        eid = _parse_experiment_id(experiment_id)
        stmt = sa.select(SqlExperiment).where(SqlExperiment.experiment_id == eid)
        with self.ManagedSessionMaker() as session:
            result = search.experiments(session, self._experiment_page(stmt), [], None, None)
        if not result:
            raise MlflowException(f"No Experiment with id={eid} exists", RESOURCE_DOES_NOT_EXIST)
        return result[0]


class Legacy310Reader:
    """Offline compatibility reader for an unmodified PostgreSQL 3.1.0 database.

    Use a SELECT-only role on an isolated copy. The reader has no server registration,
    environment-based URI discovery, schema initialization, or logging API.
    """

    def __init__(self, uri):
        if sa.engine.make_url(uri).get_backend_name() != POSTGRES:
            raise MlflowException("Legacy310Reader requires PostgreSQL.")
        engine = sa.create_engine(
            uri,
            isolation_level="REPEATABLE READ",
            hide_parameters=True,
            poolclass=sa.pool.NullPool,
        )
        self._store = _ReadOnlyStore(engine)
        with self._store.ManagedSessionMaker():
            pass

    def get_experiment(self, experiment_id):
        return self._store.get_experiment(experiment_id)

    def search_experiments(self, *args, **kwargs):
        return self._store.search_experiments(*args, **kwargs)

    def get_run(self, run_id):
        return self._store.get_run(run_id)

    def search_runs(self, *args, **kwargs):
        return self._store.search_runs(*args, **kwargs)

    def get_metric_history(self, *args, **kwargs):
        return self._store.get_metric_history(*args, **kwargs)

    def get_metric_history_bulk(self, *args, **kwargs):
        return self._store.get_metric_history_bulk(*args, **kwargs)

    def get_metric_history_bulk_interval(self, *args, **kwargs):
        return self._store.get_metric_history_bulk_interval(*args, **kwargs)

    def get_metric_history_multi(self, run_ids, metric_keys, max_points=1000, x_range=None):
        """Return chart samples as Metric objects, keyed by (run_id, metric_key)."""
        if type(max_points) is not int or not 1 <= max_points <= 25000:
            raise MlflowException.invalid_parameter_value("Expected 1 to 25000 points.")
        result = history.series(self._store, run_ids, metric_keys, max_points, x_range)
        return {
            (rid, key): [history.metric(key, p) for p in points]
            for (rid, key), points in result.items()
        }
