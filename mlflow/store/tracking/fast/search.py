"""Execute the tracking store's validated search statements without ORM graph hydration."""

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property

from sqlalchemy import select
from sqlalchemy.sql.util import ClauseAdapter

from mlflow.entities import Experiment, ExperimentTag, Metric, Run, RunData, RunInfo
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.store.tracking.dbmodels.models import (
    SqlExperimentTag,
    SqlLatestMetric,
    SqlParam,
    SqlRun,
    SqlTag,
)
from mlflow.store.tracking.fast import blood, packed
from mlflow.utils.mlflow_tags import MLFLOW_RUN_NAME

_exclude_system = ContextVar("exclude_system_metrics", default=False)
_direct_json = ContextVar("direct_run_json", default=False)


class ResponseData(RunData):
    """Hold latest metrics as JSON-ready fields for the REST response only.

    Keep normal RunData behavior if a hook needs the entity or protobuf.
    No ORM model or SDK object refers to these lists after the request.
    """

    def __init__(self):
        self._tags = {}
        self._params = {}
        self._metrics = {}
        self._rows = []
        self.block = b""

    @property
    def rows(self):
        if self.block:
            for row in blood.latest_rows(self.block):
                self.add_row(*row)
            self.block = b""
        return self._rows

    @property
    def metrics(self):
        if self.block:
            _ = self.rows
        return self._metrics

    def add_row(self, key, value, timestamp, step):
        self._metrics[key] = value
        self._rows.append({"key": key, "value": value, "timestamp": timestamp, "step": step})

    @cached_property
    def _metric_objs(self):
        return [Metric(**row) for row in self.rows]


@contextmanager
def project_metrics(exclude_system: bool, direct_json: bool = False):
    token = _exclude_system.set(exclude_system)
    direct = _direct_json.set(direct_json)
    try:
        yield
    finally:
        _direct_json.reset(direct)
        _exclude_system.reset(token)


def experiments(session, stmt, order_by, retention_context, resolve_retention):
    # Apply OFFSET/LIMIT before expanding tag rows. Repeat the page order outside
    # the subquery, since a join need not preserve its input order.
    page = stmt.subquery()
    tags = SqlExperimentTag.__table__
    query = (
        select(page, tags.c.key, tags.c.value)
        .outerjoin(tags, tags.c.experiment_id == page.c.experiment_id)
        .order_by(*(ClauseAdapter(page).traverse(expr) for expr in order_by), tags.c.key)
    )
    result = {}
    for row in session.connection().execute(query):
        if row.experiment_id not in result:
            result[row.experiment_id] = Experiment(
                experiment_id=str(row.experiment_id),
                name=row.name,
                artifact_location=row.artifact_location,
                lifecycle_stage=row.lifecycle_stage,
                workspace=row.workspace,
                creation_time=row.creation_time,
                last_update_time=row.last_update_time,
            )
        if row.key is not None:
            result[row.experiment_id]._add_tag(ExperimentTag(row.key, row.value))
    if retention_context is not None:
        retention, allowlist = retention_context
        for experiment in result.values():
            experiment.effective_trace_archival_retention = resolve_retention(
                experiment_id=experiment.experiment_id,
                experiment_tags=experiment.tags,
                broader_retention=retention,
                long_retention_allowlist=allowlist,
            )
    return list(result.values())


def run_experiments(store, ids):
    """Use exactly the get_run workspace scope, without fetching the run's metrics for auth."""
    with store.ManagedSessionMaker() as session:
        stmt = (
            store
            ._get_query(session, SqlRun)
            .filter(SqlRun.run_uuid.in_(ids))
            .with_entities(SqlRun.run_uuid, SqlRun.experiment_id)
            .statement
        )
        return {rid: str(eid) for rid, eid in session.connection().execute(stmt)}


def get_run(store, session, run_id):
    # Use the store's workspace-scoped query, even for an individual UUID.
    stmt = (
        store
        ._get_query(session, SqlRun)
        .filter(SqlRun.run_uuid == run_id)
        .with_entities(*SqlRun.__table__.c)
        .statement
    )
    runs = load_runs(session, stmt)
    if not runs:
        raise MlflowException(f"Run with id={run_id} not found", RESOURCE_DOES_NOT_EXIST)
    return runs[0]


def load_runs(session, stmt):
    connection = session.connection()
    rows = connection.execute(stmt).all()
    ids = [row.run_uuid for row in rows]
    direct_json = _direct_json.get()
    data = defaultdict(ResponseData if direct_json else RunData)
    # Bound SQL parameters on large exports, independent of the number of keys per run.
    for offset in range(0, len(ids), 500):
        batch = ids[offset : offset + 500]
        if (
            direct_json
            and connection.dialect.name == "postgresql"
            and blood.available()
            and (blocks := packed.latest(connection, batch, _exclude_system.get())) is not None
        ):
            for run_id, raw in blocks.items():
                data[run_id].block = raw
        else:
            table = SqlLatestMetric.__table__
            query = select(table).where(table.c.run_uuid.in_(batch))
            if _exclude_system.get():
                query = query.where(~table.c.key.like("system/%"))
            for run_id, key, value, timestamp, step, is_nan in connection.execute(
                query.with_only_columns(
                    table.c.run_uuid,
                    table.c.key,
                    table.c.value,
                    table.c.timestamp,
                    table.c.step,
                    table.c.is_nan,
                )
            ):
                value = float("nan") if is_nan else value
                if direct_json:
                    data[run_id].add_row(key, value, timestamp, step)
                else:
                    data[run_id]._add_metric(Metric(key, value, timestamp, step))
        for model, target in ((SqlParam, "params"), (SqlTag, "tags")):
            columns = model.__table__.c
            for run_id, key, value in connection.execute(
                select(columns.run_uuid, columns.key, columns.value).where(
                    columns.run_uuid.in_(batch)
                )
            ):
                getattr(data[run_id], target)[key] = value

    result = []
    for row in rows:
        run_id = row.run_uuid
        info = RunInfo(
            run_id=run_id,
            run_name=row.name or data[run_id].tags.get(MLFLOW_RUN_NAME) or row.name,
            experiment_id=str(row.experiment_id),
            user_id=row.user_id,
            status=row.status,
            start_time=row.start_time,
            end_time=row.end_time,
            lifecycle_stage=row.lifecycle_stage,
            artifact_uri=row.artifact_uri,
        )
        result.append(Run(info, data[run_id]))
    return result
