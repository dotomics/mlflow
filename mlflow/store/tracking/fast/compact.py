"""Create, independently verify and publish disposable metric sidecars."""

import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path

import click
import sqlalchemy as sa

from mlflow.exceptions import MlflowException
from mlflow.store.tracking.dbmodels.models import SqlRun
from mlflow.store.tracking.fast.archive import (
    VERSION,
    checked_path,
    eligible,
    file_digest,
    folder,
    manifest,
)
from mlflow.store.tracking.fast.parquet import verify_files, write_files
from mlflow.utils.fast_storage import private_root, publish
from mlflow.utils.time import get_current_time_millis


class Compactor:
    def __init__(self, engine, root):
        if engine.dialect.name != "postgresql":
            raise MlflowException("The compactor requires PostgreSQL.")
        if not Path(root).is_absolute():
            raise MlflowException("The compactor requires an absolute archive root.")
        self.engine = engine
        self.root = Path(root)

    @contextmanager
    def _reader(self):
        with self.engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
            with conn.begin():
                conn.execute(sa.text("SET TRANSACTION READ ONLY"))
                conn.execute(sa.text("SET LOCAL lock_timeout = '250ms'"))
                conn.execute(sa.text("SET LOCAL statement_timeout = '60s'"))
                yield conn

    @staticmethod
    def _runs():
        c = SqlRun.__table__.c
        return sa.select(c.run_uuid, c.experiment_id, c.end_time).where(eligible())

    def _run(self, conn, run_id):
        row = conn.execute(self._runs().where(SqlRun.run_uuid == run_id)).one_or_none()
        if row is None:
            raise MlflowException(f"Expected a settled, active FINISHED run: {run_id}.")
        return row

    def candidates(self, limit):
        c = SqlRun.__table__.c
        stmt = self._runs().order_by(c.end_time, c.run_uuid)
        result = []
        with self._reader() as conn, conn.execute(stmt.execution_options(yield_per=1000)) as rows:
            for run in rows:
                directory = folder(self.root, run)
                try:
                    manifest(directory, run)
                except (OSError, ValueError, KeyError, TypeError, MlflowException):
                    result.append(run.run_uuid)
                    if len(result) >= limit:
                        break
        return result

    def export(self, run_id):
        with self._reader() as conn:
            run = self._run(conn, run_id)
            directory = folder(private_root(self.root, "metrics"), run)
            generation = uuid.uuid4().hex
            path = directory / generation
            path.mkdir(mode=0o700, parents=True, exist_ok=False)
            raw = path / "metrics_raw.parquet"
            pyramid = path / "metrics_lttb.parquet"
            count = write_files(conn, run_id, raw, pyramid)
        # A partial export is never visible to readers. Independent workers
        # can finish in either order because generation names are unique.
        record = {
            "format_version": VERSION,
            "run_uuid": run_id,
            "end_time": run.end_time,
            "generation": generation,
            "row_count": count,
            "raw_sha256": file_digest(raw),
            "lttb_sha256": file_digest(pyramid),
        }
        publish(directory / "candidate.json", json.dumps(record).encode())
        return count

    def verify(self, run_id):
        with self._reader() as conn:
            run = self._run(conn, run_id)
            directory = folder(private_root(self.root, "metrics"), run)
            record = manifest(directory, run, "candidate.json")
            raw, _ = checked_path(directory, record)
            pyramid, _ = checked_path(directory, record, pyramid=True)
            record["series"] = verify_files(conn, run_id, raw, pyramid, record["row_count"])
        record["verified_at"] = get_current_time_millis()
        publish(directory / "current.json", json.dumps(record, sort_keys=True).encode())
        return record["row_count"]


@click.command()
@click.argument("operation", type=click.Choice(["plan", "export", "verify"]))
@click.option("--run-id", multiple=True)
@click.option("--limit", type=click.IntRange(1, 10000), default=10)
def main(operation, run_id, limit):
    """Build snapshots using an explicit read-only PostgreSQL connection."""
    uri = os.environ.get("MLFLOW_FAST_MAINTENANCE_DB")
    root = os.environ.get("MLFLOW_FAST_ARCHIVE_ROOT")
    if not uri or not root or not Path(root).is_absolute():
        raise click.UsageError(
            "Set MLFLOW_FAST_MAINTENANCE_DB and absolute MLFLOW_FAST_ARCHIVE_ROOT."
        )
    job = Compactor(sa.create_engine(uri, hide_parameters=True), root)
    try:
        if operation == "plan":
            for rid in job.candidates(limit):
                click.echo(rid)
        elif not run_id:
            raise click.UsageError("Specify --run-id for each run.")
        else:
            for rid in run_id:
                count = job.export(rid) if operation == "export" else job.verify(rid)
                click.echo(f"{operation} {rid} {count} rows")
    finally:
        job.engine.dispose()


if __name__ == "__main__":
    main()
