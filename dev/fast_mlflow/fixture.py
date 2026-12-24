"""Deterministic, synthetic tracking data in a new private PostgreSQL cluster."""
# mypy: disallow-untyped-calls=False

import os
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import sqlalchemy as sa  # type: ignore[import-not-found]
from alembic import command  # type: ignore[import-not-found]

from mlflow.store.db import utils
from mlflow.store.tracking.dbmodels.initial_models import Base as InitialBase
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

from .postgres import local_postgres  # noqa: TID252

CHART_KEYS = ("train/loss", "val/loss", "val/auc", "val/accuracy", "train/lr")
RUNS = [f"{i:032x}" for i in range(1, 11)]
SHORT_KEY = "loss/accumulated"
HISTORY_SIZE = 25000


def _seed(engine: sa.Engine, small: bool) -> None:
    config = utils._get_alembic_config(str(engine.url))
    InitialBase.metadata.create_all(engine)
    with engine.begin() as conn:
        config.attributes["connection"] = conn
        command.upgrade(config, utils.MLFLOW_310_REVISION)
        conn.execute(
            sa.text("""
            INSERT INTO experiments (experiment_id, name, artifact_location, lifecycle_stage,
                                     creation_time, last_update_time)
            SELECT n, 'synthetic-' || n, 'mlflow-artifacts:/' || n,
                   'active', 1700000000000 + n, 1700000000000 + n
            FROM generate_series(0, 279) AS n
        """)
        )
        conn.execute(sa.text("SELECT setval('experiments_experiment_id_seq', 279)"))
        conn.execute(
            sa.text("""
            INSERT INTO experiment_tags (experiment_id, key, value)
            SELECT experiment_id, 'suite', 'reproducible' FROM experiments
        """)
        )
        conn.execute(
            sa.text("""
            INSERT INTO runs (run_uuid, name, user_id, status, start_time, end_time,
                              lifecycle_stage, artifact_uri, experiment_id)
            SELECT rid, 'run-' || n, 'synthetic', 'FINISHED', 1700000000000 + n,
                   1700001000000 + n, 'active', 'mlflow-artifacts:/' || eid || '/' || rid ||
                   '/artifacts', eid
            FROM (
                SELECT n, lpad(to_hex(n), 32, '0') AS rid,
                       CASE WHEN n <= 10 THEN 213 WHEN n <= 1930 THEN 219 ELSE n % 210 END AS eid
                FROM generate_series(1, :runs) AS n
            ) AS inputs
        """),
            {"runs": 510 if small else 16312},
        )
        conn.execute(
            sa.text("""
            INSERT INTO params (run_uuid, key, value)
            SELECT r.run_uuid, 'config.param_' || k, 'choice-' || k
            FROM runs r CROSS JOIN LATERAL
                generate_series(1, CASE WHEN experiment_id IN (213, 219) THEN 42 ELSE 76 END) k
        """)
        )
        conn.execute(
            sa.text("""
            INSERT INTO tags (run_uuid, key, value)
            SELECT r.run_uuid, 'tag_' || k, 'value-' || k
            FROM runs r CROSS JOIN LATERAL
                generate_series(1, CASE WHEN experiment_id IN (213, 219) THEN 10 ELSE 22 END) k
        """)
        )
        # A smooth periodic signal with a sawtooth perturbation. Avoid
        # platform-dependent libm rounding. The signed parabola spans
        # [-2^28, 2^28], the jitter spans [0, 2^45), and the combined
        # numerator is exactly representable in a double before scaling.
        conn.execute(
            sa.text("""
            WITH waves AS (
                SELECT n, step, 16384 - abs((step * (175 + n)) % 65536 - 32768) AS x,
                       (step * 1133871366143 + n * 524287) % 35184372088832 AS jitter
                FROM generate_series(1, 10) n CROSS JOIN generate_series(0, :last) step
            )
            INSERT INTO metrics (run_uuid, key, "timestamp", step, value, is_nan)
            SELECT lpad(to_hex(n), 32, '0'), names.key, 1700000000000 + step * 30 + n, step,
                   CAST(names.j * 1125899906842624 + x * (32768 - abs(x)) * 4194304::bigint
                        + jitter AS float8) / 1125899906842624::float8, false
            FROM waves CROSS JOIN unnest(CAST(:keys AS text[])) WITH ORDINALITY AS names(key, j)
        """),
            {"keys": list(CHART_KEYS), "last": HISTORY_SIZE - 1},
        )
        conn.execute(
            sa.text("""
            INSERT INTO metrics (run_uuid, key, "timestamp", step, value, is_nan)
            SELECT :rid, :key, 1700000000000 + n, n, n / 37.0, false
            FROM generate_series(1, 115) n
        """),
            {"rid": RUNS[0], "key": SHORT_KEY},
        )
        conn.execute(
            sa.text("""
            INSERT INTO metrics (run_uuid, key, "timestamp", step, value, is_nan)
            SELECT :rid, 'system/rank_' || (n % 64) || '/disk/io_read_megabytes/device_' || n,
                   1700000000000 + n, n, n / 317.0, false
            FROM generate_series(1, 9609) n
        """),
            {"rid": RUNS[0]},
        )
        conn.execute(
            sa.text("""
            INSERT INTO metrics (run_uuid, key, "timestamp", step, value, is_nan)
            SELECT r.run_uuid, CASE WHEN k=1 THEN 'val/loss' ELSE 'accuracy_' || k END,
                   r.start_time, 0, (r.start_time % 997 + k) / 997.0, false
            FROM runs r CROSS JOIN LATERAL
                generate_series(1, CASE WHEN experiment_id=219 THEN 20 ELSE 93 END) k
            WHERE r.experiment_id <> 213
        """)
        )
        if not small:
            # Give the short key a realistic 5.3M rows across unrelated runs.
            # The target heavy run still has exactly 115 points for this key.
            conn.execute(
                sa.text("""
                INSERT INTO metrics (run_uuid, key, "timestamp", step, value, is_nan)
                SELECT run_uuid, :short, start_time + n, n, n / 43.0, false
                FROM runs CROSS JOIN generate_series(1, 325) n WHERE experiment_id <> 213
            """),
                {"short": SHORT_KEY},
            )
        conn.execute(
            sa.text("""
            INSERT INTO latest_metrics (run_uuid, key, "timestamp", step, value, is_nan)
            SELECT run_uuid, key, "timestamp", step, value, is_nan FROM metrics
            WHERE step = :last OR key LIKE 'system/%'
               OR (key = :short AND step = CASE WHEN run_uuid = :heavy THEN 115 ELSE 325 END)
               OR (step = 0 AND run_uuid > '0000000000000000000000000000000a')
        """),
            {"short": SHORT_KEY, "heavy": RUNS[0], "last": HISTORY_SIZE - 1},
        )
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(sa.text("VACUUM (ANALYZE) metrics, runs, latest_metrics, tags, params"))
        assert (
            conn.scalar(
                sa.text("SELECT count(*) FROM latest_metrics WHERE run_uuid = :rid"),
                {"rid": RUNS[0]},
            )
            == 9615
        )


def _probe(engine: sa.Engine, n: int) -> list[float]:
    stmt = sa.text("""
        SELECT step, "timestamp", value, is_nan FROM metrics
        WHERE run_uuid = :rid AND key = :key ORDER BY step, "timestamp", value, is_nan
    """)
    results = []
    with engine.connect() as conn:
        for i in range(n + 1):
            start = perf_counter()
            assert len(conn.execute(stmt, {"rid": RUNS[0], "key": SHORT_KEY}).all()) == 115
            if i:
                results.append(round((perf_counter() - start) * 1000, 3))
    return results


@contextmanager
def fixture(
    small: bool = False,
    repeats: int = 20,
    *,
    before_index: Callable[[str], None] | None = None,
) -> Iterator[tuple[SqlAlchemyStore, dict[str, object]]]:
    """Construct a 3.1.0 fixture, time online indexes, then upgrade only its private clone."""
    with local_postgres() as uri:
        print("Creating synthetic 3.1.0 schema", flush=True)
        engine = sa.create_engine(uri)
        _seed(engine, small)
        stats: dict[str, object] = {"before_index_ms": _probe(engine, repeats)}
        if before_index:
            before_index(uri)
            assert utils._get_schema_version(engine) == utils.MLFLOW_310_REVISION
        start = perf_counter()
        subprocess.run(
            [
                "psql",
                "-X",
                "-f",
                Path(__file__).with_name("online.sql"),
                uri.replace("postgresql+psycopg2:", "postgresql:"),
            ],
            env={k: v for k, v in os.environ.items() if not k.startswith("PG")},
            check=True,
            stdout=subprocess.DEVNULL,
        )
        stats["build_seconds"] = round(perf_counter() - start, 3)
        stats["after_index_ms"] = _probe(engine, repeats)
        with engine.connect() as conn:
            stats["postgres"] = conn.scalar(sa.text("SHOW server_version"))
            stats["total_bytes"] = conn.scalar(sa.text("SELECT pg_total_relation_size('metrics')"))
            stats["rows"] = dict(
                conn.execute(
                    sa.text("""
                        SELECT 'runs', count(*) FROM runs
                        UNION ALL SELECT 'metrics', count(*) FROM metrics
                        UNION ALL SELECT 'latest_metrics', count(*) FROM latest_metrics
                        UNION ALL SELECT 'params', count(*) FROM params
                        UNION ALL SELECT 'tags', count(*) FROM tags
            """)
                ).all()
            )
            stats["archived_series_pg_row_bytes"] = conn.scalar(
                sa.text("""
                    SELECT sum(pg_column_size(t)) FROM metrics AS t
                    WHERE run_uuid = ANY(CAST(:ids AS varchar[]))
                """),
                {"ids": RUNS},
            )
            stats["runs_index_bytes"] = conn.scalar(
                sa.text("SELECT pg_relation_size('idx_runs_exp_lifecycle_start')")
            )
            stats["index_bytes"] = conn.scalar(
                sa.text("SELECT pg_relation_size('index_metrics_run_uuid_key_step')")
            )
        engine.dispose()
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            conn.execute(sa.text("CREATE DATABASE fixture_clone TEMPLATE postgres"))
        engine.dispose()
        clone_uri = uri.replace("/postgres?", "/fixture_clone?")
        assert clone_uri != uri
        clone = sa.create_engine(clone_uri)
        utils._upgrade_db(clone)
        clone.dispose()
        store = SqlAlchemyStore(clone_uri, "mlflow-artifacts:/")
        try:
            yield store, stats
        finally:
            store.engine.dispose()
