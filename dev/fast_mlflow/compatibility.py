"""Audit every seeded tracking row in a disposable PostgreSQL fixture.

This deliberately accepts no database URI. Hashing a full database can consume
substantial I/O. Run this separately from all latency measurements.
"""

# mypy: disallow-untyped-calls=False

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import sqlalchemy as sa  # type: ignore[import-not-found]
from psycopg2 import sql  # type: ignore[import-untyped]

from mlflow.store.db import utils
from mlflow.store.tracking.fast.legacy import Legacy310Reader

from .fixture import HISTORY_SIZE, RUNS, fixture  # noqa: TID252
from .postgres import require_fixture  # noqa: TID252

# All tables populated by _seed. The tracking schema in the clone additionally
# has workspace fields, so project every column from the original schema.
_TABLES = ("experiments", "experiment_tags", "runs", "metrics", "latest_metrics", "params", "tags")
Rows = dict[str, dict[str, Any]]


class _Digest:
    def __init__(self) -> None:
        self.hash = hashlib.sha256()
        self.size = 0

    def write(self, data: bytes) -> None:
        self.hash.update(data)
        self.size += len(data)


def _snapshot(uri: str, original: Rows | None = None) -> tuple[str, Rows]:
    require_fixture(uri)
    engine = sa.create_engine(uri, poolclass=sa.pool.NullPool, isolation_level="REPEATABLE READ")
    tables: Rows = {}
    with engine.connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION READ ONLY")
        revision = str(conn.scalar(sa.text("SELECT version_num FROM alembic_version")))
        inspector = sa.inspect(conn)
        with conn.connection.driver_connection.cursor() as cursor:
            for name in _TABLES:
                if original is None:
                    columns = [c["name"] for c in inspector.get_columns(name)]
                    key = inspector.get_pk_constraint(name)["constrained_columns"]
                else:
                    columns = original[name]["columns"]
                    key = original[name]["order_by"]
                if not columns or not key:
                    raise ValueError(f"No columns or key for {name}")
                # PostgreSQL sends each typed field with its original length,
                # NULL flag and bytes. Never convert a float to text or keep
                # more than a row at a time in the Python process.
                query = sql.SQL(
                    "COPY (SELECT {} FROM {} ORDER BY {}) TO STDOUT WITH (FORMAT binary)"
                ).format(
                    sql.SQL(", ").join(map(sql.Identifier, columns)),
                    sql.Identifier(name),
                    sql.SQL(", ").join(map(sql.Identifier, key)),
                )
                digest = _Digest()
                cursor.copy_expert(query, digest)
                if cursor.rowcount <= 0:
                    raise ValueError(f"Expected data for {name}")
                tables[name] = {
                    "rows": cursor.rowcount,
                    "columns": columns,
                    "order_by": key,
                    "bytes": digest.size,
                    "sha256": digest.hash.hexdigest(),
                }
                if original is not None and original[name] != tables[name]:
                    raise ValueError(f"Original PostgreSQL data changed in {name}")
    return revision, tables


def audit(small: bool) -> dict[str, Any]:
    source = ""
    original: Rows = {}

    def before_index(uri: str) -> None:
        nonlocal source, original
        source = uri
        revision, original = _snapshot(uri)
        if revision != utils.MLFLOW_310_REVISION:
            raise ValueError("Unexpected original revision")
        print("Read all original tracking rows", flush=True)

    with fixture(small, repeats=1, before_index=before_index) as (store, stats):
        legacy = Legacy310Reader(source)
        before = legacy.get_metric_history(RUNS[0], "train/loss")
        after = store.get_metric_history(RUNS[0], "train/loss")
        if len(before) != HISTORY_SIZE or before != after:
            raise ValueError("Legacy and current readers disagree")
        old, indexed = _snapshot(source)
        if old != utils.MLFLOW_310_REVISION or indexed != original:
            raise ValueError("Index creation or cloning changed the original tracking data")
        print("Indexed source matches the original", flush=True)
        current, clone = _snapshot(store.db_uri, original)
        if current == old or clone != original:
            raise ValueError("The upgraded copy failed comparison")
        print("The upgraded copy matches every original column", flush=True)
        counts = stats["rows"]
        if not isinstance(counts, dict):
            raise ValueError("Missing fixture counts")
        for name, count in counts.items():
            if original[name]["rows"] != count:
                raise ValueError(f"Unexpected {name} row count")
        return {
            "small": small,
            "original_revision": old,
            "clone_revision": current,
            "tables": original,
            "indexed_sha256": {name: data["sha256"] for name, data in indexed.items()},
            "clone_sha256": {name: data["sha256"] for name, data in clone.items()},
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--against", type=Path)
    args = parser.parse_args()
    result = audit(args.small)
    if args.against and result != json.loads(args.against.read_bytes()):
        raise ValueError("Original data differs from the reference")
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
