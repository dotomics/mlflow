"""Disposable Parquet snapshots. PostgreSQL remains the authority for every point."""

import hashlib
import json
import logging
import re
import struct
import threading
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from weakref import ref

import sqlalchemy as sa
from cachetools import LRUCache, cached

from mlflow.exceptions import MlflowException
from mlflow.store.tracking.dbmodels.models import SqlRun
from mlflow.store.tracking.fast import blood, records
from mlflow.store.tracking.fast.sampling import INTERVAL_LEVELS, LEVELS, Point
from mlflow.utils.time import get_current_time_millis
from mlflow.utils.validation import _validate_run_id

VERSION = 1
SETTLE_MS = 2 * 60 * 60 * 1000
_logger = logging.getLogger(__name__)


def eligible():
    c = SqlRun.__table__.c
    return sa.and_(
        c.status == "FINISHED",
        c.lifecycle_stage == "active",
        c.end_time < get_current_time_millis() - SETTLE_MS,
    )


def folder(root, run):
    _validate_run_id(run.run_uuid)
    base = Path(root).resolve()
    directory = (base / str(int(run.experiment_id)) / run.run_uuid).resolve()
    if not directory.is_relative_to(base):
        raise MlflowException("Invalid metric snapshot directory.")
    return directory


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=4096)
def _check_file(path, digest, identity):
    # The stat identity changes on replacement, truncation or modification.
    if file_digest(path) != digest:
        raise MlflowException("The metric snapshot failed SHA-256 verification.")


def checked_path(directory, record, *, pyramid=False):
    if record["format_version"] != VERSION or not re.fullmatch(
        r"[0-9a-f]{32}", record["generation"]
    ):
        raise MlflowException("Unsupported metric snapshot.")
    digest = record["lttb_sha256" if pyramid else "raw_sha256"]
    name = "metrics_lttb.parquet" if pyramid else "metrics_raw.parquet"
    path = (directory / record["generation"] / name).resolve(strict=True)
    if not path.is_relative_to(directory):
        raise MlflowException("Invalid metric archive path.")
    stat = path.stat()
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    _check_file(path, digest, identity)
    return path, digest


def manifest(directory, run, name="current.json", *, keys=None, max_count=None):
    raw = (directory / name).read_bytes()
    record = blood.catalog(raw, run, keys, max_count) if keys is not None else json.loads(raw)
    if record["run_uuid"] != run.run_uuid or record["end_time"] != run.end_time:
        raise MlflowException("Stale metric snapshot.")
    return record


# A FINISHED run may still receive data from an unmodified old writer. A
# count or latest_metrics comparison misses same-size changes and late points.
# PostgreSQL send functions encode the same network-order bits as parquet.py.
# Look up each series separately so the covering index supplies the step
# order. Sorting every point across all runs can spill to a large temp file.
# One extra point catches a concurrent append without loading an unbounded
# aggregate. The exact ordered digest also catches edits with unchanged counts.
_FINGERPRINT = sa.text("""
    SELECT rid, metric, fingerprint.*
    FROM unnest(CAST(:ids AS varchar[]), CAST(:keys AS varchar[]), CAST(:limits AS int[]))
         AS wanted(rid, metric, cap)
    CROSS JOIN LATERAL (
        SELECT count(*), sha256(string_agg(
            int8send(step) || int8send("timestamp") || float8send(value) || boolsend(is_nan),
            ''::bytea
        ))
        FROM (
            SELECT step, "timestamp", value, is_nan
            FROM metrics
            WHERE run_uuid = rid AND key = metric
            ORDER BY step, "timestamp", value, is_nan
            LIMIT cap
        ) AS source
    ) AS fingerprint
""")


# A PostgreSQL MVCC snapshot records the visibility boundary and transactions
# still in progress (https://www.postgresql.org/docs/16/functions-info.html).
# Reuse fingerprints only within an identical, quiescent snapshot on the
# same SQLAlchemy pool, server, database, role and relation. This allows
# rotating connections to share verified *digests*, never authorization.
# A committed writer on ANY table invalidates the optimization.
_digest_lock = threading.Lock()
_digests = LRUCache(maxsize=4096)
_SNAPSHOT = sa.text("""
    SELECT current_database(), current_user, inet_server_addr(), inet_server_port(),
           pg_postmaster_start_time(),
           (SELECT oid FROM pg_database WHERE datname=current_database()),
           oid, relfilenode, pg_current_snapshot()::text
    FROM pg_class
    WHERE oid = 'metrics'::regclass
      AND relkind = 'r' AND relpersistence = 'p' AND NOT relrowsecurity AND NOT relhassubclass
      AND has_table_privilege(oid, 'SELECT') AND NOT pg_is_in_recovery()
      AND current_setting('transaction_isolation') = 'repeatable read'
      AND pg_current_xact_id_if_assigned() IS NULL
""")


# A separate count bounds the allocation for every aggregate in the second
# statement. Both execute in the same repeatable-read transaction. Only ordinary
# tables without RLS qualify, as policies can have volatile predicates.
# Independent UNION ALL branches allow PostgreSQL to plan a Parallel Append
# within the site's existing worker limits. All values remain bind parameters.
_COUNT = """
    SELECT :n{n}, count(*) FROM metrics
    WHERE run_uuid = :r{n} AND key = :k{n} AND step <= :s{n}
"""
_DIGEST = """
    SELECT :n{n}, sha256(string_agg(
        int8send(step) || int8send("timestamp") || float8send(value) || boolsend(is_nan),
        ''::bytea
    )) FROM (
        SELECT step, "timestamp", value, is_nan
        FROM metrics
        WHERE run_uuid = :r{n} AND key = :k{n} AND step <= :s{n}
        ORDER BY step{order}
    ) AS source
"""


@lru_cache(maxsize=96)
def _branches(count, digest, canonical):
    stmt = _DIGEST if digest else _COUNT
    order = ', "timestamp", value, is_nan' if canonical else ""
    return sa.text(" UNION ALL ".join(stmt.format(n=i, order=order) for i in range(count)))


def _values(conn, pairs, digest, canonical, ends):
    for start in range(0, len(pairs), 32):
        batch = pairs[start : start + 32]
        args = {}
        for i, (rid, key) in enumerate(batch):
            args[f"n{i}"] = i
            args[f"r{i}"] = rid
            args[f"k{i}"] = key
            args[f"s{i}"] = ends[rid, key] if ends else 2**63 - 1
        for index, value in conn.execute(_branches(len(batch), digest, canonical), args):
            yield batch[int(index)], value


def verified_pairs(conn, expected, *, canonical, ends=None):
    """Match exact (count, SHA-256) signatures from a prior sample or archive."""
    if len(expected) >= 5 and conn.execute(_SNAPSHOT).one_or_none() is not None:
        same_size = [
            pair
            for pair, size in _values(conn, list(expected), False, canonical, ends)
            if size == expected[pair][0]
        ]

        def matched(pairs, sort_ties):
            return {
                pair
                for pair, digest in _values(conn, pairs, True, sort_ties, ends)
                if digest is not None and bytes(digest).hex() == expected[pair][1]
            }

        # Most curves have one point per step. Try index order first, still
        # comparing every byte to the independently verified archive digest.
        # Ties may have a different physical order. Retry only misses in full
        # primary-key order before treating a copy as stale. Live prefixes
        # instead require the exact byte order saved by the original read.
        exact = matched(same_size, False)
        if canonical and len(exact) != len(same_size):
            exact.update(matched([pair for pair in same_size if pair not in exact], True))
        return exact
    if not expected or ends:
        return set()
    batch = {
        "ids": [r for r, k in expected],
        "keys": [k for r, k in expected],
        "limits": [v[0] + 1 for v in expected.values()],
    }
    return {
        (rid, key)
        for rid, key, count, digest in conn.execute(_FINGERPRINT, batch)
        if count and expected[rid, key] == [count, bytes(digest).hex()]
    }


def _snapshot_key(conn):
    if snapshot := conn.execute(_SNAPSHOT).one_or_none():
        xmin, xmax, active = snapshot[-1].split(":")
        if xmin == xmax and not active:
            return ref(conn.engine.pool), tuple(snapshot)
    return None


# No Parquet installation is necessary to reuse samples from a settled run
# during a quiet period. These keys become unreachable on any committed write.
_sample_lock = threading.Lock()
_samples = LRUCache(maxsize=64 * 1024**2, getsizeof=lambda rows: 1024 + 192 * len(rows))


def sample_keys(conn, ids, keys, level):
    snapshot = _snapshot_key(conn)
    if not snapshot:
        return {}
    rid = SqlRun.__table__.c.run_uuid
    finished = conn.scalars(sa.select(rid).where(rid.in_(ids), eligible()))
    return {(r, k): (snapshot, r, k, level) for r in finished for k in keys}


def get_samples(cache_keys, *, binary=False):
    with _sample_lock:
        return {
            pair: records.restore(_samples[key], binary)
            for pair, key in cache_keys.items()
            if key in _samples
        }


def remember_samples(cache_keys, output):
    with _sample_lock:
        for pair, key in cache_keys.items():
            if pair in output and key not in _samples:
                _samples[key] = records.cache(output[pair])


def matching_snapshots(conn, root, ids, keys, *, max_count=1000000):
    """Match live data in the caller's read snapshot, including old-writer changes."""
    if conn.dialect.name != "postgresql":
        return {}
    c = SqlRun.__table__.c
    candidates = {}
    for run in conn.execute(
        sa.select(c.run_uuid, c.experiment_id, c.end_time).where(c.run_uuid.in_(ids), eligible())
    ):
        try:
            directory = folder(root, run)
            record = manifest(directory, run, keys=keys, max_count=max_count)
            if isinstance(record["series"], dict):
                candidates[run.run_uuid] = directory, record
        except FileNotFoundError:
            continue
        except (OSError, ValueError, KeyError, TypeError, MlflowException):
            _logger.warning("Ignoring invalid metric manifest for %s", run.run_uuid)
    if not candidates:
        return {}
    snapshot = _snapshot_key(conn)
    matches = defaultdict(list)
    pending = {}
    for rid, (_, record) in candidates.items():
        for key in keys:
            expected = record["series"].get(key)
            if (
                isinstance(expected, list)
                and len(expected) == 2
                and type(expected[0]) is int
                and 0 < expected[0] <= max_count
            ):
                if snapshot:
                    with _digest_lock:
                        if _digests.get((snapshot, rid, key)) == expected:
                            matches[rid].append(key)
                            continue
                pending[rid, key] = expected
    for rid, key in verified_pairs(conn, pending, canonical=True):
        if snapshot:
            with _digest_lock:
                _digests[snapshot, rid, key] = pending[rid, key]
        matches[rid].append(key)
    return {rid: (*candidates[rid], matching) for rid, matching in matches.items()}


def _read(path, keys, level, bounds):
    import pyarrow.parquet as pq

    columns = ["key", "step", "timestamp", "value", "is_nan"]
    filters = [("key", "in", list(keys))]
    if level:
        # A small pyramid fits in a single row group. Read its columns
        # directly and avoid initializing a dataset scanner for the first
        # chart. Use predicate pushdown for larger files.
        import pyarrow as pa
        import pyarrow.compute as pc

        with pq.ParquetFile(path, page_checksum_verification=True) as reader:
            if not bounds and reader.num_row_groups == 1 and reader.metadata.num_rows <= 32768:
                table = reader.read(columns=[*columns, "level"])
                keep = pc.and_(
                    pc.is_in(table["key"], value_set=pa.array(keys, type=pa.string())),
                    pc.is_in(table["level"], value_set=pa.array([0, level], type=pa.int16())),
                )
                return records.from_arrow(table.select(columns).filter(keep))
        filters.append(("level", "in", [0, level]))
    if bounds:
        filters.extend([("step", ">=", bounds[0]), ("step", "<=", bounds[1])])
    table = pq.read_table(
        path,
        columns=columns,
        filters=filters,
        page_checksum_verification=True,
    )
    if level:
        return records.from_arrow(table)
    result = defaultdict(list)
    for batch in table.to_batches(max_chunksize=65536):
        names, *values = [col.to_pylist() for col in batch.columns]
        for key, point in zip(names, zip(*values)):
            result[key].append(point)
    return dict(result)


# Cache bounded, immutable Parquet reads after access checks and live
# verification. Range queries and unbounded SQL results are never cached.
@cached(
    cache=LRUCache(
        maxsize=128 * 1024**2,
        getsizeof=lambda series: 256 + sum(512 + 192 * len(rows) for rows in series.values()),
    ),
    lock=threading.RLock(),
)
def _cached_series(path, digest, keys, level, binary):
    data = _read(path, keys, level, None)
    if binary and level is None:
        # Keep the original Arrow values once, in the same form as a live
        # PostgreSQL response. Never cache an encoded HTTP representation.
        for key, rows in data.items():
            if raw := blood.pack(rows):
                data[key] = records.Records(raw)
    return data


def read_series(
    directory, record, keys, level=None, bounds=None, *, binary=False
) -> dict[str, list[Point] | records.Records]:
    keys = tuple(sorted(keys))
    if not bounds and (level is None or level in LEVELS + INTERVAL_LEVELS):
        path, digest = checked_path(directory, record, pyramid=level is not None)
        # Callers can modify their response without changing subsequent reads.
        cached_series = _cached_series(path, digest, keys, level, binary)
        return {key: records.restore(points, binary) for key, points in cached_series.items()}
    path, _ = checked_path(directory, record)
    return _read(path, keys, None, bounds)


def exact_history(conn, root, ids, key, budget, *, binary=False):
    """Use raw copies only if *all* requested series fit and match the live snapshot."""
    if not ids or len(ids) > 100:
        return None
    with conn.begin_nested():
        matches = matching_snapshots(conn, root, ids, [key], max_count=budget)
        if set(matches) != set(ids):
            return None
        if sum(record["series"][key][0] for _, record, _ in matches.values()) > budget:
            return None
        # The bulk API orders by the database's run ID collation first.
        run_id = SqlRun.__table__.c.run_uuid
        ordered = (
            conn.scalars(sa.select(run_id).where(run_id.in_(ids)).order_by(run_id)).all()
            if len(ids) > 1
            else ids
        )
        if set(ordered) != set(ids):
            return None
    result = {}
    for rid in ordered:
        directory, record, _ = matches[rid]
        rows = read_series(directory, record, [key], binary=binary)[key]
        # Verify the actual decoded bits independently of the file checksum.
        # History and zoom can never be reconstructed from a pyramid.
        digest = hashlib.sha256()
        if isinstance(rows, records.Records):
            digest.update(rows.raw)
        else:
            for row in rows:
                digest.update(struct.pack(">qqd?", *row))
        if record["series"][key] != [len(rows), digest.hexdigest()]:
            raise MlflowException("The decoded raw metric history failed verification.")
        # The verified order is step, timestamp, value, is_nan. A stable
        # timestamp sort retains those tie-breakers without allocating a
        # second tuple per point.
        result[rid] = blood.chronological(rows)
    return result
