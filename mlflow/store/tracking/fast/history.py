"""Lossless history reads and explicitly sampled chart queries."""

import hashlib
import json
import logging
import math
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import groupby, islice
from operator import itemgetter

import sqlalchemy as sa

from mlflow.entities.entity_type import EntityAssociationType
from mlflow.entities.metric import Metric, MetricWithRunId
from mlflow.environment_variables import MLFLOW_FAST_ARCHIVE_ROOT
from mlflow.store.db.db_types import POSTGRES
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.tracking.dbmodels.models import SqlMetric
from mlflow.store.tracking.fast import archive, begin_read, blood, packed, records
from mlflow.store.tracking.fast.sampling import (
    INTERVAL_LEVELS,
    LEVELS,
    Point,
    interval,
    lttb,
    stream_lttb,
)
from mlflow.utils.search_utils import SearchUtils

_c = SqlMetric.__table__.c
_COLUMNS = (_c.step, _c.timestamp, _c.value, _c.is_nan)
_TIME_ORDER = (_c.timestamp, _c.step, _c.value, _c.is_nan)
_logger = logging.getLogger(__name__)


def metric(key, point):
    step, timestamp, value, is_nan = point
    return Metric(key, float("nan") if is_nan else value, timestamp, step)


def _exact_history(session, ids, key, limit, *, binary=False):
    root = MLFLOW_FAST_ARCHIVE_ROOT.get()
    if not root or session.get_bind().dialect.name != POSTGRES:
        return None
    # Prefer the index for small pages of very large histories.
    budget = min(packed.MAX_POINTS, max(4096, 8 * limit)) if limit else packed.MAX_POINTS
    try:
        return archive.exact_history(session.connection(), root, ids, key, budget, binary=binary)
    except Exception:
        _logger.warning("Ignoring unavailable raw metric snapshots.", exc_info=True)
        return None


def binary_history(store, ids, key, limit, offset, *, bulk):
    """Bounded HTTP optimization. Preserve the native access and ordering checks."""
    if store.db_type != POSTGRES or (limit is not None and not 0 < limit <= packed.MAX_POINTS):
        return None
    with store.ManagedSessionMaker() as session:
        begin_read(session, store.db_type)
        if bulk:
            ids = store._filter_entity_ids(session, EntityAssociationType.RUN, list(ids))
            if not ids:
                return []
        else:
            store._validate_run_accessible(session, ids[0])
        cap = (limit or packed.MAX_POINTS) + int(not bulk or not limit)
        if data := _exact_history(session, ids, key, limit, binary=True):
            result = []
            for rid, rows in data.items():
                if page := rows[offset : offset + cap]:
                    result.append((rid, page))
                    cap -= len(page)
                if not cap:
                    break
            return result
        if not bulk:
            raw = packed.raw_page(session.connection(), ids[0], key, limit, offset, binary=True)
            if raw is None:
                return None
            return [(ids[0], raw)] if raw else []
        result = packed.history(session.connection(), list(ids), key, offset, cap)
        if limit is None and sum(len(rows) for _, rows in result) > packed.MAX_POINTS:
            return None
        return result


@contextmanager
def raw_rows(store, run_id, key, max_results=None, page_token=None):
    offset = SearchUtils.parse_start_offset_from_page_token(page_token)
    with store.ManagedSessionMaker() as session:
        begin_read(session, store.db_type)
        store._validate_run_accessible(session, run_id)
        if data := _exact_history(session, [run_id], key, max_results):
            end = offset + max_results + 1 if max_results is not None else None
            yield offset, iter(data[run_id][offset:end])
            return
        if store.db_type == POSTGRES:
            rows = packed.raw_page(session.connection(), run_id, key, max_results, offset)
            if rows is not None:
                yield offset, rows
                return
        query = (
            sa
            .select(*_COLUMNS)
            .where(_c.run_uuid == run_id, _c.key == key)
            .order_by(*_TIME_ORDER)
            .offset(offset)
        )
        if max_results is not None:
            query = query.limit(max_results + 1)
        # Exhaust the cursor before sending a response. Avoid tying up a pool
        # connection for the duration of a slow client download.
        if store.db_type == POSTGRES:
            query = query.execution_options(yield_per=1024)
        with session.connection().execute(query) as rows:
            yield offset, rows


def raw_page(store, run_id, key, max_results=None, page_token=None):
    with raw_rows(store, run_id, key, max_results, page_token) as (offset, rows):
        points = [tuple(row) for row in rows]
    next_token = None
    if max_results is not None and len(points) > max_results:
        next_token = SearchUtils.create_page_token(offset + max_results)
        points = points[:max_results]
    return PagedList(points, next_token)


def raw_bulk(store, ids, key, max_results):
    with store.ManagedSessionMaker() as session:
        begin_read(session, store.db_type)
        ids = store._filter_entity_ids(session, EntityAssociationType.RUN, list(ids))
        if data := _exact_history(session, ids, key, max_results):
            return [(rid, *point) for rid, rows in data.items() for point in rows][:max_results]
        query = (
            sa
            .select(_c.run_uuid, *_COLUMNS)
            .where(_c.key == key, _c.run_uuid.in_(ids))
            .order_by(_c.run_uuid, *_TIME_ORDER)
            .limit(max_results)
        )
        return [tuple(row) for row in session.connection().execute(query)]


def bulk(store, ids, key, max_results):
    return [
        MetricWithRunId(metric(key, row[1:]), row[0])
        for row in raw_bulk(store, ids, key, max_results)
    ]


def _hot_series(conn, ids, keys, bounds) -> Iterator[tuple[tuple[str, str], list[Point]]]:
    cols = (_c.run_uuid, _c.key, *_COLUMNS)
    query = sa.select(*cols).where(_c.run_uuid.in_(ids), _c.key.in_(keys)).order_by(*cols)
    if bounds:
        query = query.where(_c.step.between(*bounds))
    with conn.execute(query.execution_options(yield_per=8192)) as rows:
        for pair, group in groupby(rows, itemgetter(0, 1)):
            yield pair, [row[2:] for row in group]


def _query(rid, key, bounds):
    stmt = sa.select(*_COLUMNS).where(_c.run_uuid == rid, _c.key == key)
    if bounds:
        stmt = stmt.where(_c.step.between(*bounds))
    return stmt.order_by(*_COLUMNS)


def _large_series(conn, rid, key, limit, bounds):
    # Both ordered cursors share the count's repeatable-read snapshot. Never
    # materialize millions of unselected points in a web worker.
    stmt = _query(rid, key, bounds)
    stats = stmt.order_by(None).with_only_columns(
        sa.func.count(),
        sa.func.max(_c.step),
        sa.func.max(_c.timestamp),
        sa.func.max(sa.func.abs(_c.value)),
    )
    count, end, latest, scale = conn.execute(stats).one()
    stmt = stmt.execution_options(yield_per=8192)
    with conn.execute(stmt) as rows, conn.execute(stmt) as ahead:
        return stream_lttb(map(tuple, rows), map(tuple, ahead), count, end, latest, scale, limit)


def _snapshots(conn, root, ids, keys):
    if not root or conn.dialect.name != POSTGRES:
        return {}
    try:
        # Keep the transaction usable for fallback if fingerprinting isn't
        # supported by this database version or the connection's read role.
        with conn.begin_nested():
            return archive.matching_snapshots(conn, root, ids, keys)
    except Exception:
        _logger.warning("Ignoring unavailable metric snapshots.", exc_info=True)
        return {}


@contextmanager
def _chart_connection(store, ids):
    with store.ManagedSessionMaker() as session:
        begin_read(session, store.db_type)
        for rid in dict.fromkeys(ids):
            store._validate_run_accessible(session, rid)
        yield session, session.connection()


def _time_origins(conn, ids, keys):
    # The origin must stay fixed when the first visible point changes. Each
    # run and metric may have started at a different time.
    stmt = (
        sa
        .select(_c.run_uuid, _c.key, sa.func.min(_c.timestamp))
        .where(_c.run_uuid.in_(ids), _c.key.in_(keys))
        .group_by(_c.run_uuid, _c.key)
    )
    return {(rid, key): ts for rid, key, ts in conn.execute(stmt)}


def _detail_query(rid, key, axis, bounds):
    if axis == "step":
        return _query(rid, key, bounds)
    # Timestamps may be out of order or tied across many steps.
    lower, upper = bounds
    return (
        sa
        .select(*_COLUMNS)
        .where(
            _c.run_uuid == rid,
            _c.key == key,
            _c.timestamp.between(lower, upper) if lower <= upper else sa.false(),
        )
        .order_by(_c.timestamp, _c.step, _c.value, _c.is_nan)
    )


def detail_page(store, ids, keys, limit, bounds, offset, token=None, *, axis="step", binary=False):
    """Return exact points and a continuation bound to the complete preceding prefix.

    Changes after the prefix are harmless. An older writer can also edit a value,
    insert a tied step, or append to an already exhausted series. Verify every
    previously returned record before joining a subsequent page. A conflict
    discards the whole view. No cursor or transaction survives an HTTP request.
    """
    data = {}
    prefixes = {}
    # Store callers can request an unbounded page on the step axis.
    left, right = bounds if bounds is not None else (-(2**63), 2**63 - 1)
    with _chart_connection(store, ids) as (_, conn):
        origins = _time_origins(conn, ids, keys) if axis == "elapsed" else {}
        extra = {}
        if origins:
            extra["time_origins"] = [[r, k, ts] for (r, k), ts in sorted(origins.items())]
        for rid in ids:
            for key in keys:
                origin = origins.get((rid, key), 0)
                lower = max(-(2**63), left + origin)
                upper = min(2**63 - 1, right + origin)
                if lower > upper:
                    if token:
                        prefixes[rid, key] = hashlib.sha256()
                    continue
                page = None
                if binary and store.db_type == POSTGRES:
                    # Reuse the exact bytes for rendering and continuation
                    # digests. Stream instead if the prefix exceeds the cap.
                    page = packed.raw_page(
                        conn,
                        rid,
                        key,
                        limit + offset if token else limit,
                        0 if token else offset,
                        binary=True,
                        bounds=(lower, upper),
                        by_step=axis == "step",
                    )
                if page is not None:
                    if token:
                        prefixes[rid, key] = hashlib.sha256(page[:offset].raw)
                        page = page[offset:]
                    if page:
                        data[rid, key] = page
                    continue
                stmt = _detail_query(rid, key, axis, (lower, upper))
                if token:
                    # Only a continuation pays for checking earlier data. Stream
                    # the prefix in bounded batches under the page's read snapshot.
                    stmt = stmt.limit(offset + limit + 1).execution_options(yield_per=1024)
                    with conn.execute(stmt) as rows:
                        digest = hashlib.sha256()
                        for row in islice(rows, offset):
                            digest.update(packed._POINT.pack(*row))
                        prefixes[rid, key] = digest
                        points = list(map(tuple, rows))
                else:
                    stmt = stmt.offset(offset).limit(limit + 1)
                    points = list(map(tuple, conn.execute(stmt)))
                if points:
                    data[rid, key] = points

    more = any(len(rows) > limit for rows in data.values())
    if not token and (offset or not more):
        # Also support older callers which page by offset alone.
        if more:
            extra["next_offset"] = offset + limit
        return data, extra

    def signature(position):
        identity = [ids, keys, bounds, limit, position]
        if axis != "step":
            identity.extend([axis, extra.get("time_origins")])
        head = json.dumps(identity, separators=(",", ":"))
        return hashlib.sha256(head.encode())

    received = signature(offset)
    sent = signature(offset + limit)
    for rid in ids:
        for key in keys:
            digest = prefixes[rid, key] if token else hashlib.sha256()
            received.update(digest.digest())
            if more:
                points = data.get((rid, key), ())[:limit]
                if isinstance(points, records.Records):
                    digest.update(points.raw)
                else:
                    for point in points:
                        digest.update(packed._POINT.pack(*point))
                sent.update(digest.digest())
    if token and received.hexdigest() != token:
        return None, {}
    if more:
        extra.update(next_offset=offset + limit, next_detail_token=sent.hexdigest())
    return data, extra


def series(
    store,
    ids,
    keys,
    max_points,
    bounds=None,
    *,
    legacy=False,
    detail_offset=None,
    binary=False,
    time_origins=None,
):
    level = -max_points if legacy else max_points

    def sample(points):
        if binary and isinstance(points, records.Records):
            if len(points) <= max_points:
                return points
            if selected := blood.gather(points.raw, max_points, legacy):
                return selected
        elif len(points) > max_points:
            if selected := blood.sample(points, blood.pack(points), max_points, legacy):
                return selected
        return (interval if legacy else lttb)(points, max_points)

    if detail_offset is not None:
        return detail_page(store, ids, keys, max_points, bounds, detail_offset)[0]

    output = {}
    root = MLFLOW_FAST_ARCHIVE_ROOT.get()
    with _chart_connection(store, ids) as (session, conn):
        # The earliest timestamp may be omitted by step-based sampling. Derive
        # relative time from the complete series in this same read snapshot.
        if time_origins is not None:
            time_origins.update(_time_origins(conn, ids, keys))
        # Validation must precede all cache accesses, even on a hit. Unbounded,
        # exact, active and ranged reads are never memoized.
        cache_keys = {}
        if store.db_type == POSTGRES and not root and not bounds and level in LEVELS:
            try:
                with conn.begin_nested():
                    cache_keys = archive.sample_keys(conn, ids, keys, level)
            except Exception:
                _logger.warning("Cannot identify a safe sample cache key.", exc_info=True)
            output.update(archive.get_samples(cache_keys, binary=binary))
        snapshots = _snapshots(conn, root, ids, keys)
        missing = defaultdict(list)
        for rid in dict.fromkeys(ids):
            if rid in snapshots:
                directory, record, matched = snapshots[rid]
                try:
                    if bounds or level not in LEVELS + INTERVAL_LEVELS:
                        # Keep full-resolution Parquet reads bounded across many keys.
                        if sum(record["series"][k][0] for k in matched) > packed.MAX_POINTS:
                            matched = []
                    cold = (
                        archive.read_series(
                            directory, record, matched, level, bounds, binary=binary
                        )
                        if matched
                        else {}
                    )
                except Exception:
                    _logger.warning(
                        "Ignoring unreadable metric snapshot for %s.", rid, exc_info=True
                    )
                else:
                    for key, points in cold.items():
                        output[rid, key] = sample(points)
            if needed := tuple(k for k in keys if (rid, k) not in output):
                missing[needed].append(rid)
        for needed, run_ids in missing.items():
            if store.db_type == POSTGRES:
                oversized = []
                for pair, points in packed.fetch(
                    conn, run_ids, needed, bounds, max_points, legacy, detail_offset, binary=binary
                ):
                    if points is None:
                        oversized.append(pair)
                    else:
                        output[pair] = points
                for rid, key in oversized:
                    if legacy:
                        lo, hi = bounds or (None, None)
                        rows = store._sample_metric_history_single_run(
                            session, rid, key, max_points, lo, hi
                        )
                        output[rid, key] = [
                            (p.step, p.timestamp, 0.0, True)
                            if math.isnan(p.value)
                            else (p.step, p.timestamp, p.value, False)
                            for p in rows
                        ]
                    else:
                        output[rid, key] = _large_series(conn, rid, key, max_points, bounds)
            else:
                for pair, points in _hot_series(conn, run_ids, needed, bounds):
                    output[pair] = sample(points)
        if cache_keys:
            archive.remember_samples(cache_keys, output)
    return output


def bulk_interval(store, ids, key, limit, start_step, end_step):
    bounds = (start_step, end_step) if start_step is not None else None
    data = series(store, ids, [key], limit, bounds, legacy=True)
    return [
        MetricWithRunId(metric(key, point), rid)
        for rid in ids
        for point in data.get((rid, key), [])
    ]
