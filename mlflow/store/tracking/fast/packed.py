"""Bounded PostgreSQL fast path for live charts.

Keep PostgreSQL's native integer and IEEE 754 representations. Materialize
Python tuples only for selected points, except when steps have ties.
"""

import hashlib
import logging
import struct
import threading
from collections import defaultdict
from io import BytesIO
from itertools import product
from math import fsum
from typing import NamedTuple
from weakref import ref

import sqlalchemy as sa
from cachetools import LRUCache

from mlflow.store.tracking.fast import archive, blood, records
from mlflow.store.tracking.fast.sampling import (
    INTERVAL_LEVELS,
    LEVELS,
    Point,
    bucket_edges,
    interval,
    interval_indices,
    lttb,
    lttb_indices,
    preserve,
)
from mlflow.utils import fast_blood

_POINT = records.POINT
_DTYPE = records.DTYPE
MAX_POINTS = 100000

_SERIES = sa.text("""
    SELECT ordinal, samples.points
    FROM unnest(CAST(:ids AS varchar[]), CAST(:keys AS varchar[]), CAST(:starts AS bigint[]))
         WITH ORDINALITY AS wanted(rid, metric, lo, ordinal)
    CROSS JOIN LATERAL (
        SELECT string_agg(
            int8send(step) || int8send("timestamp") || float8send(value) || boolsend(is_nan),
            ''::bytea
        ) AS points
        FROM (
            SELECT step, "timestamp", value, is_nan
            FROM metrics
            WHERE run_uuid = rid AND key = metric AND step BETWEEN lo AND :hi
            ORDER BY step LIMIT :cap
        ) AS source
    ) AS samples
""")


# Only fixed clauses are interpolated. The metric, run, bounds and limits
# always use typed bind parameters. Each point occupies exactly 25 bytes.
_PAGE = """
    SELECT CAST(1 AS bigint), string_agg(
        int8send(step) || int8send("timestamp") || float8send(value) || boolsend(is_nan),
        ''::bytea
    )
    FROM (
        SELECT step, "timestamp", value, is_nan
        FROM metrics WHERE run_uuid = :rid AND key = :key {predicate}
        ORDER BY {order} LIMIT :cap OFFSET :start
    ) AS page
"""
_TIME = '"timestamp", step, value, is_nan'
_RAW_PAGE = sa.text(_PAGE.format(predicate="", order=_TIME))
_CLOCK_PAGE = sa.text(
    _PAGE.format(predicate='AND "timestamp" BETWEEN :lower AND :upper', order=_TIME)
)
_STEP_PAGE = sa.text(
    _PAGE.format(
        predicate="AND step BETWEEN :lower AND :upper",
        order='step, "timestamp", value, is_nan',
    )
)


# PostgreSQL COPY wire format for two fields, bigint position and nullable
# bytea points. psycopg 2 would otherwise expand every byte to two hex digits
# on the wire. See https://www.postgresql.org/docs/16/sql-copy.html.
_COPY_HEADER = b"PGCOPY\n\xff\r\n\0" + b"\0" * 8
_COPY_ROW = struct.Struct(">hiqI")
_COPY_NULL = 0xFFFFFFFF


def _copy_rows(raw, count):
    if not raw.startswith(_COPY_HEADER):
        raise ValueError("Unexpected PostgreSQL binary header")
    offset = len(_COPY_HEADER)
    data = {}
    for _ in range(count):
        fields, width, pos, size = _COPY_ROW.unpack_from(raw, offset)
        offset += _COPY_ROW.size
        if fields != 2 or width != 8 or not 1 <= pos <= count or pos in data:
            raise ValueError("Invalid metric series position")
        if size == _COPY_NULL:
            data[pos] = None
        elif size > (MAX_POINTS + 1) * _POINT.size or size % _POINT.size:
            raise ValueError("Invalid metric series length")
        else:
            data[pos] = raw[offset : offset + size]
            offset += size
    if raw[offset:] != b"\xff\xff":
        raise ValueError("Invalid PostgreSQL binary trailer")
    return data.items()


def _binary(conn, args, statement=_SERIES):
    # All request data is bound by the driver. This is a fixed SELECT on
    # the caller's existing read-only connection and visibility snapshot.
    stmt = str(statement.compile(conn))
    with conn.connection.driver_connection.cursor() as cur:
        if conn.dialect.driver == "psycopg":
            cur.execute(stmt, args, binary=True)
            return cur.fetchall()
        out = BytesIO()
        query = cur.mogrify(stmt, args)
        cur.copy_expert(b"COPY (" + query + b") TO STDOUT WITH (FORMAT binary)", out)
        return _copy_rows(out.getvalue(), len(args["ids"]) if statement is _SERIES else 1)


def _try_binary(conn, args, statement=_SERIES):
    try:
        with conn.begin_nested():
            return _binary(conn, args, statement)
    except (AttributeError, NotImplementedError, struct.error, ValueError):
        return None
    except conn.dialect.dbapi.Error as exc:
        # A proxy can prohibit COPY. Do not retry cancelled queries,
        # timeouts, disconnects or unrelated database errors.
        if (getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)) not in (
            "42501",
            "0A000",
        ):
            raise
        return None


def raw_page(conn, rid, key, limit, offset, *, binary=False, bounds=None, by_step=False):
    """Fetch an ordered page. None selects the streaming fallback."""
    if conn.dialect.driver not in ("psycopg2", "psycopg") or (
        limit is not None and not 0 < limit <= MAX_POINTS
    ):
        return None
    args = {"rid": rid, "key": key, "cap": (limit or MAX_POINTS) + 1, "start": offset}
    statement = _RAW_PAGE
    if bounds is not None:
        args.update(lower=bounds[0], upper=bounds[1])
        statement = _STEP_PAGE if by_step else _CLOCK_PAGE
    data_rows = _try_binary(conn, args, statement)
    if data_rows is None:
        return None
    ((_, data),) = data_rows
    if data is None:
        data = b""
    if limit is None and len(data) > MAX_POINTS * _POINT.size:
        return None
    return records.Records(data) if binary else _POINT.iter_unpack(data)


def _read(conn, pairs, hits, lo, hi):
    use_binary = conn.dialect.driver in ("psycopg2", "psycopg")
    for start in range(0, len(pairs), 8):
        batch = pairs[start : start + 8]
        args = {
            "ids": [rid for rid, key in batch],
            "keys": [key for rid, key in batch],
            "starts": [hits[p].end_step + 1 if p in hits else lo for p in batch],
            "cap": MAX_POINTS + 1,
            "hi": hi,
        }
        records = _try_binary(conn, args) if use_binary else None
        if records is None:
            use_binary = False
            records = conn.execute(_SERIES, args).all()
        for pos, points in records:
            yield batch[pos - 1], points


def select(data, limit, legacy, detail_offset=None, *, binary=False):
    import numpy as np

    if detail_offset is None and fast_blood.available():
        if binary:
            if block := blood.gather(data, limit, legacy):
                return block
        elif (order := blood.indices(data, limit, legacy)) is not None:
            return [_POINT.unpack_from(data, i * _POINT.size) for i in order]
    rows = np.frombuffer(data, dtype=_DTYPE)
    n = len(rows)
    steps = rows["f0"]
    if (steps[1:] <= steps[:-1]).any():
        # A step-only index doesn't define order among ties. Include all PK
        # columns, including the NaN flag, exactly as the regular store does.
        points = sorted(_POINT.iter_unpack(data))
        if detail_offset is not None:
            return points[detail_offset : detail_offset + limit + 1]
        return (interval if legacy else lttb)(points, limit)
    if detail_offset is not None:
        indices = range(detail_offset, min(detail_offset + limit + 1, n))
    elif legacy:
        indices = interval_indices(n, limit)
    elif n <= limit:
        indices = range(n)
    elif limit <= 2:
        indices = [n - 1] if limit == 1 else [0, n - 1]
    else:
        values = rows["f2"]
        gaps = rows["f3"].nonzero()[0].tolist()
        if gaps:
            valid = (~rows["f3"]).nonzero()[0]
            finite = values[valid]
            low = int(valid[finite.argmin()]) if valid.size else 0
            high = int(valid[finite.argmax()]) if valid.size else 0
        else:
            low = int(values.argmin())
            high = int(values.argmax())
        indices = lttb_indices(steps.tolist(), values.tolist(), limit, low, high, gaps)
    if binary:
        return records.Records(rows[indices].tobytes())
    return [_POINT.unpack_from(data, i * _POINT.size) for i in indices]


def aligned(data, limit, *, binary=False):
    """Vectorize the same LTTB recurrence across regularly spaced training logs.

    Require identical lengths, unit step spacing after subtracting the first
    step, no gaps and no rescaling. All other cases use the reference path.
    Apply the same fsum and tie rules regardless of other series in a batch.
    """
    import numpy as np

    n = len(data[0]) // _POINT.size
    rows = [np.frombuffer(d, dtype=_DTYPE) for d in data]
    for row in rows:
        steps = row["f0"]
        if (
            len(row) != n
            or int(steps[-1]) - int(steps[0]) != n - 1
            or not np.all(np.diff(steps) == 1)
            or row["f3"].any()
        ):
            return None

    y = np.stack([r["f2"] for r in rows])
    if not np.all(np.isfinite(y)) or np.abs(y).max() > 1e250:
        return None
    low = y.argmin(axis=1)
    high = y.argmax(axis=1)
    edges = bucket_edges(n, limit)

    def means(values):
        return [fsum(values[end:stop]) / (stop - end) for end, stop in zip(edges[1:], edges[2:])]

    averages = np.array([means(row.tolist()) for row in y]).T
    count = len(rows)
    selected = np.empty((limit - 2, count), dtype=int)
    areas = np.empty_like(selected, dtype=np.float64)
    series = np.arange(count)
    x = np.arange(n, dtype=np.float64)
    ax = np.zeros(count)
    ay = y[:, 0]
    with np.errstate(under="ignore"):
        for i, (start, end, stop) in enumerate(zip(edges, edges[1:], edges[2:])):
            dx = (end + stop - 1) * 0.5 - ax
            dy = averages[i] - ay
            weight = np.abs(
                dx[:, None] * (y[:, start:end] - ay[:, None])
                - (x[start:end] - ax[:, None]) * dy[:, None]
            )
            best = weight.argmax(axis=1)
            a = start + best
            ax = x[a]
            ay = y[series, a]
            selected[i] = a
            areas[i] = weight[series, best]

    result = []
    for raw, indices, weights, lo, hi in zip(
        data, selected.T.tolist(), areas.T.tolist(), low.tolist(), high.tolist()
    ):
        keep = preserve(n, limit, {0, n - 1, *indices}, zip(weights, indices), lo, hi, ())
        if binary:
            result.append(records.Records(np.frombuffer(raw, dtype=_DTYPE)[keep].tobytes()))
        else:
            result.append([_POINT.unpack_from(raw, i * _POINT.size) for i in keep])
    return result


# These are candidates only. An opt-in chart of an active run must see
# changes even when the writer is a completely unmodified older server.
class _Prefix(NamedTuple):
    raw: bytes
    signature: list[int | str]
    end_step: int
    sample: tuple[Point, ...] | records.Records


_recent = LRUCache(
    maxsize=64 * 1024**2,
    getsizeof=lambda entry: 1024 + len(entry.raw) + 192 * len(entry.sample),
)
_lock = threading.Lock()
_logger = logging.getLogger(__name__)


def _verified(conn, cache_keys):
    with _lock:
        prior = {pair: _recent[k] for pair, k in cache_keys.items() if k in _recent}
    if not prior:
        return {}
    try:
        # Never use the run status, age, latest value or count as proof.
        # A match covers every ordered step, timestamp, value bit and NaN flag.
        with conn.begin_nested():
            matches = archive.verified_pairs(
                conn,
                {pair: entry.signature for pair, entry in prior.items()},
                canonical=False,
                ends={pair: entry.end_step for pair, entry in prior.items()},
            )
        return {pair: prior[pair] for pair in matches}
    except Exception:
        _logger.warning("Ignoring unavailable chart signatures.", exc_info=True)
        return {}


def fetch(conn, ids, keys, bounds, limit, legacy, detail_offset, *, binary=False):
    lo, hi = bounds or (-(2**63), 2**63 - 1)
    pairs = list(product(ids, keys))
    if not pairs:
        return
    level = -limit if legacy else limit
    cache_keys = {}
    hits = {}
    if (
        not bounds
        and detail_offset is None
        and len(pairs) >= 5
        and level in LEVELS + INTERVAL_LEVELS
    ):
        scope = ref(conn.engine.pool)
        cache_keys = {pair: (scope, pair, level) for pair in pairs}
        hits = _verified(conn, cache_keys)
        # No possible tail when the last step is already INT64_MAX.
        for pair, prior in hits.items():
            if prior.end_step == hi:
                yield pair, records.restore(prior.sample, binary)
        pairs = [p for p in pairs if p not in hits or hits[p].end_step < hi]
        if not pairs:
            return

    def flush(groups):
        for size, group in groups.items():
            samples = None
            if (
                len(group) >= 12
                and size >= 8 * limit * _POINT.size
                and level in LEVELS
                and not fast_blood.available()
            ):
                samples = aligned([raw for _, raw in group], limit, binary=binary)
            for index, (pair, raw) in enumerate(group):
                points = (
                    samples[index]
                    if samples is not None
                    else select(raw, limit, legacy, detail_offset, binary=binary)
                )
                if cache_keys and size > limit * _POINT.size:
                    signature = [size // _POINT.size, hashlib.sha256(raw).hexdigest()]
                    entry = _Prefix(raw, signature, points[-1][0], records.cache(points))
                    with _lock:
                        _recent[cache_keys[pair]] = entry
                yield pair, points

    pending = defaultdict(list)
    buffered = 0
    for (rid, key), data in _read(conn, pairs, hits, lo, hi):
        prior = hits.get((rid, key))
        if not data:
            if prior:
                yield (rid, key), records.restore(prior.sample, binary)
            continue
        # A write at or before the last step invalidates the entire
        # prefix. A strict append changes bucket edges, so recompute
        # the full selection from original bytes, never from samples.
        raw = prior.raw + bytes(data) if prior else bytes(data)
        if len(raw) > MAX_POINTS * _POINT.size:
            yield (rid, key), None
            continue
        if buffered + len(raw) > 20 * 1024**2:
            yield from flush(pending)
            pending.clear()
            buffered = 0
        pending[len(raw)].append(((rid, key), raw))
        buffered += len(raw)
    yield from flush(pending)


# The run IDs have already passed the store's workspace filter. Page before
# grouping and preserve the original database collation and all tie-breakers.
# The additional sentinel row lets an unbounded request use the regular
# streaming implementation without accumulating unbounded bytea in PostgreSQL.
_HISTORY = sa.text("""
    SELECT run_uuid, string_agg(
        int8send(step) || int8send("timestamp") || float8send(value) || boolsend(is_nan),
        ''::bytea ORDER BY "timestamp", step, value, is_nan
    )
    FROM (
        SELECT run_uuid, step, "timestamp", value, is_nan
        FROM metrics
        WHERE run_uuid = ANY(CAST(:ids AS varchar[])) AND key = :key
        ORDER BY run_uuid, "timestamp", step, value, is_nan
        LIMIT :cap OFFSET :start
    ) AS page
    GROUP BY run_uuid ORDER BY run_uuid
""")


def history(conn, ids, key, start, cap):
    args = {"ids": ids, "key": key, "start": start, "cap": cap}
    if conn.dialect.driver == "psycopg":
        with conn.connection.driver_connection.cursor() as cur:
            cur.execute(str(_HISTORY.compile(conn)), args, binary=True)
            return [(rid, records.Records(raw)) for rid, raw in cur]
    return [(rid, records.Records(raw)) for rid, raw in conn.execute(_HISTORY, args)]


# Limit the entire batch before allocating per-run buffers. Run and key are
# still database fields. Only SQL-selected, scoped runs can contribute bytes.
_LATEST = sa.text("""
    SELECT run_uuid, count(*), string_agg(
        int4send(octet_length(name)) || name ||
        int8send(step) || int8send("timestamp") || float8send(value) || boolsend(is_nan),
        ''::bytea
    )
    FROM (
        SELECT run_uuid, convert_to(key, 'UTF8') AS name, step, "timestamp", value, is_nan
        FROM latest_metrics
        WHERE run_uuid = ANY(CAST(:ids AS varchar[]))
          AND (NOT :exclude OR key NOT LIKE 'system/%')
        LIMIT 25001
    ) AS page
    GROUP BY run_uuid
""")


def latest(conn, ids, exclude):
    args = {"ids": ids, "exclude": exclude}
    if conn.dialect.driver == "psycopg":
        with conn.connection.driver_connection.cursor() as cur:
            cur.execute(str(_LATEST.compile(conn)), args, binary=True)
            rows = cur.fetchall()
    else:
        rows = conn.execute(_LATEST, args).all()
    if sum(count for _, count, _ in rows) > 25000:
        return None
    return {rid: bytes(data) for rid, _, data in rows}
