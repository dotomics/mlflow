"""Wire format shared by the PostgreSQL, Arrow and Blood adapters."""

import json
import struct
from array import array
from sys import byteorder

from mlflow.store.tracking.fast.records import POINT, Records
from mlflow.utils.fast_blood import available, invoke

MAX_ROWS = 1 << 20


def pack(points):
    if not available() or not 0 < len(points) <= MAX_ROWS:
        return None
    if isinstance(points, Records):
        return points.raw
    return b"".join(POINT.pack(*point) for point in points)


def indices(raw, limit, legacy):
    """Select original records. No values are returned by the sampling module."""
    n = len(raw) // POINT.size
    count = min(n, limit)
    if not count or n > MAX_ROWS:
        return None
    offsets = invoke("select", raw, 4 * count, limit, int(legacy), stride=4)
    if offsets is None or len(offsets) != count * 4:
        return None
    order = array("I", offsets)
    if byteorder != "little":
        order.byteswap()
    if order.itemsize != 4 or max(order) >= n or len(set(order)) != count:
        return None
    return order


def sample(points, raw, limit, legacy):
    if raw is not None and (selected := indices(raw, limit, legacy)) is not None:
        return [points[i] for i in selected]
    return None


_FRAME = struct.Struct(">III")


def render(groups, *, columns=False):
    """Render a JSON array from already authorized, ordered series."""
    size = 2
    frames = bytearray()
    for rid, key, samples in groups:
        if not samples:
            continue
        n = len(samples)
        rid = rid.encode()
        key = key.encode()
        # Even an all-control-character key fits (six bytes per escape).
        strings = 6 * (len(rid) + len(key))
        size += strings + 128 + 72 * n if columns else (144 + strings) * n
        if len(frames) + n * POINT.size > 32 * 1024**2:
            return None
        frames.extend(_FRAME.pack(len(key), len(rid), n))
        frames.extend(key)
        frames.extend(rid)
        if isinstance(samples, Records):
            frames.extend(samples.raw)
        else:
            raw = pack(samples)
            if raw is None:
                return None
            frames.extend(raw)
    if not frames:
        return b"[]"
    result = invoke("render", frames, min(size, 16 * 1024**2), int(columns))
    if result and result.startswith(b"[") and result.endswith(b"]"):
        return result
    return None


def gather(raw, limit, legacy):
    size = min(len(raw), limit * POINT.size)
    result = invoke("gather", raw, size, limit, int(legacy))
    if result is not None and len(result) == size:
        return Records(result)
    return None


def chronological(rows):
    if isinstance(rows, Records) and rows:
        result = invoke("chronological", rows.raw, len(rows.raw))
        if result is not None and len(result) == len(rows.raw):
            return Records(result)
    return sorted(rows, key=lambda p: p[1])


_U32 = struct.Struct(">I")


def latest_rows(raw):
    """Materialize normal RunData only if an MLflow hook or Python needs it."""
    pos = 0
    while pos < len(raw):
        length = _U32.unpack_from(raw, pos)[0]
        pos += 4
        key = raw[pos : pos + length].decode()
        pos += length
        step, timestamp, value, is_nan = POINT.unpack_from(raw, pos)
        pos += POINT.size
        yield key, float("nan") if is_nan else value, timestamp, step


def page(kind, header, blocks):
    if len(header) > 4 * 1024**2:
        return None
    frames = bytearray(_U32.pack(len(header)))
    frames.extend(header)
    for block in blocks:
        if len(frames) + 4 + len(block) > 8 * 1024**2:
            return None
        frames.extend(_U32.pack(len(block)))
        frames.extend(block)
    capacity = min(16 * 1024**2, 1024 + len(frames) * 8)
    result = invoke("page", frames, capacity, kind)
    if result and (
        (kind == 2 and result[0] == 123 and result[-1] == 125)
        or (kind != 2 and result[0] == 91 and result[-1] == 93)
    ):
        return result
    return None


def catalog(source, run, keys, max_count):
    """Project only eligible signatures, without exposing a filesystem path to Wasm."""
    if len(source) <= 4 * 1024**2 and available():
        header = json.dumps([run.run_uuid, run.end_time, max_count, keys]).encode()
        frames = _U32.pack(len(header)) + header + source
        if result := invoke("catalog", frames, min(len(source) + 128, 1024 + len(header) * 128)):
            return json.loads(result)
    return json.loads(source)
