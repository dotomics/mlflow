"""Streaming export and exact dual-read verification for the offline compactor."""

import hashlib
import os
import struct
from itertools import groupby
from operator import itemgetter

import pyarrow as pa
import pyarrow.parquet as pq
import sqlalchemy as sa

from mlflow.exceptions import MlflowException
from mlflow.store.tracking.dbmodels.models import SqlMetric
from mlflow.store.tracking.fast import blood
from mlflow.store.tracking.fast.sampling import INTERVAL_LEVELS, LEVELS, interval, lttb
from mlflow.utils.fast_storage import sync_directory

RAW = pa.schema([
    ("key", pa.string()),
    ("step", pa.int64()),
    ("timestamp", pa.int64()),
    ("value", pa.float64()),
    ("is_nan", pa.bool_()),
])
PYRAMID = RAW.append(pa.field("level", pa.int16()))
_BATCH = 32768
_FLOAT8 = struct.Struct(">d")


def sql_series(connection, run_id):
    c = SqlMetric.__table__.c
    columns = [c.key, c.step, c.timestamp, c.value, c.is_nan]
    # Read the stored IEEE bits even on a server configured to round
    # textual floats. Preserve the numeric (not bytewise) sort order.
    query = (
        sa
        .select(c.key, c.step, c.timestamp, sa.func.float8send(c.value), c.is_nan)
        .where(c.run_uuid == run_id)
        .order_by(*columns)
    )
    rows = connection.execute(query.execution_options(yield_per=_BATCH))
    try:
        for key, group in groupby(rows, itemgetter(0)):
            yield (
                key,
                [
                    (step, timestamp, _FLOAT8.unpack(bits)[0], is_nan)
                    for _, step, timestamp, bits, is_nan in group
                ],
            )
    finally:
        rows.close()


def parquet_batches(path, size=_BATCH):
    with pq.ParquetFile(path, page_checksum_verification=True) as reader:
        for batch in reader.iter_batches(batch_size=size):
            yield list(zip(*(col.to_pylist() for col in batch.columns)))


def _levels(points, *, export=False):
    if len(points) <= min(LEVELS):
        yield 0, points
    else:
        # Verification independently recomputes every level in Python.
        raw = blood.pack(points) if export else None
        for level in LEVELS:
            yield level, blood.sample(points, raw, level, False) or lttb(points, level)
        for level in INTERVAL_LEVELS:
            yield level, blood.sample(points, raw, -level, True) or interval(points, -level)


class _Writer:
    def __init__(self, path, schema):
        self.schema = schema
        self.writer = pq.ParquetWriter(
            path,
            schema,
            compression="zstd",
            compression_level=3,
            use_dictionary=["key"],
            write_statistics=True,
            write_page_checksum=True,
        )
        self.buffer = []

    def add(self, rows):
        for row in rows:
            self.buffer.append(row)
            if len(self.buffer) == _BATCH:
                self.flush()

    def flush(self):
        if self.buffer:
            self.writer.write_table(
                pa.Table.from_arrays(list(zip(*self.buffer)), schema=self.schema)
            )
            self.buffer.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc, *_):
        try:
            if exc is None:
                self.flush()
        finally:
            self.writer.close()


def write_files(connection, run_id, raw_path, pyramid_path):
    count = 0
    with _Writer(raw_path, RAW) as raw, _Writer(pyramid_path, PYRAMID) as pyramid:
        for key, points in sql_series(connection, run_id):
            raw.add((key, *point) for point in points)
            count += len(points)
            for level, sample in _levels(points, export=True):
                pyramid.add((key, *point, level) for point in sample)
    for path in (raw_path, pyramid_path):
        with path.open("rb") as f:
            os.fsync(f.fileno())
    sync_directory(raw_path.parent)
    return count


def _encoded(row):
    # Compare IEEE 754 bits as well as both signed 64-bit axes and the NaN flag.
    key, step, timestamp, value, is_nan, *level = row
    return key, struct.pack(">qqd?", step, timestamp, value, is_nan), level


def verify_files(connection, run_id, raw_path, pyramid_path, count):
    def records(path):
        for batch in parquet_batches(path):
            yield from batch

    raw = records(raw_path)
    pyramid = records(pyramid_path)
    seen = 0
    series = {}

    def check(expected, rows):
        observed = next(rows, None)
        if observed is None or _encoded(observed) != _encoded(expected):
            raise MlflowException(f"Metric verification failed for run {run_id} at row {seen}.")

    for key, points in sql_series(connection, run_id):
        digest = hashlib.sha256()
        for point in points:
            check((key, *point), raw)
            digest.update(struct.pack(">qqd?", *point))
            seen += 1
        series[key] = [len(points), digest.hexdigest()]
        for level, sample in _levels(points):
            for point in sample:
                check((key, *point, level), pyramid)
    if seen != count or next(raw, None) is not None or next(pyramid, None) is not None:
        raise MlflowException(f"Metric verification failed for run {run_id}: row count mismatch.")
    return series
