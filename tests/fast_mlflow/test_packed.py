import math
import random
import struct
from unittest.mock import patch

import pytest
import sqlalchemy as sa

from mlflow.entities import Metric
from mlflow.store.tracking.dbmodels.models import SqlMetric
from mlflow.store.tracking.fast import history, packed, records, sampling


def _wire(points):
    return b"".join(struct.pack(">qqd?", *point) for point in points)


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("ties", [False, True])
def test_native_postgres_bytes_match_reference_for_every_budget(legacy, ties):
    rng = random.Random(1729)
    for n in (1, 2, 3, 5, 37, 513, 1057, 25003):
        origin = -(2**63) if ties else 2**53
        points = [
            (origin + (i // 3 if ties else i), 2**62 - i, rng.uniform(-12, 12), False)
            for i in range(n)
        ]
        for i in range(0, n, 137):
            points[i] = (*points[i][:2], 0.0, True)
        if n > 10:
            for i, value in enumerate([0.0, -0.0, 1e-310, -1.79e308, 1.79e308], 1):
                points[i] = (*points[i][:2], value, False)
        data = _wire(points)
        ordered = sorted(points)
        for limit in (1, 2, 3, 4, 17, 256, 1000, 1024, 2500, n, n + 1):
            reference = (sampling.interval if legacy else sampling.lttb)(ordered, limit)
            assert _wire(packed.select(data, limit, legacy)) == _wire(reference)
            assert _wire(packed.select(data, limit, legacy, binary=True)) == _wire(reference)
            assert _wire(packed.select(data, limit, legacy, 4)) == _wire(ordered[4 : 5 + limit])


@pytest.mark.parametrize("value", [0.0, 1.0, -99.0])
def test_constant_series_and_gaps(value):
    points = [(n, 123, value, False) for n in range(1000)]
    points[200] = (200, 123, value + 1.0, False)
    points[201] = (201, 123, value - 1.0, False)
    points[202] = (202, 123, 0.0, True)
    selected = packed.select(_wire(points), 5, False)
    assert selected == [points[i] for i in [0, 200, 201, 202, 999]]
    assert not any(math.isnan(point[2]) for point in selected)


def test_all_nan_and_identical_steps_are_deterministic():
    points = [(0, 0, float(i), True) for i in range(1000)]
    for limit in (3, 4, 25, 100):
        sample = packed.select(_wire(points), limit, False)
        assert sample == sampling.lttb(points, limit)
        assert len(sample) == limit
        assert sample[0] == points[0]
        assert sample[-1] == points[-1]


@pytest.mark.parametrize("axis", ["step", "timestamp", "index"])
@pytest.mark.parametrize("gaps", ["none", "all", "some"])
def test_bounded_sample_is_identical_to_materialized_lttb(axis, gaps):
    rng = random.Random(1248)
    for n in (1, 2, 3, 5, 147, 1003):
        points = []
        for i in range(n):
            gap = gaps == "all" or (gaps == "some" and i % 23 == 0)
            value = rng.uniform(-1, 1)
            if i in (27, 122):
                value = (-1) ** i * 1.7976931348623157e308
            step = 2**56 + i // 2 if axis == "step" else -3
            stamp = -(2**62) + i if axis == "timestamp" else 1
            points.append((step, stamp, 0.0 if gap else value, gap))
        points.sort()
        scale = max(abs(p[2]) for p in points)
        for limit in (1, 2, 3, 4, 17, 256, 1000, 1001, n, n + 1):
            actual = sampling.stream_lttb(
                iter(points), iter(points), n, points[-1][0], points[-1][1], scale, limit
            )
            assert _wire(actual) == _wire(sampling.lttb(points, limit))


def test_oversized_series_uses_bounded_postgres_reads(postgres_store, monkeypatch):
    rid = postgres_store.create_run("0", "test", 0, [], "large").info.run_id
    postgres_store.log_batch(rid, [Metric("m", i / 3, 800 - i, i // 3) for i in range(433)], [], [])
    postgres_store.log_metric(rid, Metric("m", float("nan"), 700, 33))
    rows = history.series(postgres_store, [rid], ["m"], 1000)[rid, "m"]
    monkeypatch.setattr(packed, "MAX_POINTS", 40)
    for limit in (1, 2, 3, 256, 432, 500):
        for bounds in (None, (2, 105)):
            group = [r for r in rows if not bounds or bounds[0] <= r[0] <= bounds[1]]
            for legacy in (False, True):
                actual = history.series(postgres_store, [rid], ["m"], limit, bounds, legacy=legacy)
                expected = (sampling.interval if legacy else sampling.lttb)(group, limit)
                assert _wire(actual[rid, "m"]) == _wire(expected)
            page = history.series(postgres_store, [rid], ["m"], limit, bounds, detail_offset=35)
            assert _wire(page[rid, "m"]) == _wire(group[35 : 36 + limit])


@pytest.mark.parametrize("legacy", [False, True])
def test_repeated_active_charts_revalidate_all_bytes_including_same_size_edits(
    postgres_store, monkeypatch, legacy
):
    monkeypatch.setenv("MLFLOW_FAST_READS", "true")
    store = postgres_store
    rid = store.create_run("0", "test", 0, [], "changing").info.run_id
    keys = [f"loss-{k}" for k in range(7)]
    for k in keys:
        for i in range(0, 1500, 500):
            store.log_batch(rid, [Metric(k, j / 3, 5000 - j, j) for j in range(i, i + 500)], [], [])

    def fetch():
        return history.series(store, [rid], keys, 1000, legacy=legacy)

    with patch.object(packed, "select", wraps=packed.select) as sample:
        data = fetch()
        assert sample.call_count == len(keys)
        expected = data[rid, keys[0]].copy()
        data[rid, keys[0]].clear()
        assert fetch()[rid, keys[0]] == expected
        assert sample.call_count == len(keys)
        with store.engine.begin() as writer:
            writer.execute(
                sa
                .update(SqlMetric)
                .where(SqlMetric.run_uuid == rid, SqlMetric.key == keys[0], SqlMetric.step == 0)
                .values(value=-100)
            )
            assert fetch()[rid, keys[0]] == expected
        store.log_metric(rid, Metric(keys[1], 111, 6666, 3001))
        updated = fetch()
        assert updated[rid, keys[0]][0][2] == -100
        assert updated[rid, keys[1]][-1][:3] == (3001, 6666, 111.0)
        assert sample.call_count == len(keys) + 2
        assert fetch() == updated
        # A failed signature statement must leave the transaction usable.
        with patch.object(packed.archive, "_branches", return_value=sa.text("SELECT 1 / 0")):
            assert fetch() == updated
        assert sample.call_count == 2 * len(keys) + 2


@pytest.mark.parametrize("limit", [256, 1000, 1024])
def test_aligned_rows_match_reference_across_origins_and_precisions(limit):
    rng = random.Random(852)
    n = 25007
    raw = []
    for i, origin in enumerate([-(2**63), 0, 2**53, 2**63 - n]):
        for scale in [0.0, 1e-310, 1e244]:
            points = [
                (origin + j, 2**62 - j, rng.uniform(-0.9, 0.9) * scale, False) for j in range(n)
            ]
            if i:
                points[i] = (origin + i, 0, -0.0, False)
            raw.append(_wire(points))
    chosen = packed.aligned(raw, limit)
    blocks = packed.aligned(raw, limit, binary=True)
    for data, result, block in zip(raw, chosen, blocks, strict=True):
        assert isinstance(block, records.Records)
        assert _wire(result) == _wire(packed.select(data, limit, False)) == block.raw
    for exceptional in [(1, 0, 0.0, True), (2, 0, 0.0, False), (1, 0, 1e305, False)]:
        other = _wire([(0, 0, 1, False), exceptional]) + raw[3][50:]
        assert packed.aligned([raw[3], other], limit) is None


def test_prefix_reuse_extreme_steps_and_late_ties(postgres_store):
    rid = postgres_store.create_run("0", "test", 0, [], "prefix").info.run_id
    keys = [f"loss-{k}" for k in range(5)]
    for k in keys:
        postgres_store.log_batch(rid, [Metric(k, j / 3, 500 - j, j) for j in range(300)], [], [])

    def read():
        return history.series(postgres_store, [rid], keys, 256)

    assert len(read()[rid, keys[0]]) == 256
    for step, value in [(300, 11), (300, 12), (299, -13), (2**63 - 1, 15), (10, -20)]:
        postgres_store.log_metric(rid, Metric(keys[0], value, 501, step))
        response = read()
        again = read()
        assert response == again
        with patch.object(packed, "_verified", return_value={}):
            new = read()
        assert response == new


def test_copy_reader_rejects_malformed_headers_lengths_rows_and_trailers():
    data = _wire([(-(2**63), 2**63 - 1, -0.0, False)])
    head = packed._COPY_HEADER
    row = struct.pack(">hiqi", 2, 8, 2, len(data))
    empty = struct.pack(">hiqi", 2, 8, 1, -1)
    end = b"\xff\xff"
    original = head + row + data + empty + end
    assert dict(packed._copy_rows(original, 2)) == {1: None, 2: data}
    for bad in (
        original[1:],
        original[:-2],
        original + end,
        head + empty + row + data[:-1] + end,
        head + empty + empty + end,
        head + empty + struct.pack(">hiqi", 3, 8, 2, 25) + data + end,
        head + empty + struct.pack(">hiqi", 2, 4, 2, 25) + data + end,
        head + empty + struct.pack(">hiqi", 2, 8, 3, 25) + data + end,
        head + empty + struct.pack(">hiqi", 2, 8, 2, 24) + data[:-1] + end,
    ):
        with pytest.raises((ValueError, struct.error)):
            packed._copy_rows(bad, 2)


def test_copy_and_select_share_readonly_snapshot_and_positions(postgres_store):
    rid = postgres_store.create_run("0", "test", 0, [], "binary").info.run_id
    keys = [f"réseau/{i}" for i in range(19)]
    existing = [k for k in keys if k not in (keys[1], keys[8], keys[-1])]
    metrics = [Metric(k, (i + 1) / 3, 100 + i, -i) for i, k in enumerate(existing)]
    postgres_store.log_batch(rid, metrics, [], [])
    expected = {(rid, m.key): [(m.step, m.timestamp, m.value, False)] for m in metrics}
    original = packed._binary

    def checked(conn, args, statement):
        assert conn.exec_driver_sql("SHOW transaction_read_only").scalar() == "on"
        assert conn.exec_driver_sql("SHOW transaction_isolation").scalar() == "repeatable read"
        assert len(args["ids"]) <= 8
        assert statement is packed._SERIES
        return original(conn, args, statement)

    with patch.object(packed, "_binary", side_effect=checked) as binary:
        assert history.series(postgres_store, [rid], keys, 256) == expected
        assert binary.call_count == 3

    def unimplemented(conn, args, statement):
        # Even if the proxy rejects COPY and invalidates the savepoint,
        # ordinary reads must be able to finish in the outer transaction.
        with pytest.raises(sa.exc.DataError, match="division by zero"):
            conn.exec_driver_sql("SELECT 1 / 0")
        raise NotImplementedError

    with patch.object(packed, "_binary", side_effect=unimplemented) as binary:
        assert history.series(postgres_store, [rid], keys, 256) == expected
        assert binary.call_count == 1


def test_raw_page_preserves_every_timestamp_tie_and_byte(postgres_store, monkeypatch):
    rid = postgres_store.create_run("0", "test", 0, [], "raw").info.run_id
    key = "réseau/validation"
    rows = [
        (2**60, 2**61, 1e-310, False),
        (2**60, 2**61, -0.5, False),
        (2**60, 2**61, 0.0, False),
        (2**60, 2**61, 0.0, True),
        (0, 2**61 + 2, 1.7976931348623157e308, False),
        (-1, 2**61, 1 / 3, False),
        (44, 13, -2.0, False),
    ]
    postgres_store.log_batch(
        rid,
        [Metric(key, float("nan") if nan else val, ts, st) for st, ts, val, nan in rows],
        [],
        [],
    )
    original = _wire(sorted(rows, key=lambda p: (p[1], p[0], p[2], p[3])))
    with patch.object(packed, "_binary", wraps=packed._binary) as binary:
        assert _wire(history.raw_page(postgres_store, rid, key)) == original
        token = None
        actual = []
        while True:
            page = history.raw_page(postgres_store, rid, key, 2, token)
            actual.extend(page)
            if not (token := page.token):
                break
        assert _wire(actual) == original
        assert history.raw_page(postgres_store, rid, "absent") == []
        assert binary.call_count == 6
        assert all(call.args[2] is packed._RAW_PAGE for call in binary.call_args_list)

    with patch.object(packed, "_binary", side_effect=NotImplementedError):
        assert _wire(history.raw_page(postgres_store, rid, key)) == original

    # An unbounded request beyond the memory cap must keep every row.
    monkeypatch.setattr(packed, "MAX_POINTS", 4)
    assert _wire(history.raw_page(postgres_store, rid, key)) == original
    assert _wire(history.raw_page(postgres_store, rid, key, 10)) == original


def test_immutable_records_columns_and_slice_boundaries():
    points = [
        (-(2**63), 2**63 - 1, -0.0, False),
        (0, 0, 0.0, True),
        (2**53 + 1, -(2**63), 1.5e-310, False),
        (2**63 - 1, 200, -1.78e308, False),
    ]
    raw = bytearray(_wire(points))
    block = records.Records(raw)
    raw[:] = b"\0" * len(raw)
    assert block.raw == _wire(points)
    assert _wire(zip(*block.columns(), strict=True)) == _wire(points)
    assert _wire(block[::-1]) == _wire(points[::-1])
    for start in range(-6, 6):
        for stop in range(-6, 6):
            assert block[start:stop].raw == _wire(points[start:stop])
        if -len(points) <= start < len(points):
            assert _wire([block[start]]) == _wire([points[start]])
        else:
            with pytest.raises(IndexError, match=str(start)):
                _ = block[start]
    with pytest.raises(ValueError, match="Incomplete"):
        records.Records(b"x")


def test_arrow_records_preserve_chunk_boundaries_and_original_bits():
    import pyarrow as pa

    from mlflow.store.tracking.fast.parquet import RAW

    points = [
        (-(2**63), 2**63 - 1, -0.0, False),
        (0, 0, 0.0, True),
        (2**53 + 1, -(2**63), 1.5e-310, False),
        (2**63 - 1, 200, -1.78e308, False),
    ]

    def table(keys):
        return pa.Table.from_arrays([keys, *zip(*points, strict=True)], schema=RAW)

    source = table(["a", "a", "β", "β"])
    rows = records.from_arrow(pa.concat_tables([source.slice(0, 1), source.slice(1)]))
    assert rows["a"].raw == _wire(points[:2])
    assert rows["β"].raw == _wire(points[2:])
    assert records.from_arrow(source.slice(0, 0)) == {}
    with pytest.raises(ValueError, match="key order"):
        records.from_arrow(table(["a", "b", "a", "c"]))
    with pytest.raises(ValueError, match="null"):
        records.from_arrow(table(["a", "a", None, "b"]))
