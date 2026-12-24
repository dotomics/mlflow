import json
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from unittest.mock import patch

import pytest
import sqlalchemy as sa

from mlflow.entities import Metric, RunStatus
from mlflow.exceptions import MlflowException
from mlflow.store.tracking.dbmodels.models import SqlMetric
from mlflow.store.tracking.fast import archive, history
from mlflow.store.tracking.fast.compact import Compactor
from mlflow.store.tracking.fast.sampling import LEVELS
from mlflow.utils.time import get_current_time_millis

_OLD = 1700000000000


def _run(store, status=RunStatus.FINISHED, end_time=_OLD):
    rid = store.create_run("0", "test", _OLD - 1, [], "archive").info.run_id
    if status != RunStatus.RUNNING:
        store.update_run_info(rid, status, end_time, None)
    return rid


def _seed(store, rid):
    points = [Metric("loss", i / 37.0, _OLD - i, i // 2 - 100) for i in range(1201)]
    points.extend([
        Metric("loss", -0.0, _OLD - 4, 5),
        Metric("loss", float("nan"), _OLD - 4, 5),
        Metric("loss", 1.2345678901234567, _OLD - 4, 5),
        Metric("loss", float("inf"), _OLD + 21, 100000),
        Metric("loss", -float("inf"), _OLD + 22, 100001),
        Metric("λ/x", 1e-310, 2**53 + 1, -(2**53 + 1)),
        Metric("system/gpu", 7.0, 100, -1),
    ])
    for start in range(0, len(points), 500):
        store.log_batch(rid, points[start : start + 500], [], [])
    return points


def _bits(metrics):
    return [(m.key, m.step, m.timestamp, struct.pack(">d", m.value)) for m in metrics]


def _snapshot(store, rid):
    pages = []
    tokens = []
    token = None
    while True:
        page = store.get_metric_history(rid, "loss", max_results=167, page_token=token)
        pages.append(_bits(page))
        if not (token := page.token):
            break
        tokens.append(token)
    all_points = _bits(store.get_metric_history(rid, "loss"))
    assert list(chain.from_iterable(pages)) == all_points
    return (
        all_points,
        tokens,
        _bits(store.get_metric_history(rid, "λ/x")),
        _bits(store.get_metric_history(rid, "missing")),
        _bits(store.get_metric_history_bulk([rid], "loss", 2000)),
        _bits(store.get_metric_history_bulk_interval_from_steps(rid, "loss", [-1, 0, 5], 8)),
        *[
            _bits(store.get_metric_history_bulk_interval([rid], "loss", limit, start, end))
            for limit, start, end in [(1, None, None), (120, None, None), (91, -5, 147)]
        ],
        store.get_max_step_for_metric(rid, "loss"),
        store.get_max_step_for_metric(rid, "system/gpu"),
        store.get_max_step_for_metric(rid, "missing"),
        *[history.series(store, [rid], ["loss", "λ/x"], limit) for limit in (*LEVELS, 101)],
        history.series(store, [rid], ["loss"], 1000, (0, 8)),
    )


@pytest.fixture
def job(postgres_store, tmp_path, monkeypatch):
    compactor = Compactor(postgres_store.engine, tmp_path)
    monkeypatch.setenv("MLFLOW_FAST_READS", "true")
    monkeypatch.setenv("MLFLOW_FAST_ARCHIVE_ROOT", str(tmp_path))
    return compactor


def _hot_count(store, rid):
    with store.engine.connect() as conn:
        return conn.scalar(
            sa.select(sa.func.count()).select_from(SqlMetric).where(SqlMetric.run_uuid == rid)
        )


def test_exact_round_trip_and_late_logging(postgres_store, job, monkeypatch):
    store = postgres_store
    rid = _run(store)
    logged = _seed(store, rid)
    with monkeypatch.context() as mp:
        mp.delenv("MLFLOW_FAST_ARCHIVE_ROOT")
        mp.delenv("MLFLOW_FAST_READS")
        baseline = _snapshot(store, rid)
    assert rid in job.candidates(50)
    assert job.export(rid) == len(logged)
    assert rid in job.candidates(50)
    assert _snapshot(store, rid) == baseline
    assert job.verify(rid) == len(logged)
    assert rid not in job.candidates(50)
    assert _hot_count(store, rid) == len(logged)
    with patch.object(archive, "read_series", wraps=archive.read_series) as read:
        assert _snapshot(store, rid) == baseline
        assert read.call_count >= len(LEVELS) + 1
    assert store.get_run(rid).data.metrics["system/gpu"] == 7.0
    # Warm the LRU, resume, replay a PK, and log a previously unseen point.
    store.update_run_info(rid, RunStatus.RUNNING, None, None)
    store.log_batch(rid, [logged[0], Metric("loss", 123, _OLD + 40, 100002)], [], [])
    later = _snapshot(store, rid)
    assert len(later[0]) == len(baseline[0]) + 1
    assert later[0][-1][1] == 100002
    assert history.series(store, [rid], ["loss"], 1000)[rid, "loss"][-1][0] == 100002
    assert _hot_count(store, rid) == len(logged) + 1
    assert _snapshot(store, rid) == later


@pytest.mark.parametrize(
    ("status", "recent"),
    [
        (RunStatus.RUNNING, False),
        (RunStatus.KILLED, False),
        (RunStatus.FAILED, False),
        (RunStatus.FINISHED, True),
    ],
)
def test_excludes_active_unsettled_and_unsuccessful(postgres_store, job, status, recent):
    rid = _run(postgres_store, status, get_current_time_millis() if recent else _OLD)
    postgres_store.log_metric(rid, Metric("m", 1.0, 0, 0))
    assert rid not in job.candidates(100)
    with pytest.raises(MlflowException, match="settled"):
        job.export(rid)
    assert _hot_count(postgres_store, rid) == 1


def test_old_writer_change_without_resume(postgres_store, job):
    rid = _run(postgres_store)
    postgres_store.log_metric(rid, Metric("m", 1, 0, 0))
    job.export(rid)
    postgres_store.log_metric(rid, Metric("m", 2, 1, 1))
    with pytest.raises(MlflowException, match="verification"):
        job.verify(rid)
    job.export(rid)
    job.verify(rid)

    def values():
        return [p[2] for p in history.series(postgres_store, [rid], ["m"], 1000)[rid, "m"]]

    with patch.object(history.packed, "fetch", side_effect=AssertionError):
        assert values() == [1, 2]
    # Same row count, same run metadata and unchanged latest_metrics.
    with job.engine.begin() as conn:
        conn.execute(
            sa
            .update(SqlMetric)
            .where(SqlMetric.run_uuid == rid, SqlMetric.key == "m", SqlMetric.step == 0)
            .values(value=3)
        )
    assert values() == [3, 2]
    postgres_store.log_metric(rid, Metric("m", 4, 2, 2))
    assert values() == [3, 2, 4]
    assert _hot_count(postgres_store, rid) == 3


@pytest.mark.parametrize(
    "filename", ["metrics_raw.parquet", "metrics_lttb.parquet", "current.json"]
)
def test_corrupt_or_missing_files_fall_back(postgres_store, job, filename):
    rid = _run(postgres_store)
    _seed(postgres_store, rid)
    expected = _snapshot(postgres_store, rid)
    job.export(rid)
    job.verify(rid)
    assert _snapshot(postgres_store, rid) == expected
    (path,) = job.root.rglob(filename)
    path.write_bytes(path.read_bytes()[:20])
    assert _snapshot(postgres_store, rid) == expected
    if filename.endswith(".parquet"):
        with pytest.raises(MlflowException, match="SHA-256"):
            job.verify(rid)
    path.unlink()
    assert _snapshot(postgres_store, rid) == expected


def test_read_only_export_and_concurrent_logging(postgres_store, job):
    store = postgres_store
    rid = _run(store)
    active = _run(store, RunStatus.RUNNING)
    rows = _seed(store, rid)
    expected = _snapshot(store, rid)
    with job._reader() as conn:
        assert conn.scalar(sa.text("SHOW transaction_read_only")) == "on"
        assert conn.scalar(sa.text("SHOW transaction_isolation")) == "repeatable read"

    def log():
        for i in range(80):
            store.log_metric(active, Metric("m", i, i, i))

    with ThreadPoolExecutor(1, thread_name_prefix="concurrent-writer") as pool:
        future = pool.submit(log)
        job.export(rid)
        job.verify(rid)
        (current,) = job.root.rglob("current.json")
        generation = json.loads(current.read_bytes())["generation"]
        with patch(
            "mlflow.store.tracking.fast.compact.publish",
            side_effect=InterruptedError("interrupted"),
        ):
            with pytest.raises(InterruptedError, match="interrupted"):
                job.export(rid)
        assert _snapshot(store, rid) == expected
        assert json.loads(current.read_bytes())["generation"] == generation
        job.export(rid)
        store.update_run_info(rid, RunStatus.RUNNING, None, None)
        with pytest.raises(MlflowException, match="settled"):
            job.verify(rid)
        future.result()
    assert _hot_count(store, rid) == len(rows)
    assert [m.value for m in store.get_metric_history(active, "m")] == list(range(80))


def test_reader_sees_consistent_snapshot(postgres_store, job, monkeypatch):
    store = postgres_store
    rid = _run(store)
    _seed(store, rid)
    job.export(rid)
    job.verify(rid)
    before = history.series(store, [rid], ["loss", "new"], 256)
    original = archive.matching_snapshots

    def interleave(*args):
        records = original(*args)
        store.log_batch(rid, [Metric("loss", 100, 9, 100003), Metric("new", 1, 1, 1)], [], [])
        return records

    with monkeypatch.context() as mp:
        mp.setattr(archive, "matching_snapshots", interleave)
        assert history.series(store, [rid], ["loss", "new"], 256) == before
    result = history.series(store, [rid], ["loss", "new"], 256)
    assert result[rid, "loss"][-1][0] == 100003
    assert result[rid, "new"] == [(1, 1, 1, False)]


def test_dedicated_root_only(postgres_store, job):
    rid = _run(postgres_store)
    source = job.root / "current.json"
    source.write_bytes(b"untouched")
    with pytest.raises(MlflowException, match="nonempty"):
        job.export(rid)
    assert list(job.root.iterdir()) == [source]
    assert source.read_bytes() == b"untouched"


def test_snapshot_cache_invalidated_by_late_commit(postgres_store, job):
    rid = _run(postgres_store)
    postgres_store.log_metric(rid, Metric("m", 1, 0, 0))
    job.export(rid)
    job.verify(rid)

    def matches(conn):
        return archive.matching_snapshots(conn, job.root, [rid], ["m"])

    with job.engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
        assert rid in matches(conn)
        conn.rollback()
        assert rid in matches(conn)
        # Keep a write in progress while establishing the next snapshot, then
        # commit it before the reader finishes. New requests must see the edit.
        conn.rollback()
        with job.engine.begin() as writer:
            writer.execute(sa.update(SqlMetric).where(SqlMetric.run_uuid == rid).values(value=2))
            assert rid in matches(conn)
        assert rid in matches(conn)
        conn.rollback()
        assert rid not in matches(conn)
    assert history.series(postgres_store, [rid], ["m"], 1000)[rid, "m"] == [(0, 0, 2.0, False)]


def test_workspace_checked_before_every_pyramid_hit(postgres_store, job, monkeypatch):
    from mlflow.store.tracking.fast.search import run_experiments
    from mlflow.store.tracking.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyStore
    from mlflow.utils.workspace_context import WorkspaceContext

    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "true")
    store = WorkspaceAwareSqlAlchemyStore(postgres_store.db_uri, postgres_store.artifact_root_uri)
    with WorkspaceContext("team-a"):
        exp_id = store.create_experiment("isolated")
        rid = store.create_run(exp_id, "a", _OLD - 1, [], "secret").info.run_id
        store.log_metric(rid, Metric("m", 1, 0, 0))
        store.update_run_info(rid, RunStatus.FINISHED, _OLD, None)
        job.export(rid)
        job.verify(rid)
        assert history.series(store, [rid], ["m"], 1000)[rid, "m"] == [(0, 0, 1, False)]
        assert run_experiments(store, [rid]) == {rid: exp_id}
        monkeypatch.delenv("MLFLOW_FAST_ARCHIVE_ROOT", raising=False)
        assert history.series(store, [rid], ["m"], 1000)[rid, "m"] == [(0, 0, 1, False)]
    with (
        WorkspaceContext("team-b"),
        patch.object(archive, "read_series", side_effect=AssertionError),
    ):
        assert run_experiments(store, [rid]) == {}
        with pytest.raises(MlflowException, match="not found"):
            history.series(store, [rid], ["m"], 1000)
        monkeypatch.setenv("MLFLOW_FAST_ARCHIVE_ROOT", str(job.root))
        with pytest.raises(MlflowException, match="not found"):
            history.series(store, [rid], ["m"], 1000)
        with pytest.raises(MlflowException, match="not found"):
            store.get_metric_history(rid, "m")


def test_pooled_fingerprints_require_same_role_and_visibility_snapshot(postgres_store, job):
    rid = _run(postgres_store)
    postgres_store.log_metric(rid, Metric("m", 1, 0, 0))
    job.export(rid)
    job.verify(rid)
    with job.engine.begin() as writer:
        writer.execute(sa.text("CREATE ROLE limited_user"))
        writer.execute(sa.text("GRANT SELECT ON runs TO limited_user"))
    with (
        job.engine.connect().execution_options(isolation_level="REPEATABLE READ") as primary,
        job.engine.connect().execution_options(isolation_level="REPEATABLE READ") as alternate,
    ):
        assert primary.scalar(sa.text("SELECT pg_backend_pid()")) != alternate.scalar(
            sa.text("SELECT pg_backend_pid()")
        )
        assert rid in archive.matching_snapshots(primary, job.root, [rid], ["m"])
        first = archive._snapshot_key(primary)
        assert first is not None
        assert first == archive._snapshot_key(alternate)
        # Borrow the same pool's digest, but never another role's permission.
        with patch.object(archive, "_FINGERPRINT", sa.text("SELECT 1 / 0")):
            assert rid in archive.matching_snapshots(alternate, job.root, [rid], ["m"])
        alternate.execute(sa.text("SET LOCAL ROLE limited_user"))
        assert archive._snapshot_key(alternate) is None
        with pytest.raises(sa.exc.ProgrammingError, match="permission denied"):
            archive.matching_snapshots(alternate, job.root, [rid], ["m"])
        alternate.rollback()
        with job.engine.begin() as writer:
            writer.execute(sa.update(SqlMetric).where(SqlMetric.run_uuid == rid).values(value=12))
        assert first != archive._snapshot_key(alternate)
        assert rid not in archive.matching_snapshots(alternate, job.root, [rid], ["m"])
        assert rid in archive.matching_snapshots(primary, job.root, [rid], ["m"])


def test_sql_sample_cache_only_reuses_same_settled_snapshot(postgres_store, monkeypatch):
    monkeypatch.delenv("MLFLOW_FAST_ARCHIVE_ROOT", raising=False)
    store = postgres_store
    finished = _run(store)
    live = _run(store, RunStatus.RUNNING)
    for rid in (finished, live):
        store.log_metric(rid, Metric("k", 1, 0, 0))

    def fetch(rid=finished, limit=1000, bounds=None):
        return history.series(store, [rid], ["k"], limit, bounds)[rid, "k"]

    with patch.object(history.packed, "fetch", wraps=history.packed.fetch) as read:
        points = fetch()
        points.clear()  # A caller cannot poison a cached sample.
        assert fetch() == [(0, 0, 1, False)]
        assert read.call_count == 1
        fetch(live)
        fetch(live)
        fetch(limit=256)
        fetch(bounds=[0, 0])
        assert read.call_count == 5
        with store.engine.begin() as writer:
            writer.execute(
                sa.update(SqlMetric).where(SqlMetric.run_uuid == finished).values(value=2)
            )
            assert fetch()[0][2] == 1
        assert fetch()[0][2] == 2
        store.log_metric(finished, Metric("k", 3, 10, 10))
        assert fetch() == [(0, 0, 2, False), (10, 10, 3, False)]
        store.update_run_info(finished, RunStatus.RUNNING, None, None)
        before = read.call_count
        fetch()
        fetch()
        assert read.call_count == before + 2


def test_sql_cache_metadata_failure_is_a_miss(postgres_store, monkeypatch):
    monkeypatch.delenv("MLFLOW_FAST_ARCHIVE_ROOT", raising=False)
    rid = _run(postgres_store)
    postgres_store.log_metric(rid, Metric("k", 1, 0, 0))
    monkeypatch.setattr(archive, "_SNAPSHOT", sa.text("SELECT 1 / 0"))
    assert history.series(postgres_store, [rid], ["k"], 256)[rid, "k"] == [(0, 0, 1, False)]


def test_snapshot_uses_original_bits_even_if_postgres_rounds_text(postgres_store, job):
    from mlflow.store.tracking.fast.parquet import sql_series

    rid = _run(postgres_store)
    original = 1.2345678901234567
    postgres_store.log_metric(rid, Metric("m", original, 0, 0))
    with job._reader() as conn:
        conn.execute(sa.text("SET LOCAL extra_float_digits = -10"))
        text_value = conn.scalar(
            sa.text("SELECT value::text FROM metrics WHERE run_uuid = :rid"), {"rid": rid}
        )
        assert float(text_value) != original
        [(key, [point])] = list(sql_series(conn, rid))
        assert key == "m"
        assert point[2].hex() == original.hex()


@pytest.mark.parametrize("search", [False, True])
def test_run_and_latest_rows_share_one_snapshot(postgres_store, job, search):
    store = postgres_store
    rid = _run(store, RunStatus.RUNNING)
    store.log_metric(rid, Metric("m", 1, 0, 0))
    observed = []

    def fetch():
        if search:
            return store.search_runs(["0"], f"attributes.run_id = '{rid}'", 1)[0]
        return store.get_run(rid)

    def commit_between_queries(conn, cursor, statement, params, context, many):
        if not observed and "FROM latest_metrics" in statement:
            observed.append(True)
            assert conn.exec_driver_sql("SHOW transaction_isolation").scalar() == "repeatable read"
            assert conn.exec_driver_sql("SHOW transaction_read_only").scalar() == "on"
            store.log_batch(rid, [Metric("m", 2, 1, 1), Metric("new", 3, 0, 0)], [], [])

    sa.event.listen(store.engine, "before_cursor_execute", commit_between_queries)
    try:
        assert fetch().data.metrics == {"m": 1}
        assert observed
    finally:
        sa.event.remove(store.engine, "before_cursor_execute", commit_between_queries)
    assert fetch().data.metrics == {"m": 2, "new": 3}
    store.log_metric(rid, Metric("m", 4, 2, 2))
    assert fetch().data.metrics["m"] == 4


def test_pg_read_precision_is_transaction_local(postgres_store, monkeypatch):
    store = postgres_store
    rid = _run(store)
    original = 1.2345678901234567
    store.log_metric(rid, Metric("m", original, 0, 0))

    def round_text(conn):
        conn.exec_driver_sql("SET LOCAL extra_float_digits = -10")

    sa.event.listen(store.engine, "begin", round_text)
    try:
        monkeypatch.setenv("MLFLOW_FAST_READS", "false")
        assert store.get_run(rid).data.metrics["m"] != original
        monkeypatch.setenv("MLFLOW_FAST_READS", "true")
        assert store.get_run(rid).data.metrics["m"].hex() == original.hex()
        assert store.get_metric_history(rid, "m")[0].value.hex() == original.hex()
        assert store.get_metric_history_bulk([rid], "m", 5)[0].value.hex() == original.hex()
        assert (
            store.get_metric_history_bulk_interval_from_steps(rid, "m", [0], 5)[0].value.hex()
            == original.hex()
        )
        zoom = history.series(store, [rid], ["m"], 1000, (0, 1), detail_offset=0)
        assert zoom[rid, "m"][0][2].hex() == original.hex()
        monkeypatch.setenv("MLFLOW_FAST_READS", "false")
        assert store.get_metric_history(rid, "m")[0].value != original
    finally:
        sa.event.remove(store.engine, "begin", round_text)
    with store.engine.connect() as conn:
        assert conn.exec_driver_sql("SHOW extra_float_digits").scalar() == "1"
        assert conn.exec_driver_sql("SHOW transaction_read_only").scalar() == "off"


def test_raw_archive_history_orders_pages_and_validates_actual_decoded_values(
    postgres_store, job, monkeypatch
):
    store = postgres_store
    ids = [_run(store), _run(store)]
    for rid in ids:
        _seed(store, rid)
        job.export(rid)
        job.verify(rid)

    def read():
        page = store.get_metric_history(ids[0], "loss", max_results=37)
        second = store.get_metric_history(ids[0], "loss", max_results=37, page_token=page.token)
        return (
            _bits(page),
            page.token,
            _bits(second),
            _bits(store.get_metric_history(ids[0], "loss")),
            _bits(store.get_metric_history_bulk(ids[::-1] + ids, "loss", 1700)),
        )

    with monkeypatch.context() as mp:
        mp.delenv("MLFLOW_FAST_ARCHIVE_ROOT")
        expected = read()
    with patch.object(archive, "read_series", wraps=archive.read_series) as parquet:
        assert read() == expected
        assert parquet.call_count == 5

    original = archive.read_series

    def corrupt(*args, **kwargs):
        series = original(*args, **kwargs)
        series["loss"][0] = (1, 2, 3.0, False)
        return series

    # A bad decode with correct file metadata must fall back to SQL.
    with patch.object(archive, "read_series", side_effect=corrupt) as parquet:
        assert read() == expected
        assert parquet.called
    # Mix a late write and a still valid archive. Preserve the global limit
    # and run, timestamp, step, value, NaN ordering on SQL fallback.
    store.log_metric(ids[0], Metric("loss", 1.0, 0, 0))
    with monkeypatch.context() as mp:
        mp.delenv("MLFLOW_FAST_ARCHIVE_ROOT")
        updated = read()
    assert updated != expected
    assert read() == updated


def test_caller_cannot_mutate_cached_pyramid(postgres_store, job):
    rid = _run(postgres_store)
    _seed(postgres_store, rid)
    job.export(rid)
    job.verify(rid)

    def fetch():
        return history.series(postgres_store, [rid], ["loss"], 256)[rid, "loss"]

    points = fetch()
    expected = points.copy()
    points.clear()
    assert fetch() == expected


def test_snapshot_reader_without_pyarrow_falls_back_to_original_rows(
    postgres_store, job, monkeypatch
):
    rid = _run(postgres_store)
    _seed(postgres_store, rid)
    expected = _snapshot(postgres_store, rid)
    job.export(rid)
    job.verify(rid)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    assert _snapshot(postgres_store, rid) == expected


def test_step_order_shortcut_rechecks_ties_and_rejects_replaced_points(postgres_store, job):
    rid = _run(postgres_store)
    keys = [f"metric-{i}" for i in range(6)]
    for key in keys:
        postgres_store.log_batch(
            rid,
            [Metric(key, value, timestamp, 0) for value, timestamp in [(3, 5), (1, 4), (2, 4)]],
            [],
            [],
        )
    job.export(rid)
    job.verify(rid)

    # Model an index that returns equal steps in another physical order.
    # Require the actual archival statement to resolve every mismatched pair.
    original = archive._values
    retries = []

    def mismatch(conn, pairs, digest, canonical, ends):
        if digest and not canonical:
            for pair in pairs:
                yield pair, bytes(32)
        else:
            if digest:
                retries.append(set(pairs))
            yield from original(conn, pairs, digest, canonical, ends)

    with patch.object(archive, "_values", mismatch):
        with job.engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
            matches = archive.matching_snapshots(conn, job.root, [rid], keys)
            assert set(matches[rid][2]) == set(keys)
        with job.engine.begin() as writer:
            writer.execute(
                sa
                .update(SqlMetric)
                .where(SqlMetric.run_uuid == rid, SqlMetric.key == keys[0], SqlMetric.value == 1)
                .values(value=-9)
            )
        blocks = history.series(postgres_store, [rid], keys, 1000, binary=True)
        for key in keys:
            low = -9 if key == keys[0] else 1
            assert list(blocks[rid, key]) == [
                (0, 4, low, False),
                (0, 4, 2, False),
                (0, 5, 3, False),
            ]
        assert retries == [{(rid, key) for key in keys}] * 2


@pytest.mark.parametrize("row_group_size", [1, 32768])
def test_small_and_split_pyramids_match_bit_for_bit(tmp_path, row_group_size):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from mlflow.store.tracking.fast.parquet import PYRAMID

    rows = [
        ("other", 0, 0, 1.0, False, 0),
        ("single", -1, 12, -0.0, False, 0),
        ("β", 80, 31, 0.125, False, 256),
        ("β", 2**53 + 1, -(2**63), 1.5e-310, False, 1000),
        ("β", 2**63 - 1, 123, 0.0, True, 1000),
        ("β", 32, 0, 1.0, False, -1000),
    ]
    table = pa.Table.from_arrays(list(zip(*rows, strict=True)), schema=PYRAMID)
    path = tmp_path / "pyramid.parquet"
    pq.write_table(table, path, row_group_size=row_group_size, write_page_checksum=True)
    for level in (256, 1000, -1000, 1024):
        blocks = archive._read(path, ["single", "β", "missing"], level, None)
        expected = {}
        for key, step, timestamp, value, missing, size in rows:
            if key != "other" and size in (0, level):
                expected.setdefault(key, b"")
                expected[key] += struct.pack(">qqd?", step, timestamp, value, missing)
        assert {k: block.raw for k, block in blocks.items()} == expected
    bounded = archive._read(path, ["single", "β"], 1000, (0, 2**53 + 1))
    assert set(bounded) == {"β"}
    assert bounded["β"].raw == struct.pack(">qqd?", *rows[3][1:-1])
