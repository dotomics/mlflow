\set ON_ERROR_STOP on
-- Run with psql -X in autocommit, after checking space and I/O headroom.
-- The metrics name matches upstream Alembic revision a5b4c3d2e1f0. On a
-- database which already has its three-key index, keep that index as-is.
SET lock_timeout = '2s';
-- Validate both names before spending space on either build.
\ir validate_indexes.sql
CREATE INDEX CONCURRENTLY IF NOT EXISTS index_metrics_run_uuid_key_step
    ON metrics (run_uuid, key, step) INCLUDE (value, "timestamp", is_nan);
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_runs_exp_lifecycle_start
    ON runs (experiment_id, lifecycle_stage, start_time DESC);

-- Require both names to resolve, then recheck validity and definitions.
SELECT 'index_metrics_run_uuid_key_step'::regclass, 'idx_runs_exp_lifecycle_start'::regclass;
\ir validate_indexes.sql
RESET lock_timeout;
