\set ON_ERROR_STOP on
BEGIN READ ONLY;
SELECT name, setting, unit, context, pending_restart
  FROM pg_settings WHERE name IN ('jit', 'shared_buffers', 'effective_cache_size', 'work_mem');
SELECT relname, n_live_tup, n_dead_tup, seq_scan, idx_scan,
       pg_size_pretty(pg_total_relation_size(relid)) AS total_bytes
  FROM pg_stat_user_tables
 WHERE relname IN ('metrics', 'latest_metrics', 'runs', 'metrics_subsample_trash', 'baseline_trash');
SELECT indexrelid::regclass, indisvalid, indisready, pg_get_indexdef(indexrelid)
  FROM pg_index WHERE indrelid IN ('metrics'::regclass, 'runs'::regclass);
SELECT * FROM pg_stat_progress_create_index;
COMMIT;
