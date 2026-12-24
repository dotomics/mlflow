-- IF NOT EXISTS also skips invalid remnants of interrupted builds.
DO $check$
DECLARE
    spec record;
BEGIN
    FOR spec IN SELECT * FROM (VALUES
        ('metrics', 'index_metrics_run_uuid_key_step',
         ARRAY['run_uuid', 'key', 'step'], ARRAY['value', 'timestamp', 'is_nan'], 0),
        ('runs', 'idx_runs_exp_lifecycle_start',
         ARRAY['experiment_id', 'lifecycle_stage', 'start_time'], ARRAY[]::text[], 3)
    ) AS expected(tbl, idx, cols, payload, last_options)
    LOOP
        -- Check both table layouts up front. Partitioned tables need a different
        -- build procedure. Refuse them before either concurrent build starts.
        IF NOT EXISTS (
            SELECT FROM pg_class t
            WHERE t.oid = to_regclass(spec.tbl) AND t.relkind = 'r'
              AND t.relpersistence = 'p' AND NOT t.relispartition AND NOT t.relhassubclass
              AND (spec.cols || spec.payload) <@ ARRAY(
                  SELECT attname::text FROM pg_attribute
                  WHERE attrelid = t.oid AND attnum > 0 AND NOT attisdropped
              )
        ) THEN
            RAISE EXCEPTION 'Missing or unexpected tracking table %.', spec.tbl;
        END IF;
        IF to_regclass(spec.idx) IS NOT NULL AND NOT EXISTS (
            SELECT FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
                JOIN pg_am am ON am.oid = c.relam
            WHERE i.indexrelid = to_regclass(spec.idx) AND i.indrelid = to_regclass(spec.tbl)
              AND am.amname = 'btree' AND i.indisvalid AND i.indisready AND i.indpred IS NULL
              AND NOT i.indisunique AND NOT i.indisexclusion
              AND i.indnkeyatts = 3 AND i.indexprs IS NULL
              AND i.indoption[0] = 0 AND i.indoption[1] = 0
              -- B-tree flags for default ASC and DESC NULLS FIRST respectively.
              AND i.indoption[2] = spec.last_options
              AND ARRAY(
                  SELECT attname::text FROM unnest(i.indkey) WITH ORDINALITY AS k(num, n)
                  JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.num
                  WHERE n <= 3 ORDER BY n
              ) = spec.cols
              AND (i.indnatts = 3 OR ARRAY(
                  SELECT attname::text FROM unnest(i.indkey) WITH ORDINALITY AS k(num, n)
                  JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.num
                  WHERE n > 3 ORDER BY n
              ) = spec.payload)
        ) THEN
            RAISE EXCEPTION 'Invalid or unexpected index %. Inspect pg_index before retrying.', spec.idx;
        END IF;
    END LOOP;
END $check$;
