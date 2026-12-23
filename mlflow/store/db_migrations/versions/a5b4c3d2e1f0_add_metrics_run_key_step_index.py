"""add composite index on metrics (run_uuid, key, step)

Create Date: 2026-03-10 20:46:00.000000

"""

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision = "a5b4c3d2e1f0"
down_revision = "c3d6457b6d8a"
branch_labels = None
depends_on = None


def upgrade():
    # Add composite index to speed up metric history queries that filter by
    # run_uuid and key, and order by step. See https://github.com/mlflow/mlflow/issues/12813
    # A large PostgreSQL installation can prebuild this index concurrently,
    # outside the Alembic transaction, using dev/fast_mlflow/online.sql.
    if op.get_bind().dialect.name == "postgresql" and not op.get_context().as_sql:
        valid = op.get_bind().scalar(
            sa.text("""
            SELECT i.indisvalid AND i.indisready AND i.indpred IS NULL
                AND i.indnkeyatts = 3 AND am.amname = 'btree'
                AND NOT i.indisunique AND NOT i.indisexclusion AND i.indexprs IS NULL
                AND i.indoption[0] = 0 AND i.indoption[1] = 0 AND i.indoption[2] = 0
                AND (i.indnatts = 3 OR (i.indnatts = 6
                    AND pg_get_indexdef(i.indexrelid, 4, true) = 'value'
                    AND pg_get_indexdef(i.indexrelid, 5, true) IN ('"timestamp"', 'timestamp')
                    AND pg_get_indexdef(i.indexrelid, 6, true) = 'is_nan'))
                AND pg_get_indexdef(i.indexrelid, 1, true) = 'run_uuid'
                AND pg_get_indexdef(i.indexrelid, 2, true) = 'key'
                AND pg_get_indexdef(i.indexrelid, 3, true) = 'step'
            FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
            JOIN pg_am am ON am.oid = c.relam
            WHERE i.indexrelid = to_regclass('index_metrics_run_uuid_key_step')
            AND i.indrelid = 'metrics'::regclass
        """)
        )
        if valid is False:
            raise RuntimeError("Repair index_metrics_run_uuid_key_step before continuing.")
        if valid:
            return
    op.create_index("index_metrics_run_uuid_key_step", "metrics", ["run_uuid", "key", "step"])


def downgrade():
    op.drop_index("index_metrics_run_uuid_key_step", table_name="metrics")
