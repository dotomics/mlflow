"""Shared snapshot policy for opt-in tracking reads."""

from mlflow.store.db.db_types import POSTGRES


def begin_read(session, db_type):
    """Keep the page and its related rows consistent across concurrent log batches."""
    if db_type == POSTGRES:
        # Legacy310Reader already opens a read-only repeatable-read transaction
        # before checking the schema version. Never replace an active snapshot.
        if not session.in_transaction():
            session.connection().exec_driver_sql(
                "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
            )
        # Libpq normally returns text. Preserve every bit of float8 even on
        # hosts configured to round it. LOCAL expires before returning to the pool.
        session.connection().exec_driver_sql("SET LOCAL extra_float_digits = 3")
