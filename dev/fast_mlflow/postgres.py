"""An ephemeral private database shared by the Fast MLflow tests and benchmark.

Deliberately takes no tracking URI, database URI, hostname or port from the caller.
"""

import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import patch

_ACTIVE_DATABASES: ContextVar[tuple[str, ...]] = ContextVar("test_databases", default=())


def require_fixture(uri: str) -> None:
    """Reject arbitrary URIs, including copied, expired or modified socket URLs."""
    if uri not in _ACTIVE_DATABASES.get() or any(k.startswith("PG") for k in os.environ):
        raise ValueError("This harness requires its own live temporary database.")


@contextmanager
def local_postgres() -> Iterator[str]:
    initdb = shutil.which("initdb")
    pg_ctl = shutil.which("pg_ctl")
    if initdb is None or pg_ctl is None:
        raise RuntimeError("Put PostgreSQL 16 initdb and pg_ctl on PATH.")
    with tempfile.TemporaryDirectory(prefix="mlflow-pg-", dir="/tmp") as directory:
        root = Path(directory)
        data = root / "data"
        env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
        subprocess.run(
            [
                initdb,
                "-D",
                data,
                "-U",
                "postgres",
                "--no-locale",
                "-E",
                "UTF8",
                "--auth=trust",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            env=env,
        )
        ctl = [pg_ctl, "-D", str(data), "-w", "-s"]
        subprocess.run(
            [
                *ctl,
                "-l",
                root / "server.log",
                "-o",
                f"-h '' -k {root} -c shared_buffers=256MB -c jit=off",
                "start",
            ],
            check=True,
            env=env,
        )
        try:
            # libpq can prefer PGHOSTADDR (a TCP address) even with an explicit
            # socket host. Keep all inherited PG* settings out of test clients.
            with patch.dict(os.environ, env, clear=True):
                uri = f"postgresql+psycopg2://postgres@/postgres?host={root}&port=5432"
                token = _ACTIVE_DATABASES.set((uri, uri.replace("/postgres?", "/fixture_clone?")))
                try:
                    yield uri
                finally:
                    _ACTIVE_DATABASES.reset(token)
        finally:
            subprocess.run([*ctl, "stop", "-m", "fast"], check=True, env=env)
