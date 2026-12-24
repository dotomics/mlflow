"""Run the real MLflow Flask routes with synthetic stores on a random loopback port."""

import os
import select
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx  # type: ignore[import-not-found]
from werkzeug.serving import WSGIRequestHandler, make_server  # type: ignore[import-not-found]

from mlflow import MlflowClient
from mlflow.server import app, handlers
from mlflow.server.constants import (
    ARTIFACT_ROOT_ENV_VAR,
    ARTIFACTS_DESTINATION_ENV_VAR,
    BACKEND_STORE_URI_ENV_VAR,
    REGISTRY_STORE_URI_ENV_VAR,
    SERVE_ARTIFACTS_ENV_VAR,
)
from mlflow.store.model_registry.sqlalchemy_store import SqlAlchemyStore as Registry
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

from .postgres import require_fixture  # noqa: TID252


class _QuietHandler(WSGIRequestHandler):  # type: ignore[misc]
    def log_request(self, *args: object, **kwargs: object) -> None:
        pass


@contextmanager
def serve(store: SqlAlchemyStore, directory: Path) -> Iterator[str]:
    require_fixture(store.db_uri)
    registry = Registry(store.db_uri)  # type: ignore[no-untyped-call]
    env = {
        BACKEND_STORE_URI_ENV_VAR: store.db_uri,
        REGISTRY_STORE_URI_ENV_VAR: store.db_uri,
        ARTIFACT_ROOT_ENV_VAR: "mlflow-artifacts:/",
        ARTIFACTS_DESTINATION_ENV_VAR: directory.as_uri(),
        SERVE_ARTIFACTS_ENV_VAR: "true",
        "MLFLOW_DISABLE_TELEMETRY": "true",
        "MLFLOW_MODEL_CATALOG_URI": "",
        "MLFLOW_TRACKING_URI": store.db_uri,
    }
    with (
        patch.dict(os.environ, env),
        patch.object(handlers, "_tracking_store", store),
        patch.object(handlers, "_model_registry_store", registry),
        patch.object(handlers, "_artifact_repo", None),
        make_server("127.0.0.1", 0, app, threaded=True, request_handler=_QuietHandler) as server,
    ):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()
            if close := getattr(handlers._artifact_repo, "close", None):
                close()
            registry.engine.dispose()


@contextmanager
def legacy_server(python: str, uri: str, work: Path) -> Iterator[str]:
    """Launch the real 3.1.0 server on an isolated fixture before any upgrade."""
    require_fixture(uri)
    work.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(
        [
            python,
            "-I",
            "-c",
            """
import logging
import os
import sys
import threading
from pathlib import Path
import mlflow
from mlflow import server
from werkzeug.serving import make_server

assert mlflow.__version__ == "3.1.0"
uri = os.environ["MLFLOW_TRACKING_URI"]
assert "host=/tmp/mlflow-pg-" in uri
os.environ[server.BACKEND_STORE_URI_ENV_VAR] = uri
os.environ[server.REGISTRY_STORE_URI_ENV_VAR] = uri
os.environ[server.ARTIFACT_ROOT_ENV_VAR] = "mlflow-artifacts:/"
os.environ[server.SERVE_ARTIFACTS_ENV_VAR] = "true"
os.environ[server.ARTIFACTS_DESTINATION_ENV_VAR] = Path("proxy").resolve().as_uri()
logging.getLogger("werkzeug").setLevel(logging.WARNING)
with make_server("127.0.0.1", 0, server.app, threaded=True) as http:
    thread = threading.Thread(target=http.serve_forever)
    thread.start()
    try:
        print(http.server_port, flush=True)
        sys.stdin.readline()
    finally:
        http.shutdown()
        thread.join()
""",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        cwd=work,
        env={
            "HOME": str(work),
            "PATH": str(Path(python).parent),
            "TMPDIR": str(work),
            "MLFLOW_TRACKING_URI": uri,
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "DO_NOT_TRACK": "true",
            "AWS_EC2_METADATA_DISABLED": "true",
            "NO_PROXY": "127.0.0.1,localhost",
        },
    ) as proc:
        try:
            assert proc.stdout is not None and select.select([proc.stdout], [], [], 30)[0]
            port = int(proc.stdout.readline())
            yield f"http://127.0.0.1:{port}"
        finally:
            try:
                proc.communicate("\n", timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                raise
            assert proc.returncode == 0


@contextmanager
def installed_server(
    python: str,
    uri: str,
    work: Path,
    sgi: str,
    fast: bool,
    *,
    threads: int = 1,
    mirror: bool = True,
    archive: bool = False,
) -> Iterator[tuple[httpx.Client, MlflowClient]]:
    # Reserve a random loopback port and pass the already-bound descriptor
    # directly to the worker. No port selection race or wildcard bind.
    require_fixture(uri)
    if sgi not in ("gunicorn", "uvicorn") or (threads != 1 and (sgi != "gunicorn" or threads != 8)):
        raise ValueError("This harness requires its own temporary server and database.")
    work.mkdir(parents=True, exist_ok=True)
    env = {
        "HOME": str(work),
        "TMPDIR": str(work),
        "PATH": str(Path(python).parent),
        "NO_PROXY": "127.0.0.1,localhost",
        "DO_NOT_TRACK": "true",
        "AWS_EC2_METADATA_DISABLED": "true",
        "MLFLOW_DISABLE_TELEMETRY": "true",
        "MLFLOW_MODEL_CATALOG_URI": "",
        "MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false",
        "MLFLOW_ENABLE_ASSISTANT_SANDBOX": "false",
        "_MLFLOW_SGI_NAME": sgi,
        "MLFLOW_TRACKING_URI": uri,
        "MLFLOW_FAST_READS": str(fast),
        BACKEND_STORE_URI_ENV_VAR: uri,
        REGISTRY_STORE_URI_ENV_VAR: uri,
        ARTIFACT_ROOT_ENV_VAR: "mlflow-artifacts:/",
        ARTIFACTS_DESTINATION_ENV_VAR: (work / "raw").as_uri(),
        SERVE_ARTIFACTS_ENV_VAR: "true",
    }
    if fast:
        if archive:
            env["MLFLOW_FAST_ARCHIVE_ROOT"] = str(work / "archive")
        if mirror:
            env["MLFLOW_FAST_CAS_ROOT"] = str(work / "cas")
        for key in ("MLFLOW_FAST_BLOOD_MODULE", "MLFLOW_FAST_BLOOD_SHA256"):
            if key in os.environ:
                env[key] = os.environ[key]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        fd = sock.fileno()
        if sgi == "uvicorn":
            args = ["--fd", str(fd), "mlflow.server.fastapi_app:app"]
        else:
            args = ["--bind", f"fd://{fd}", "--workers", "2"]
            if threads > 1:
                args.extend(["--worker-class", "gthread", "--threads", str(threads)])
            args.append("mlflow.server:app")
        with subprocess.Popen(
            [python, "-I", "-m", sgi, *args], env=env, cwd=work, pass_fds=(fd,)
        ) as proc:
            try:
                sock.close()
                with httpx.Client(
                    base_url=url,
                    trust_env=False,
                    timeout=30,
                    headers={"Accept-Encoding": "zstd, gzip"},
                ) as http:
                    deadline = time.monotonic() + 40
                    while proc.poll() is None and time.monotonic() < deadline:
                        try:
                            if http.get("/health", timeout=1).status_code == 200:
                                break
                        except httpx.TransportError:
                            time.sleep(0.1)
                    else:
                        raise RuntimeError(f"{sgi} did not start")
                    yield http, MlflowClient(tracking_uri=url)
            finally:
                proc.terminate()
                proc.wait(timeout=45)
