import asyncio
import hashlib
import io
import json
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mlflow.exceptions import MlflowException
from mlflow.server import ARTIFACTS_DESTINATION_ENV_VAR, SERVE_ARTIFACTS_ENV_VAR, app, handlers
from mlflow.server.artifact_router import artifact_router
from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository
from mlflow.store.artifact.local_artifact_repo import LocalArtifactRepository

pytest.importorskip("zstandard")
from mlflow.store.artifact.cas_artifact_repo import CasArtifactRepository
from mlflow.store.artifact.cas_snapshot import snapshot


@pytest.fixture
def repo(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    store = CasArtifactRepository(raw.as_uri(), tmp_path / "cas")
    yield store
    store.close()


def _read(repo, path, output):
    output.mkdir(exist_ok=True)
    return Path(repo.download_artifacts(path, str(output))).read_bytes()


def test_mirror_preserves_names_below_aliased_root(tmp_path):
    actual = tmp_path / "actual"
    (actual / "raw").mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(actual, target_is_directory=True)
    store = CasArtifactRepository((alias / "raw").as_uri(), tmp_path / "cas")
    try:
        store.log_artifact_from_stream(io.BytesIO(b"complete"), "file", "run")
        store.drain()
        assert (actual / "raw" / "run" / "file").read_bytes() == b"complete"
        assert list(snapshot(store, "verify")) == ["run/file"]
        assert b"".join(store.snapshot_chunks("run/file")) == b"complete"
    finally:
        store.close()


def test_mixed_tree_byte_parity_and_delete(repo, tmp_path):
    data = os.urandom(2**19) + bytes(3 * 2**20)
    (repo.raw / "legacy").mkdir()
    (repo.raw / "legacy" / "data.cas.json").write_bytes(data)
    for name in ("data", "data.cas.json", "λ x.npy"):
        repo.log_artifact_from_stream(io.BytesIO(data), name, "new")
    repo.log_artifact_from_stream(io.BytesIO(b""), "empty", "legacy")
    repo.drain()
    assert len(list(repo.root.rglob("*.zst"))) == 2
    assert repo.get_local_path("legacy/data.cas.json") == str(repo.raw / "legacy/data.cas.json")
    assert Path(repo.get_local_path("new/data")).read_bytes() == data
    assert b"".join(repo.snapshot_chunks("new/data")) == data
    assert [i.path for i in repo.list_artifacts()] == ["legacy", "new"]
    assert [(i.path, i.file_size) for i in repo.list_artifacts("legacy")] == [
        ("legacy/data.cas.json", len(data)),
        ("legacy/empty", 0),
    ]
    assert [i.file_size for i in repo.list_artifacts("new")] == [len(data)] * 3
    output = tmp_path / "output"
    output.mkdir()
    repo.download_artifacts("", str(output))
    for file in ("legacy/data.cas.json", "new/data", "new/data.cas.json", "new/λ x.npy"):
        assert (output / file).read_bytes() == data
    assert (output / "legacy/empty").read_bytes() == b""
    repo.delete_artifacts("new/data")
    assert _read(repo, "new/data.cas.json", output) == data
    repo.delete_artifacts("new")
    assert [i.path for i in repo.list_artifacts()] == ["legacy"]
    repo.log_artifact_from_stream(io.BytesIO(b"overwrite"), "data.cas.json", "legacy")
    assert _read(repo, "legacy/data.cas.json", output) == b"overwrite"


def test_concurrent_uploads_and_interrupted_overwrite(repo, tmp_path):
    data = (b"payload" * 30000) + os.urandom(128)

    def upload(i):
        repo.log_artifact_from_stream(io.BytesIO(data), "a", f"runs/{i % 5}")

    with ThreadPoolExecutor(8, thread_name_prefix="upload") as pool:
        list(pool.map(upload, range(40)))
    repo.drain()
    assert len(list(repo.root.rglob("*.zst"))) == 1
    assert len(repo.list_artifacts("runs")) == 5

    class BrokenStream:
        def read(self, size):
            raise OSError("disconnected")

    with pytest.raises(OSError, match="disconnected"):
        repo.log_artifact_from_stream(BrokenStream(), "a", "runs/0")
    assert _read(repo, "runs/0/a", tmp_path) == data
    assert not list(repo.root.rglob(".artifact.uploading.*"))


def test_async_disconnect(repo, tmp_path):
    async def stream(interrupt):
        yield b"123"
        if interrupt:
            raise asyncio.CancelledError("cancelled")
        yield b"456"

    asyncio.run(repo.log_artifact_from_async_stream(stream(False), "item", "a"))
    with pytest.raises(asyncio.CancelledError, match="cancelled"):
        asyncio.run(repo.log_artifact_from_async_stream(stream(True), "item", "a"))
    assert _read(repo, "a/item", tmp_path) == b"123456"


def test_backfill_and_rollback(repo, tmp_path):
    files = {"first/x": b"same", "second/x": b"same", "third": os.urandom(2**17)}
    for name, data in files.items():
        path = repo.raw / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    assert set(snapshot(repo, "plan")) == files.keys()
    assert not repo.root.exists()
    before = {name: (repo.raw / name).stat() for name in files}
    for op in ("export", "export", "verify"):
        assert set(snapshot(repo, op)) == files.keys()
    assert len(list(repo.root.rglob("*.zst"))) == 2
    for name, data in files.items():
        current = (repo.raw / name).stat()
        assert current.st_ino == before[name].st_ino
        assert current.st_mtime_ns == before[name].st_mtime_ns
        assert _read(repo, name, tmp_path / "verify") == data
    new_tree = tmp_path / "expanded"
    assert set(snapshot(repo, "expand", new_tree)) == files.keys()
    old = LocalArtifactRepository(new_tree.as_uri())
    for name, data in files.items():
        assert _read(old, name, tmp_path / "roundtrip") == data
        assert (repo.raw / name).read_bytes() == data
    for destination in (new_tree, repo.raw, repo.raw / "subdir", repo.root / "subdir"):
        with pytest.raises(MlflowException, match="new directory"):
            list(snapshot(repo, "expand", destination))


def test_integrity_errors_do_not_publish_or_damage_existing_files(repo, tmp_path):
    repo.log_artifact_from_stream(io.BytesIO(b"ok"), "a")
    repo.drain()
    next(repo.root.rglob("*.zst")).write_bytes(b"corrupt")
    with pytest.raises(MlflowException, match="CAS"):
        list(snapshot(repo, "verify"))
    assert _read(repo, "a", tmp_path) == b"ok"
    repo.log_artifact_from_stream(io.BytesIO(b"ok"), "b")
    repo.drain()
    assert _read(repo, "b", tmp_path) == b"ok"
    assert not (repo.refs / "b").exists()
    with pytest.raises(MlflowException, match="CAS"):
        list(snapshot(repo, "expand", tmp_path / "out"))
    assert not (tmp_path / "out/a").exists()
    assert (repo.raw / "a").read_bytes() == b"ok"
    assert (repo.refs / "a").exists()


def test_unavailable_mirror_and_old_writer_are_transparent(repo, monkeypatch, tmp_path):
    with monkeypatch.context() as mp:

        def fail(*args):
            raise OSError("no space")

        mp.setattr(repo._pool, "submit", fail)
        repo.log_artifact_from_stream(io.BytesIO(b"one"), "a")
    old = LocalArtifactRepository(repo.raw.as_uri())
    assert _read(old, "a", tmp_path) == b"one"
    repo.log_artifact_from_stream(io.BytesIO(b"two"), "a")
    repo.drain()
    old.log_artifact_from_stream(io.BytesIO(b"three"), "a")
    assert _read(repo, "a", tmp_path) == b"three"
    with pytest.raises(MlflowException, match="changed"):
        list(snapshot(repo, "verify"))
    old.delete_artifacts("a")
    assert not repo.list_artifacts()
    with pytest.raises(MlflowException, match="No such artifact"):
        repo.get_local_path("a")


def test_private_storage_and_path_validation(repo, tmp_path):
    with pytest.raises(MlflowException, match="separate"):
        CasArtifactRepository(repo.raw.as_uri(), repo.raw / "cas")
    (repo.raw / "outside").symlink_to(tmp_path)
    for path in ("../outside", "/absolute", "%2e%2e/test", "outside/file"):
        with pytest.raises(MlflowException, match="(?i)path|directory|traversal"):
            repo.get_local_path(path)
        with pytest.raises(MlflowException, match="(?i)path|directory|traversal"):
            repo.delete_artifacts(path)
    body = json.dumps({
        "format": "sha256-zstd-v1",
        "sha256": hashlib.sha256(b"a").hexdigest(),
        "size": 1,
    }).encode()
    repo.log_artifact_from_stream(io.BytesIO(body), "x.cas.json")
    assert _read(repo, "x.cas.json", tmp_path) == body
    assert (repo.raw / "outside").is_symlink()


@pytest.mark.parametrize("asgi", [True, False])
def test_proxy_uses_cas_only_on_server(repo, monkeypatch, asgi):
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, repo.raw.as_uri())
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv("MLFLOW_FAST_CAS_ROOT", str(repo.root))
    monkeypatch.setattr(handlers, "_artifact_repo", None)
    assert type(get_artifact_repository(repo.raw.as_uri())) is LocalArtifactRepository
    url = "/api/2.0/mlflow-artifacts/artifacts"
    data = os.urandom(35000)
    (repo.raw / "original").write_bytes(data)

    if asgi:
        api = FastAPI()
        api.include_router(artifact_router)
        client = TestClient(api)
    else:
        client = app.test_client()
    with client:
        for path in ("3/a/artifacts/arr.npy", "3/b/artifacts/arr.npy"):
            put = client.put(f"{url}/{path}", **({"content": data} if asgi else {"data": data}))
            assert put.status_code == 200
            assert (repo.raw / path).read_bytes() == data
            handlers._artifact_repo.drain()
            assert (repo.refs / path).is_file()
            response = client.get(f"{url}/{path}")
            assert response.status_code == 200
            assert (response.content if asgi else response.data) == data
            partial = client.get(f"{url}/{path}", headers={"Range": "bytes=10-20"})
            assert partial.status_code == 206
            assert (partial.content if asgi else partial.data) == data[10:21]
        legacy = client.get(f"{url}/original")
        assert (legacy.content if asgi else legacy.data) == data
        assert len(list(repo.root.rglob("*.zst"))) == 1
        if not asgi:
            response = client.get(url + "?path=3/a/artifacts")
            assert response.json["files"] == [
                {"path": "arr.npy", "is_dir": False, "file_size": len(data)}
            ]
        handlers._artifact_repo.close()


def test_verify_requires_same_set_of_files_and_private_directory(repo, tmp_path):
    path = repo.raw / "item"
    path.write_bytes(b"old")
    repo.root.mkdir(mode=0o755)
    repo.root.chmod(0o755)
    if os.name == "posix":
        with pytest.raises(MlflowException, match="0700"):
            list(snapshot(repo, "export"))
    repo.root.chmod(0o700)
    assert list(snapshot(repo, "export")) == ["item"]
    assert list(snapshot(repo, "verify")) == ["item"]
    path.unlink()
    with pytest.raises(MlflowException, match="different paths"):
        list(snapshot(repo, "verify"))
    assert repo.list_artifacts() == []
    path.symlink_to(tmp_path / "external")
    with pytest.raises(MlflowException, match="regular files"):
        list(snapshot(repo, "plan"))
    path.unlink()
    path.symlink_to(tmp_path)
    with pytest.raises(MlflowException, match="symbolic link"):
        list(snapshot(repo, "plan"))


def test_saturated_mirror_cannot_block_logging(repo, monkeypatch):
    # Simulate unavailable mirror I/O until every normal upload has finished.
    entered = threading.Event()
    release = threading.Event()
    copied = []

    def delayed(name):
        entered.set()
        if release.wait(timeout=10):
            copied.append(name)

    monkeypatch.setattr(repo, "snapshot_file", delayed)
    data = bytes(range(256))
    try:
        for i in range(40):
            repo.log_artifact_from_stream(io.BytesIO(data), str(i))
        assert entered.wait(timeout=5)
        assert not copied
        assert len(repo.list_artifacts()) == 40
        for i in range(40):
            assert (repo.raw / str(i)).read_bytes() == data
    finally:
        release.set()
    repo.drain()
    assert copied == [str(i) for i in range(32)]
    repo.log_artifact_from_stream(io.BytesIO(data), "resumed")
    repo.drain()
    assert copied[-1] == "resumed"


def test_low_space_skips_only_the_private_copy(repo, monkeypatch):
    no_space = shutil.disk_usage(repo.raw)._replace(free=0)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: no_space)
    repo.log_artifact_from_stream(io.BytesIO(b"payload"), "file")
    repo.drain()
    assert (repo.raw / "file").read_bytes() == b"payload"
    assert not repo.refs.exists()
    assert not list(repo.root.rglob("*.zst"))


def test_missing_cas_dependency_keeps_the_ordinary_upload_path(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, raw.as_uri())
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv("MLFLOW_FAST_CAS_ROOT", str(tmp_path / "cas"))
    monkeypatch.setattr(handlers, "_artifact_repo", None)
    monkeypatch.delitem(sys.modules, "mlflow.store.artifact.cas_artifact_repo")
    monkeypatch.setitem(sys.modules, "zstandard", None)
    repo = handlers._get_artifact_repo_mlflow_artifacts()
    assert type(repo) is LocalArtifactRepository
    repo.log_artifact_from_stream(io.BytesIO(b"complete"), "file", "run")
    assert (raw / "run/file").read_bytes() == b"complete"
    assert not (tmp_path / "cas").exists()
