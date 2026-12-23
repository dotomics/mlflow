"""Optional, non-authoritative content-addressed snapshots of local artifacts.

Uploads always publish ordinary files through LocalArtifactRepository first.
Only a private, independently verifiable copy is deduplicated and compressed.
"""

import hashlib
import json
import logging
import os
import re
import shutil
import struct
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import ContextManager, Protocol

import zstandard as zstd

from mlflow.exceptions import MlflowException
from mlflow.store.artifact.artifact_repo import ARTIFACT_STREAM_CHUNK_SIZE
from mlflow.store.artifact.local_artifact_repo import _TEMP_ARTIFACT_PREFIX, LocalArtifactRepository
from mlflow.utils import fast_blood
from mlflow.utils.fast_storage import private_root, publish, sync_directory
from mlflow.utils.uri import validate_path_is_safe, validate_path_within_directory

_logger = logging.getLogger(__name__)


class CasWriter(Protocol):
    def write(self, data: bytes) -> None: ...
    def finish(self) -> dict[str, object]: ...


class CasChunkBackend(Protocol):
    """The repository owns logical names. A backend owns immutable data and its manifest."""

    def writer(self) -> ContextManager[CasWriter]: ...
    def chunks(self, ref: dict[str, object]) -> Iterator[bytes]: ...


def _mkdir(path):
    if not path.exists():
        _mkdir(path.parent)
        path.mkdir(mode=0o700, exist_ok=True)
        sync_directory(path.parent)


@contextmanager
def _temporary(directory):
    _mkdir(directory)
    with tempfile.NamedTemporaryFile(
        dir=directory, prefix=_TEMP_ARTIFACT_PREFIX, delete=False
    ) as out:
        try:
            yield out
        finally:
            Path(out.name).unlink(missing_ok=True)


def _flush(out):
    out.flush()
    os.fsync(out.fileno())


class _ZstdWriter:
    def __init__(self, backend, out):
        self.backend = backend
        self.out = out
        self.compressor = zstd.ZstdCompressor(level=3, write_checksum=True).compressobj()
        self.digest = hashlib.sha256()
        self.size = 0

    def write(self, data):
        self.digest.update(data)
        self.size += len(data)
        self.out.write(self.compressor.compress(data))

    def finish(self):
        self.out.write(self.compressor.flush())
        _flush(self.out)
        digest = self.digest.hexdigest()
        ref = {"format": "sha256-zstd-v1", "sha256": digest, "size": self.size}
        path = self.backend.path(ref)
        _mkdir(path.parent)
        try:
            # One atomic winner even across independent Gunicorn workers.
            os.link(self.out.name, path)
        except FileExistsError:
            # The caller verifies the winning object before publishing a ref.
            pass
        sync_directory(path.parent)
        return ref


class LocalZstdBackend:
    def __init__(self, root):
        self.root = Path(root) / "blobs"

    def path(self, ref):
        digest = ref.get("sha256")
        if (
            ref.get("format") != "sha256-zstd-v1"
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or type(ref.get("size")) is not int
            or ref["size"] < 0
        ):
            raise MlflowException("Invalid CAS pointer.")
        path = self.root / digest[:2] / (digest + ".zst")
        validate_path_within_directory(self.root, path)
        return path

    @contextmanager
    def writer(self):
        with _temporary(self.root) as out:
            yield _ZstdWriter(self, out)

    def chunks(self, ref):
        path = self.path(ref)
        digest = hashlib.sha256()
        size = 0
        try:
            with path.open("rb") as source, zstd.ZstdDecompressor().stream_reader(source) as reader:
                while data := reader.read(ARTIFACT_STREAM_CHUNK_SIZE):
                    size += len(data)
                    if size > ref["size"]:
                        raise MlflowException("CAS data exceeds the recorded size.")
                    digest.update(data)
                    yield data
        except (OSError, zstd.ZstdError) as exc:
            raise MlflowException("Could not read the CAS object.") from exc
        if size != ref["size"] or digest.hexdigest() != ref["sha256"]:
            raise MlflowException("CAS object failed SHA-256 verification.")


def _identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _object_plan(items):
    descriptors = b"".join(struct.pack(">Q32s", size, digest) for size, digest in items)
    plan = fast_blood.invoke("objects", descriptors, 144 * len(items))
    if plan is None:
        return None
    # Validate each digest and size independently, before any file operation.
    # No filename or path ever comes from the module.
    result = []
    pos = 0
    try:
        for index, (size, digest) in enumerate(items):
            leader, length = struct.unpack_from(">II", plan, pos)
            pos += 8
            if leader == index:
                encoded = bytes(plan[pos : pos + length])
                pos += length
                ref = json.loads(encoded)
                if ref != {"format": "sha256-zstd-v1", "sha256": digest.hex(), "size": size}:
                    return None
            elif (
                leader < index
                and result[leader][0] == leader
                and not length
                and items[leader] == (size, digest)
            ):
                _, ref, encoded = result[leader]
            else:
                return None
            result.append((leader, ref, encoded))
    except (ValueError, struct.error):
        return None
    return result if pos == len(plan) else None


class CasArtifactRepository(LocalArtifactRepository):
    """Serve the original local tree, with a bounded best-effort mirror on upload."""

    def __init__(self, artifact_uri, cas_root, *, backend: CasChunkBackend | None = None):
        super().__init__(artifact_uri)
        if not Path(cas_root).is_absolute() or Path(cas_root).is_symlink():
            raise MlflowException("The private CAS directory must be absolute and dedicated.")
        self.raw = Path(self.artifact_dir).resolve()
        self.root = Path(cas_root).resolve()
        if self.root.is_relative_to(self.raw) or self.raw.is_relative_to(self.root):
            raise MlflowException("Keep the CAS directory separate from the served artifact tree.")
        self.refs = self.root / "refs"
        self.backend = backend or LocalZstdBackend(self.root)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlflow-cas")
        self._capacity = threading.BoundedSemaphore(32)

    def _paths(self, name):
        validate_path_is_safe(name, validate_windows_aliases=True)
        raw = self.raw / name
        ref = self.refs / name
        validate_path_within_directory(self.raw, raw)
        validate_path_within_directory(self.root, self.refs)
        validate_path_within_directory(self.root, self.root / "blobs")
        validate_path_within_directory(self.refs, ref)
        if raw.is_symlink() or ref.is_symlink():
            raise MlflowException("Refusing to snapshot a symbolic link.")
        return raw, ref

    def _deduplicate(self, names):
        private_root(self.root, "cas")
        entries = []
        descriptors = []
        for name in names:
            raw, pointer = self._paths(name)
            with raw.open("rb") as source:
                before = os.fstat(source.fileno())
                digest = hashlib.file_digest(source, "sha256").digest()
            entries.append((raw, pointer, _identity(before)))
            descriptors.append((before.st_size, digest))
        if (plan := _object_plan(descriptors)) is None:
            return None
        verified = {}
        for index, (leader, ref, encoded) in enumerate(plan):
            raw, pointer, original = entries[index]
            path = self.backend.path(ref)
            if leader == index:
                if not path.exists():
                    with raw.open("rb") as source, self.backend.writer() as writer:
                        while data := source.read(ARTIFACT_STREAM_CHUNK_SIZE):
                            writer.write(data)
                        if writer.finish() != ref:
                            raise MlflowException("Artifact changed during snapshot.")
                verified[leader] = _identity(path.lstat())
                # Decompress and verify a winner once per batch. Do this for
                # existing objects too, even if a concurrent worker won.
                for _ in self.backend.chunks(ref):
                    pass
            if _identity(path.lstat()) != verified[leader] or _identity(raw.lstat()) != original:
                raise MlflowException("Artifact changed during snapshot.")
            _mkdir(pointer.parent)
            publish(pointer, encoded)
        return [ref for _, ref, _ in plan]

    def snapshot_files(self, names):
        if not 1 <= len(names) <= 128:
            raise ValueError("Expected 1 to 128 artifact names")
        if type(self.backend) is LocalZstdBackend and fast_blood.available():
            if (refs := self._deduplicate(names)) is not None:
                return refs
        return [self._snapshot_file(name) for name in names]

    def snapshot_file(self, name):
        return self.snapshot_files([name])[0]

    def _snapshot_file(self, name):
        """Copy one complete file, verify decompressed bytes, then publish its private ref."""
        raw, pointer = self._paths(name)
        private_root(self.root, "cas")
        with raw.open("rb") as source, self.backend.writer() as writer:
            original = _identity(os.fstat(source.fileno()))
            digest = hashlib.sha256()
            while data := source.read(ARTIFACT_STREAM_CHUNK_SIZE):
                digest.update(data)
                writer.write(data)
            ref = writer.finish()
        check = hashlib.sha256()
        for data in self.backend.chunks(ref):
            check.update(data)
        if check.digest() != digest.digest():
            raise MlflowException("Artifact snapshot verification failed.")
        if _identity(raw.lstat()) != original:
            raise MlflowException("Artifact changed during snapshot.")
        _mkdir(pointer.parent)
        publish(pointer, json.dumps(ref, sort_keys=True, separators=(",", ":")).encode())
        return ref

    def snapshot_chunks(self, name):
        """Read a private snapshot for offline verification, never for a live download."""
        _, pointer = self._paths(name)
        try:
            ref = json.loads(pointer.read_bytes())
        except (ValueError, OSError) as exc:
            raise MlflowException("Could not read the CAS pointer.") from exc
        if not isinstance(ref, dict):
            raise MlflowException("Invalid CAS pointer.")
        yield from self.backend.chunks(ref)

    def _snapshot_after_upload(self, path):
        try:
            # Backpressure and disk errors only affect the mirror. Keep a
            # reserve for the next primary upload even on a shared filesystem.
            # The stock uploader constructs the destination using the configured
            # spelling of the root. Preserve it when computing the relative name
            # (for example macOS /var is an alias of /private/var).
            base = Path(self.artifact_dir).absolute()
            if base.resolve() != self.raw:
                raise MlflowException("The artifact directory changed during upload.")
            name = Path(path).absolute().relative_to(base).as_posix()
            raw, _ = self._paths(name)
            private_root(self.root, "cas")
            if shutil.disk_usage(self.root).free < 4 * 1024**3 + 2 * raw.stat().st_size:
                _logger.warning("Skipping CAS snapshot because free space is low.")
                return
            self.snapshot_file(name)
        except Exception:
            _logger.warning("Artifact saved. Optional CAS snapshot failed.", exc_info=True)
        finally:
            self._capacity.release()

    def _publish_staged_artifact(
        self, temp_file_path, destination_file_path, finalize_temp_path=None
    ):
        super()._publish_staged_artifact(temp_file_path, destination_file_path, finalize_temp_path)
        if self._capacity.acquire(blocking=False):
            try:
                self._pool.submit(self._snapshot_after_upload, destination_file_path)
            except Exception:
                self._capacity.release()
                _logger.warning("Artifact saved. CAS worker unavailable.", exc_info=True)

    def drain(self):
        """Wait for previously queued copies during offline verification."""
        self._pool.submit(lambda: None).result()

    def close(self):
        """Wait for outstanding mirror writes and release this repository's worker."""
        self._pool.shutdown(wait=True)
        self.thread_pool.shutdown(wait=True)

    def delete_artifacts(self, artifact_path=None):
        if artifact_path:
            validate_path_is_safe(artifact_path, validate_windows_aliases=True)
            validate_path_within_directory(self.raw, self.raw / artifact_path)
        super().delete_artifacts(artifact_path)
