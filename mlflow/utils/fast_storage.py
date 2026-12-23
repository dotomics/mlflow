"""Private, replaceable sidecars. No writes beneath the MLflow artifact tree."""

import os
import tempfile
from pathlib import Path

from mlflow.exceptions import MlflowException


def private_root(path: str | Path, kind: str) -> Path:
    path = Path(path)
    if not path.is_absolute() or path.is_symlink():
        raise MlflowException("Sidecars require a dedicated absolute path, not a symlink.")
    path = path.resolve()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix" and path.stat().st_mode & 0o077:
        raise MlflowException("The private sidecar directory must have mode 0700.")
    marker = path / f".mlflow-{kind}-v1"
    if not any(path.iterdir()):
        marker.touch(mode=0o600, exist_ok=True)
    if marker.is_symlink() or not marker.is_file():
        raise MlflowException(f"Refusing a nonempty directory without {marker.name}.")
    return path


def sync_directory(path: Path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path: Path, data: bytes):
    """Atomically switch a manifest inside a private sidecar directory."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temp, path)
            sync_directory(path.parent)
        finally:
            temp.unlink(missing_ok=True)
