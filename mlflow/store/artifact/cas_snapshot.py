"""Copy artifacts to CAS and verify or expand them into a new directory."""

import hashlib
import os
from itertools import islice
from pathlib import Path

import click

from mlflow.exceptions import MlflowException
from mlflow.store.artifact.cas_artifact_repo import (
    CasArtifactRepository,
    _flush,
    _identity,
    _temporary,
)
from mlflow.store.artifact.local_artifact_repo import _TEMP_ARTIFACT_PREFIX
from mlflow.utils import fast_blood
from mlflow.utils.fast_storage import sync_directory
from mlflow.utils.uri import validate_path_within_directory


def _files(base):
    if not base.is_dir():
        raise MlflowException("The selected source directory does not exist.")

    def on_error(error):
        raise error

    for folder, dirs, names in os.walk(base, followlinks=False, onerror=on_error):
        dirs.sort()
        if any((Path(folder) / d).is_symlink() for d in dirs):
            raise MlflowException("An artifact directory is a symbolic link.")
        for name in sorted(names):
            local = Path(folder) / name
            if name.startswith(_TEMP_ARTIFACT_PREFIX):
                continue
            if local.is_symlink() or not local.is_file():
                raise MlflowException("Artifact snapshot requires regular files.")
            yield local.relative_to(base).as_posix()


def snapshot(repo, operation, output=None):
    if operation == "expand":
        if output is None or not output.is_absolute():
            raise MlflowException("Expansion requires a new absolute output directory.")
        output = output.resolve()
        if output.exists() or output.is_relative_to(repo.raw) or output.is_relative_to(repo.root):
            raise MlflowException("Expansion requires a new directory separate from both trees.")
        output.mkdir(mode=0o700, exist_ok=False)
        for name in _files(repo.refs):
            target = output / name
            validate_path_within_directory(output, target)
            with _temporary(target.parent) as out:
                for data in repo.snapshot_chunks(name):
                    out.write(data)
                _flush(out)
                os.link(out.name, target)
                sync_directory(target.parent)
            yield name
        return

    if operation == "export" and fast_blood.available():
        names = _files(repo.raw)
        while group := list(islice(names, 128)):
            repo.snapshot_files(group)
            yield from group
        return

    if operation == "verify" and set(_files(repo.raw)) != set(_files(repo.refs)):
        raise MlflowException("CAS snapshot and artifact tree contain different paths.")
    for name in _files(repo.raw):
        if operation == "export":
            repo.snapshot_file(name)
        elif operation == "verify":
            raw, _ = repo._paths(name)
            before = raw.stat()
            with raw.open("rb") as source:
                expected = hashlib.file_digest(source, "sha256").digest()
            digest = hashlib.sha256()
            for chunk in repo.snapshot_chunks(name):
                digest.update(chunk)
            if digest.digest() != expected or _identity(raw.stat()) != _identity(before):
                raise MlflowException("Artifact changed since export.")
        elif operation != "plan":
            raise ValueError(f"Unknown operation {operation}")
        yield name


@click.command()
@click.argument("operation", type=click.Choice(["plan", "export", "verify", "expand"]))
@click.option("--artifacts", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--cas", type=click.Path(path_type=Path, file_okay=False), required=True)
@click.option("--output", type=click.Path(path_type=Path, file_okay=False))
def main(operation, artifacts, cas, output):
    """Build snapshots without changing any source files. Expand only into a new tree."""
    if not artifacts.is_absolute() or not cas.is_absolute():
        raise click.UsageError("Both directories must be absolute.")
    repo = CasArtifactRepository(artifacts.as_uri(), cas)
    for name in snapshot(repo, operation, output):
        click.echo(f"{operation} {name}")


if __name__ == "__main__":
    main()
