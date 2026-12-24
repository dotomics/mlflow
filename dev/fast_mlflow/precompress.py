"""Prebuild deterministic HTTP representations for hashed JS/CSS assets."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import brotli  # type: ignore[import-not-found]
import zstandard as zstd  # type: ignore[import-not-found]

from mlflow.server.fast_reads import _HASHED
from mlflow.utils.fast_storage import publish


def _gzip(path: Path, raw: bytes) -> bytes:
    if path.name.startswith("main."):
        import zopfli.gzip  # type: ignore[import-not-found]

        return bytes(zopfli.gzip.compress(raw, numiterations=5))
    return gzip.compress(raw, compresslevel=9, mtime=0)


def precompress(root: Path) -> Counter[str]:
    root = Path(root).resolve(strict=True)
    sizes: Counter[str] = Counter()
    zstd_encoder = zstd.ZstdCompressor(level=10, write_checksum=True)
    for path in sorted(root.rglob("*")):
        if not _HASHED.search(path.name) or path.is_symlink() or not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Asset outside build directory: {path.name}")
        raw = path.read_bytes()
        sizes["identity"] += len(raw)
        digests = {"identity": hashlib.sha256(raw).hexdigest()}
        for suffix, encoded, decoder in [
            (".gz", _gzip(path, raw), gzip.decompress),
            (".br", brotli.compress(raw, quality=9), brotli.decompress),
            (".zst", zstd_encoder.compress(raw), zstd.ZstdDecompressor().decompress),
        ]:
            if decoder(encoded) != raw:
                raise ValueError(f"Failed byte verification of {path.name}{suffix}")
            target = path.with_name(path.name + suffix)
            publish(target, encoded)
            target.chmod(0o644)
            digests[suffix] = hashlib.sha256(encoded).hexdigest()
            sizes[suffix] += len(encoded)
        manifest = path.with_name(path.name + ".encodings.json")
        publish(manifest, json.dumps(digests, sort_keys=True).encode())
        manifest.chmod(0o644)
    return sizes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path, nargs="?", default=Path("mlflow/server/js/build"))
    for encoding, size in precompress(parser.parse_args().build_dir).items():
        print(f"{encoding} {size} bytes")
