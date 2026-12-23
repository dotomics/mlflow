#!/usr/bin/env bash
# Produce a single import-free module from a clean Blood store.
set -euo pipefail

if [[ $# != 1 || "$1" != /* || -e "$1" || -L "$1" ]]; then
  echo "Pass a new absolute output directory." >&2
  exit 2
fi
if [[ "$(blood --version)" != "blood 0.0.20 ("* ]]; then
  echo "This module requires Blood 0.0.20." >&2
  exit 2
fi
export BLOOD_DAEMON=0
export BLOOD_CC="${BLOOD_CC:-$(command -v clang)}"
export BLOOD_WASM_LD="${BLOOD_WASM_LD:-$(command -v wasm-ld)}"
out=$1
mkdir -m 700 "$out"
{
  blood --version
  "$BLOOD_CC" --version | head -n 1
  "$BLOOD_WASM_LD" --version
} > "$out/versions.txt"
cat "$out/versions.txt"
mkdir "$out/source"
cp "$(dirname "$0")"/*.blood "$out/source/"
cd "$out/source"
blood test --guard
blood test --release
blood check
blood lint
blood build fastml --target wasm32-unknown-unknown --emit cdylib --release -o "$out/fastml.wasm"
python -I - "$out/fastml.wasm" <<'PY'
import hashlib
import pathlib
import sys
import wasmtime

path = pathlib.Path(sys.argv[1])
raw = path.read_bytes()
engine = wasmtime.Engine()
module = wasmtime.Module(engine, raw)
if module.imports:
    raise ValueError("This module must not have any imports")
required = {
    "mlflow_abi", "mlflow_select", "mlflow_gather", "mlflow_chronological", "mlflow_render",
    "mlflow_page", "mlflow_catalog", "mlflow_objects", "memory", "blood_alloc", "__wasm_call_ctors",
}
if missing := required - {export.name for export in module.exports}:
    raise ValueError(f"Missing exports: {sorted(missing)}")
digest = hashlib.sha256(raw).hexdigest()
path.with_suffix(".sha256").write_text(digest + "\n")
print(f"{digest}  {path.name}")
PY
