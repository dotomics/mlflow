"""Bounded in-memory calls to the optional Blood implementation.

Only a compiled module is shared. Each invocation gets a new store with no
imports, WASI, filesystem, network, environment or database access. A missing
module, trap or exhausted resource budget leaves the Python read path available.
"""

import atexit
import hashlib
import logging
import os
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

from mlflow.environment_variables import MLFLOW_FAST_BLOOD_MODULE, MLFLOW_FAST_BLOOD_SHA256

_log = logging.getLogger(__name__)
_MAX_MODULE = 8 * 1024**2
_MAX_INPUT = 32 * 1024**2
_MAX_OUTPUT = 16 * 1024**2
_MAX_MEMORY = 160 * 1024**2
# The ABI has only i32 parameters and results. Validate the entire interface
# before serving a request, including operations the first request won't use.
_ABI = {
    "__wasm_call_ctors": (0, 0),
    "blood_alloc": (2, 1),
    "mlflow_abi": (0, 1),
    "mlflow_select": (6, 1),
    "mlflow_gather": (6, 1),
    "mlflow_chronological": (4, 1),
    "mlflow_render": (5, 1),
    "mlflow_page": (5, 1),
    "mlflow_catalog": (4, 1),
    "mlflow_objects": (4, 1),
}
_slots = threading.BoundedSemaphore(2)
_compile = threading.Lock()
_stats_lock = threading.Lock()
_stats = Counter()


def counters():
    """Process-local test and benchmark evidence. Never record request data."""
    with _stats_lock:
        return dict(_stats)


def _record(key):
    with _stats_lock:
        _stats[key] += 1
        return _stats[key]


def _failed(key, exc):
    if _record("failed_" + key) == 1:
        _log.warning("Blood %s failed (%s). Using Python.", key, type(exc).__name__)


class _Module:
    def __init__(self, path, sha256):
        import wasmtime as wasm

        source = Path(path)
        if not source.is_absolute() or source.is_symlink() or not source.is_file():
            raise ValueError("Expected an absolute local module path")
        with source.open("rb") as f:
            raw = f.read(_MAX_MODULE + 1)
        if (
            not raw.startswith(b"\0asm\1\0\0\0")
            or len(raw) > _MAX_MODULE
            or hashlib.sha256(raw).hexdigest() != sha256
        ):
            raise ValueError("Bad Blood Wasm module or digest")
        config = wasm.Config()
        config.parallel_compilation = False
        config.wasm_threads = False
        config.wasm_memory64 = False
        config.wasm_relaxed_simd = False
        config.consume_fuel = True
        self.engine = wasm.Engine(config)
        self.module = wasm.Module(self.engine, raw)
        if self.module.imports:
            raise ValueError("The Blood module must have no imports")
        types = {e.name: e.type for e in self.module.exports}
        if not isinstance(types.get("memory"), wasm.MemoryType):
            raise ValueError("Missing Blood memory")
        i32 = wasm.ValType.i32()
        for name, (params, results) in _ABI.items():
            func = types.get(name)
            if (
                not isinstance(func, wasm.FuncType)
                or func.params != [i32] * params
                or func.results != [i32] * results
            ):
                raise ValueError(f"Missing or incompatible Blood export {name}")
        with self._store(1_000_000) as store:
            exports = self._instantiate(store)
            if exports["mlflow_abi"](store) != 1:
                raise ValueError("Incompatible Blood ABI")

    def _store(self, fuel):
        import wasmtime as wasm

        store = wasm.Store(self.engine)
        store.set_limits(
            memory_size=_MAX_MEMORY, table_elements=65536, memories=1, tables=1, instances=1
        )
        store.set_fuel(fuel)
        return store

    def _instantiate(self, store):
        import wasmtime as wasm

        exports = wasm.Instance(store, self.module, []).exports(store)
        exports["__wasm_call_ctors"](store)
        return exports

    def run(self, op, data, capacity, args, stride):
        fuel = min(3_000_000_000, 2_000_000 + 192 * (len(data) + capacity))
        with self._store(fuel) as store:
            exports = self._instantiate(store)
            memory = exports["memory"]
            reserve = exports["blood_alloc"]
            source = reserve(store, max(1, len(data)), 16)
            dest = reserve(store, max(1, capacity), 16)
            if (
                min(source, dest) <= 0
                or max(source + len(data), dest + capacity) > memory.data_len(store)
                or (source < dest + capacity and dest < source + len(data))
            ):
                raise ValueError("Invalid module buffer")
            if data:
                memory.write(store, data, source)
            count = exports["mlflow_" + op](store, source, len(data), dest, capacity, *args)
            size = count * stride
            if not 0 < size <= capacity:
                raise ValueError("Invalid module result size")
            return memory.read(store, dest, dest + size)


@lru_cache(maxsize=1)
def _load(pid, path, sha256):
    try:
        return _Module(path, sha256)
    except Exception as exc:
        _failed("load", exc)
        return None


# Release the compiled module before the Wasmtime Python bindings shut down.
atexit.register(_load.cache_clear)


def _module():
    path = MLFLOW_FAST_BLOOD_MODULE.get()
    if not path:
        return None
    # Other requests can keep using Python while a worker compiles the module.
    # In particular a request holding a SQL connection must never wait for it.
    if not _compile.acquire(blocking=False):
        _record("busy_load")
        return None
    try:
        return _load(os.getpid(), path, MLFLOW_FAST_BLOOD_SHA256.get())
    finally:
        _compile.release()


def available():
    return _module() is not None


def invoke(op, data, capacity, *args, stride=1):
    """Call an internal operation or return None for an exact Python fallback."""
    module = _module()
    if module is None:
        return None
    if len(data) > _MAX_INPUT or not 0 < capacity <= _MAX_OUTPUT:
        _record("oversize_" + op)
        return None
    if not _slots.acquire(blocking=False):
        _record("busy_" + op)
        return None
    try:
        result = module.run(op, data, capacity, args, stride)
        _record(op)
        return result
    except Exception as exc:
        _failed(op, exc)
        return None
    finally:
        _slots.release()
