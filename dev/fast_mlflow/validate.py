"""Independent byte checks for the benchmark's synthetic training curves."""

import hashlib
import struct
from collections import defaultdict
from typing import Any

from .fixture import CHART_KEYS, HISTORY_SIZE, RUNS  # noqa: TID252


def validate_points(points: list[dict[str, Any]], default_run: str = "") -> str:
    """Verify every coordinate from the seed formula, independent of SQL and sampling."""
    groups = defaultdict(list)
    for p in points:
        groups[p.get("run_id", default_run), p["key"]].append(p)

    digest = hashlib.sha256()
    for (rid, key), rows in sorted(groups.items()):
        assert rid in RUNS and key in CHART_KEYS
        n = int(rid, 16)
        column = CHART_KEYS.index(key) + 1
        digest.update(rid.encode() + b"/" + key.encode() + b"\0")
        previous = -1
        for row in rows:
            step = row["step"]
            assert previous < step
            previous = step
            timestamp = 1700000000000 + step * 30 + n
            if step < HISTORY_SIZE:
                phase = (step * (175 + n)) % (1 << 16)
                x = (1 << 14) - abs(phase - (1 << 15))
                wave = x * ((1 << 15) - abs(x))
                jitter = (step * 1133871366143 + n * 524287) % (1 << 45)
                value = ((column << 50) + (wave << 22) + jitter) / (1 << 50)
            else:
                value = step / 8192
            encoded = struct.pack(">qqd", step, row["timestamp"], row["value"])
            assert encoded == struct.pack(">qqd", step, timestamp, value)
            digest.update(encoded)
    return digest.hexdigest()
