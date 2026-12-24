"""Bounded, immutable metric records shared by PostgreSQL and verified Parquet reads."""

import struct
from dataclasses import dataclass

POINT = struct.Struct(">qqd?")
DTYPE = ">i8,>i8,>f8,?"


@dataclass(frozen=True, slots=True)
class Records:
    """Keep 25 bytes per point without allocating Python objects for every row."""

    raw: bytes

    def __post_init__(self):
        if len(self.raw) % POINT.size:
            raise ValueError("Incomplete history record")
        object.__setattr__(self, "raw", bytes(self.raw))

    def __len__(self):
        return len(self.raw) // POINT.size

    def __iter__(self):
        return POINT.iter_unpack(self.raw)

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, end, stride = item.indices(len(self))
            if stride == 1:
                return Records(self.raw[start * POINT.size : end * POINT.size])
            return list(self)[item]
        if not -len(self) <= item < len(self):
            raise IndexError(item)
        return POINT.unpack_from(self.raw, item * POINT.size)

    def columns(self):
        import numpy as np

        data = np.frombuffer(self.raw, dtype=DTYPE)
        return tuple(data[name].tolist() for name in data.dtype.names)


def cache(rows):
    return rows if isinstance(rows, Records) else tuple(rows)


def restore(rows, binary):
    return rows if binary and isinstance(rows, Records) else list(rows)


def from_arrow(table):
    """Convert exact Arrow columns without creating a tuple and key per point."""
    import numpy as np
    import pyarrow.compute as pc

    # Files are key-major. A key can span many chunks and row groups.
    if any(column.null_count for column in table.columns):
        raise ValueError("Unexpected null in verified metric records")
    groups = pc.run_end_encode(table.column(0).combine_chunks())
    rows = np.empty(len(table), dtype=DTYPE)
    for name, column in zip(rows.dtype.names, table.columns[1:], strict=True):
        rows[name] = column.to_numpy(zero_copy_only=False)
    result = {}
    start = 0
    for key, end in zip(groups.values.to_pylist(), groups.run_ends.to_pylist(), strict=True):
        if key in result:
            raise ValueError("Unexpected key order in metric records")
        result[key] = Records(rows[start:end].tobytes())
        start = end
    return result
