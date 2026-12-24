"""Deterministic chart samples. Raw history never passes through these functions."""

from collections.abc import Sequence
from itertools import islice
from math import fsum

# The last two columns, including the NaN flag, are both part of metric_pk.
Point = tuple[int, int, float, bool]  # step, timestamp, stored value, is_nan
LEVELS = (256, 1000, 1024)
# Negative level IDs distinguish legacy interval samples from LTTB.
INTERVAL_LEVELS = (-1000, -2500)


def interval(points: Sequence[Point], limit: int) -> Sequence[Point]:
    """Match the legacy SQL NTILE buckets and final-row replacement, including ties."""
    return [points[i] for i in interval_indices(len(points), limit)]


def interval_indices(n, limit):
    if n <= limit:
        return range(n)
    width, remainder = divmod(n, limit)
    return [i * width + min(i, remainder) for i in range(limit - 1)] + [n - 1]


def lttb(points: Sequence[Point], limit: int) -> Sequence[Point]:
    """Largest triangle three buckets over (step, value) with deterministic tie breaking.

    Use timestamps if all steps coincide. Keep the two boundaries, global extrema and
    NaN markers when the point budget permits. Never synthesize a step, time or value.
    """
    n = len(points)
    if n <= limit:
        return points
    if limit <= 2:
        return [points[-1]] if limit == 1 else [points[0], points[-1]]

    axis = 0 if points[0][0] != points[-1][0] else 1
    x = [p[axis] for p in points]
    # NaN is a separate DB flag, with 0.0 as its stored value. Scale huge
    # finite values (MLflow's +/-Inf sentinels) before computing areas.
    y = [p[2] for p in points]
    finite = [i for i, point in enumerate(points) if not point[3]]
    lo = min(finite, key=y.__getitem__, default=0)
    hi = max(finite, key=y.__getitem__, default=0)
    nan_indices = (i for i, point in enumerate(points) if point[3])
    return [points[i] for i in lttb_indices(x, y, limit, lo, hi, nan_indices)]


def bucket_edges(n, limit):
    return [1 + i * (n - 2) // (limit - 2) for i in range(limit - 1)] + [n]


def lttb_indices(x, y, limit, lo, hi, nan_indices):
    n = len(x)
    origin = x[0]
    if x[-1] == origin:
        x = range(n)
    elif origin:
        x = [v - origin for v in x]
    scale = max(abs(y[lo]), abs(y[hi]))
    if scale > 1e250:
        y = [v / scale for v in y]

    # Integer edges avoid rounding into the previous bucket on large series.
    edges = bucket_edges(n, limit)
    selected = {0, n - 1}
    weights = []
    a = 0
    for start, end, stop in zip(edges, edges[1:], edges[2:]):
        avg_x = sum(x[end:stop]) / (stop - end)
        avg_y = fsum(y[end:stop]) / (stop - end)
        ax = x[a]
        ay = y[a]
        dx = avg_x - ax
        dy = avg_y - ay
        best_area = -1.0
        for index in range(start, end):
            area = abs(dx * (y[index] - ay) - (x[index] - ax) * dy)
            if area > best_area:
                best_area = area
                a = index
        selected.add(a)
        weights.append((best_area, a))

    return preserve(n, limit, selected, weights, lo, hi, nan_indices)


def preserve(n, limit, selected, weights, lo, hi, nan_indices):
    # Replace the lowest-area nonmandatory points first.
    mandatory = {0, n - 1}
    for index in (lo, hi):
        if len(mandatory) < limit:
            mandatory.add(index)
    for index in nan_indices:
        if len(mandatory) == limit:
            break
        mandatory.add(index)
    if extra := mandatory - selected:
        selected.update(extra)
        removable = (i for _, i in sorted(weights) if i not in mandatory)
        for _ in extra:
            selected.remove(next(removable))
    return sorted(selected)


def stream_lttb(rows, ahead, n, max_step, max_time, scale, limit):
    """Same selection as lttb(), with one ordered cursor a bucket ahead of the other."""
    if n <= limit:
        return list(rows)
    first = next(rows)
    if limit <= 2:
        last = next(islice(rows, n - 2, None))
        return [last] if limit == 1 else [first, last]

    axis = 0 if max_step != first[0] else 1
    use_index = axis == 1 and max_time == first[1]
    origin = first[axis]

    def x(i, point):
        return i if use_index else point[axis] - origin

    def y(point):
        return point[2] / scale if scale > 1e250 else point[2]

    gaps = {}
    low = high = None

    def observe(i, point):
        nonlocal low, high
        if point[3]:
            if len(gaps) < limit:
                gaps[i] = point
        else:
            if low is None or point[2] < low[1][2]:
                low = i, point
            if high is None or point[2] > high[1][2]:
                high = i, point

    observe(0, first)
    edges = bucket_edges(n, limit)
    ahead = islice(ahead, edges[1], None)
    ax = 0
    ay = y(first)
    weights = []
    chosen = {0: first}

    def values(start, stop):
        nonlocal x_sum
        for i in range(start, stop):
            point = next(ahead)
            x_sum += x(i, point)
            yield y(point)

    for start, end, stop in zip(edges, edges[1:], edges[2:]):
        x_sum = 0
        dy = fsum(values(end, stop)) / (stop - end) - ay
        dx = x_sum / (stop - end) - ax
        best_area = -1.0
        for i in range(start, end):
            point = next(rows)
            observe(i, point)
            area = abs(dx * (y(point) - ay) - (x(i, point) - ax) * dy)
            if area > best_area:
                best_area = area
                selected = i
                winner = point
        chosen[selected] = winner
        ax = x(selected, winner)
        ay = y(winner)
        weights.append((best_area, selected))
    last = next(rows)
    observe(n - 1, last)
    chosen[n - 1] = last
    keep = preserve(
        n, limit, set(chosen), weights, low[0] if low else 0, high[0] if high else 0, gaps
    )
    chosen.update(gaps)
    if low and high:
        chosen.update([low, high])
    return [chosen[i] for i in keep]
