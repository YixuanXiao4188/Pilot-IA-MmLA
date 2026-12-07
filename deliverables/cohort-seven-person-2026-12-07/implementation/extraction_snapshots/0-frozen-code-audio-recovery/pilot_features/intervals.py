"""Half-open clip-time intervals; missing exposure is never behavior absence."""
from __future__ import annotations

import math


def normalize_regions(regions):
    result = []
    for a, b in sorted(regions):
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (a, b)) or a < 0 or b <= a:
            raise ValueError("Regions must be finite, nonnegative, positive-duration intervals")
        if result and a < result[-1][1] - 1e-9:
            result[-1][1] = max(result[-1][1], float(b))
        else:
            result.append([float(a), float(b)])
    return result


def union(intervals):
    cleaned = sorted((float(a), float(b)) for a, b in intervals
                     if math.isfinite(float(a)) and math.isfinite(float(b)) and b > a)
    result = []
    for a, b in cleaned:
        if result and a <= result[-1][1] + 1e-9:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def intersect(left, right):
    left, right = union(left), union(right)
    result, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        a, b = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if b > a:
            result.append([a, b])
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return result


def duration(intervals):
    return sum(b - a for a, b in union(intervals))


def internal_pauses(speech, valid, regions, minimum=0.5):
    """Build on each whole response region, before intersecting model windows."""
    pauses = []
    for region in union(regions):
        runs = intersect(speech, [region])
        for (_, previous_end), (next_start, _) in zip(runs, runs[1:]):
            gap = next_start - previous_end
            if gap + 1e-9 >= minimum and duration(intersect([[previous_end, next_start]], valid)) >= gap - 1e-6:
                pauses.append([previous_end, next_start])
    return pauses


def windows(regions, seconds=5.0):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Window length must be positive and finite")
    for start, end in union(regions):
        t = math.ceil((start - 1e-9) / seconds) * seconds
        while t + seconds <= end + 1e-9:
            yield [max(0.0, t), t + seconds]
            t += seconds
