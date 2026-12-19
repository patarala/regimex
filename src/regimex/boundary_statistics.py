"""Transition timing shared by the evaluator and the service that verifies its output."""

from bisect import bisect_right
from collections import Counter
from itertools import accumulate
from math import ceil

from pydantic import JsonValue


def _rank_pair(ordered: list[int], counts: Counter[int], position: float) -> tuple[int, int]:
    # A lag is bounded by the step grid. Sort the distinct values once per ordering
    # and locate both ranks without expanding every instrument's observations.
    stops = list(accumulate(map(counts.__getitem__, ordered)))
    lower = ordered[bisect_right(stops, int(position))]
    upper = ordered[bisect_right(stops, ceil(position))]
    return lower, upper


def _absolute_p90(ordered: list[int], counts: Counter[int], size: int) -> float:
    position = (size - 1) * 0.9
    lower, upper = map(abs, _rank_pair(sorted(ordered, key=abs), counts, position))
    fraction = position - int(position)
    # Interpolate from the nearer endpoint to preserve the evaluator's binary64 values.
    if fraction < 0.5:
        return lower + (upper - lower) * fraction
    return upper - (upper - lower) * (1.0 - fraction)


def lag_summary(lags: list[int]) -> dict[str, JsonValue]:
    """Positive lag means that the predicted transition occurs later."""
    count = len(lags)
    if not count or lags.count(lags[0]) == count:
        low = high = lags[0] if count else None
        mean = median = float(low) if low is not None else None
        absolute_mean = p90 = abs(mean) if mean is not None else None
        early = count if low is not None and low < 0 else 0
        late = count if low is not None and low > 0 else 0
    else:
        counts = Counter(lags)
        ordered = sorted(counts)
        low, high = ordered[0], ordered[-1]
        mean = sum(lags) / count
        median = sum(_rank_pair(ordered, counts, (count - 1) / 2)) / 2
        absolute_mean = sum(abs(value) * weight for value, weight in counts.items()) / count
        p90 = _absolute_p90(ordered, counts, count)
        early = sum(counts[value] for value in ordered if value < 0)
        late = count - early - counts[0]
    return {
        "count": count,
        "mean_steps": mean,
        "median_steps": median,
        "mean_absolute_steps": absolute_mean,
        "p90_absolute_steps": p90,
        "minimum_steps": low,
        "maximum_steps": high,
        "early_count": early,
        "on_time_count": count - early - late,
        "late_count": late,
    }
