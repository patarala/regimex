"""Locate short price plateaus inside previously classified growth and decline intervals."""

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from regimex.contracts import Observation
from regimex.directions import AnalysisConfig, Direction, DirectionSpan
from regimex.evaluation import validate_interval_grid
from regimex.features import log_price_changes

Floats = NDArray[np.float64]
Indexes = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class TrendPause:
    start: int
    stop: int
    direction: Direction
    price_change_percent: float | None


class _Sums(NamedTuple):
    """Least-squares moments of execution prices on the original time axis."""

    n: Floats
    x: Floats
    y: Floats
    xx: Floats
    xy: Floats
    yy: Floats

    def centered(self) -> tuple[Floats, Floats, Floats]:
        n = np.maximum(self.n, 1)
        return self.xx - self.x**2 / n, self.xy - self.x * self.y / n, self.yy - self.y**2 / n


def _sums(
    prefix: Floats, start: Indexes | int, stop: Indexes | int, origin: Indexes | int
) -> _Sums:
    return _at_origin(prefix[stop] - prefix[start], origin)


def _at_origin(moments: Floats, origin: Indexes | int) -> _Sums:
    n, x, y, xx, xy, yy = moments.T
    local_x = x - n * origin
    return _Sums(n, local_x, y, xx - origin * (x + local_x), xy - origin * y, yy)


def _divide(numerator: Floats, denominator: Floats) -> Floats:
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def _directional(
    side: _Sums, length: Indexes | int, minimum_change: float, config: AnalysisConfig
) -> NDArray[np.bool_]:
    xx, xy, yy = side.centered()
    return (
        (side.n >= config.minimum_observations)
        & (_divide(xy, xx) * (length - 1) >= minimum_change)
        & (_divide(xy**2, xx * yy) >= config.minimum_directional_fit)
    )


def _execution_price(row: Observation) -> float | None:
    if (
        ((count := row.trade_count) is not None and count > 0)
        or ((volume := row.trade_volume) is not None and volume > 0)
        or getattr(row, "price_state", None) == "observed"
    ):
        return row.last_price
    return None


class _Candidate(NamedTuple):
    start: int
    stop: int
    gain: float
    movement: float
    noise: float
    tick: float


def _candidates(
    rows: Sequence[Observation],
    direction: Direction,
    config: AnalysisConfig,
    tick_size: float | None,
    minimum_change: float,
) -> list[_Candidate]:
    flank = config.min_duration
    size = len(rows)
    prices = np.array([_execution_price(row) for row in rows], dtype=np.float64)
    executed = np.isfinite(prices)
    steps = np.flatnonzero(executed)
    if len(steps) < 3 * config.minimum_observations:
        return []
    # Even when activity totals are unknown, a full flank without an execution
    # price cannot support a plateau. Keep gaps in the original time units.
    starts, ends = np.r_[0, steps + 1], np.r_[steps, size]
    long_gaps = ends - starts >= flank
    gap_starts, gap_ends = np.r_[starts[long_gaps], size], ends[long_gaps]
    first_price = float(prices[steps[0]])
    origin = math.log(first_price)
    sign = 1 if direction == Direction.GROWTH else -1
    y = np.zeros(size)
    y[executed] = sign * log_price_changes(prices[executed], first_price)
    x = np.arange(size, dtype=np.float64) * executed
    moments = np.column_stack((executed, x, y, x * x, x * y, y * y))
    prefix = np.vstack((np.zeros(6), np.cumsum(moments, axis=0)))
    available = np.r_[0, np.cumsum([row.last_price is not None for row in rows])]
    flank_change = min(minimum_change, config.noise_floor)
    floor_sq = max(config.noise_floor * config.noise_floor, np.finfo(float).tiny)
    # A flank has the same width for every proposed plateau. Evaluate its
    # coverage and direction once per position before fitting the joined model.
    flank_moments = prefix[flank:] - prefix[:-flank]
    half = flank // 2
    count = flank_moments[:, 0]
    first = prefix[half : half + len(count), 0] - prefix[: len(count), 0]
    covered = (
        (count >= config.minimum_observations)
        & (first > 0)
        & (first < count)
        & ((available[flank:] - available[:-flank]) / flank >= config.minimum_price_coverage)
    )
    # Even the narrowest plateau and its two flanks occupy three full widths.
    # With a wider plateau only the offset between these two arrays changes.
    left_count = size - 3 * flank + 1
    right_offset = 2 * flank
    positions = np.arange(left_count, dtype=np.int64)
    left_flank = _at_origin(flank_moments[:left_count], positions + flank)
    right_flank = _at_origin(flank_moments[right_offset:], positions + right_offset - 1)
    left_ok = covered[:left_count] & _directional(left_flank, flank, flank_change, config)
    right_ok = covered[right_offset:] & _directional(right_flank, flank, flank_change, config)
    # Fit the viable starts at every width in a single batch for this interval.
    starts_by_width, stops_by_width = [], []
    for width in range(flank, min(2 * flank, size - 2 * flank + 1), max(1, flank // 4)):
        offset = width - flank
        starts = np.flatnonzero(left_ok[: left_count - offset] & right_ok[offset:]) + flank
        if starts.size:
            starts_by_width.append(starts)
            stops_by_width.append(starts + width)
    if not starts_by_width:
        return []
    s, e = np.concatenate(starts_by_width), np.concatenate(stops_by_width)
    lengths = e - s
    a, b = s - flank, e + flank
    next_gap = np.searchsorted(gap_ends, a, side="right")
    count = prefix[e, 0] - prefix[s, 0]
    first = prefix[s + lengths // 2, 0] - prefix[s, 0]
    eligible = (
        (gap_starts[next_gap] >= b)
        & (count >= config.minimum_observations)
        & (first > 0)
        & (first < count)
        & ((available[e] - available[s]) / lengths >= config.minimum_price_coverage)
    )
    if not eligible.any():
        return []
    s, e = s[eligible], e[eligible]
    a, b = a[eligible], b[eligible]
    left = _Sums(*(field[a] for field in left_flank))
    right_index = e - right_offset
    right = _Sums(*(field[right_index] for field in right_flank))
    mid = _sums(prefix, s, e, s)
    all_points = _sums(prefix, a, b, s)

    # The joined alternative has a shared intercept and two disjoint hinge columns.
    # Slopes are fitted to actual execution timestamps, including on sparse price grids.
    n = np.maximum(all_points.n, 1)
    ll = left.xx - left.x**2 / n
    rr = right.xx - right.x**2 / n
    lr = -left.x * right.x / n
    ly = left.xy - left.x * all_points.y / n
    ry = right.xy - right.x * all_points.y / n
    det = ll * rr - lr**2
    slope_left = _divide(rr * ly - lr * ry, det)
    slope_right = _divide(ll * ry - lr * ly, det)
    explained = slope_left * ly + slope_right * ry
    xx, xy, yy = all_points.centered()
    noise_sq = np.maximum(0, yy - explained) / n
    gain = (explained - _divide(xy**2, xx)) / (noise_sq + floor_sq) / math.log(size)
    mxx, mxy, _ = mid.centered()
    center_slope = np.abs(_divide(mxy, mxx))
    candidates = np.flatnonzero(
        (det > 0) & (gain > 0) & (4 * center_slope < np.minimum(slope_left, slope_right))
    )
    if not candidates.size:
        return []
    candidate_starts, candidate_ends = s[candidates], e[candidates]
    sustained = _directional(
        _sums(prefix, 0, candidate_starts, 0), candidate_starts, minimum_change, config
    )
    sustained &= _directional(
        _sums(prefix, candidate_ends, size, candidate_ends),
        size - candidate_ends,
        minimum_change,
        config,
    )

    selected = candidates[sustained]
    if not selected.size:
        return []
    starts, stops = s[selected], e[selected]
    movement = center_slope[selected] * (stops - starts - 1)
    tick = np.zeros(len(selected))
    if tick_size is not None:
        center_price_log = origin + sign * _divide(mid.y[selected], mid.n[selected])
        tick = np.logaddexp(0, math.log(tick_size) - center_price_log)
    found = map(
        _Candidate,
        starts.tolist(),
        stops.tolist(),
        gain[selected].tolist(),
        movement.tolist(),
        map(math.sqrt, noise_sq[selected].tolist()),
        tick.tolist(),
        strict=True,
    )
    return sorted(found, key=lambda c: (c.stop, c.start))


def _separated(candidates: list[_Candidate], gap: int) -> list[_Candidate]:
    """Maximize total support while retaining at least one trend flank between pauses."""
    if (
        candidates
        and candidates[-1].start - gap < candidates[0].stop
        and all(item.start - gap < candidates[0].stop for item in candidates)
    ):
        # Even the latest start conflicts with the earliest end. The recurrence
        # can retain just the first candidate with the greatest positive gain.
        winner = max(candidates, key=lambda item: item.gain)
        return [winner] if winner.gain > 0 else []
    ends = [item.stop for item in candidates]
    best = [0.0] * (len(ends) + 1)
    predecessor = [-1] * len(ends)
    for i, item in enumerate(candidates):
        preceding = bisect_right(ends, item.start - gap, 0, i)
        take = best[preceding] + item.gain
        if take > best[i]:
            best[i + 1] = take
            predecessor[i] = preceding
        else:
            best[i + 1] = best[i]
    selected = []
    count = len(ends)
    while count:
        i = count - 1
        if predecessor[i] < 0:
            count -= 1
        else:
            selected.append(candidates[i])
            count = predecessor[i]
    return selected[::-1]


@dataclass(frozen=True)
class PauseScan:
    """Fitted windows for comparing report policies on the same observed price path."""

    rows: Sequence[Observation]
    config: AnalysisConfig
    trends: list[tuple[DirectionSpan, list[_Candidate]]]

    def select(
        self,
        *,
        absolute_limit: bool = True,
        multiple: bool = True,
        gain_multiplier: float = 4.0,
        absolute_multiplier: float = 1.0,
    ) -> tuple[TrendPause, ...]:
        """Select windows by support and, optionally, by drift against noise and tick size."""
        if any(not math.isfinite(v) or v <= 0 for v in (gain_multiplier, absolute_multiplier)):
            raise ValueError("Pause thresholds must be positive and finite")
        maximum_drift = math.log1p(self.config.minimum_relative_change) / 2
        pauses = []
        for interval, candidates in self.trends:
            eligible = []
            for item in candidates:
                if not item.gain > gain_multiplier:
                    continue
                if absolute_limit:
                    noise_limit = absolute_multiplier * max(self.config.noise_floor, item.noise)
                    limit = max(item.tick, min(maximum_drift, noise_limit))
                    if not item.movement <= limit:
                        continue
                eligible.append(item)
            if not eligible:
                continue
            selected = (
                _separated(eligible, self.config.min_duration)
                if multiple
                else [max(eligible, key=lambda item: item.gain)]
            )
            direction = interval.direction
            assert direction is not None
            for item in selected:
                start, stop = interval.start + item.start, interval.start + item.stop
                # Every selected window contains execution evidence in both halves.
                first = next(
                    p
                    for i in range(start, stop)
                    if (p := _execution_price(self.rows[i])) is not None
                )
                last = next(
                    p
                    for i in range(stop - 1, start - 1, -1)
                    if (p := _execution_price(self.rows[i])) is not None
                )
                change = 100 * ((last - first) / first)
                pauses.append(
                    TrendPause(start, stop, direction, change if math.isfinite(change) else None)
                )
        return tuple(pauses)


def scan_trend_pauses(
    rows: Sequence[Observation],
    intervals: Sequence[DirectionSpan],
    config: AnalysisConfig,
    *,
    tick_size: float | None = None,
) -> PauseScan:
    """Scan the original grid once, so alternative thresholds can share the same observations."""
    if not rows or any(
        row.step != i or row.instrument_id != rows[0].instrument_id for i, row in enumerate(rows)
    ):
        raise ValueError("Pause detection requires the complete ordered grid of one instrument")
    validate_interval_grid(tuple(intervals), rows[0].instrument_id, len(rows))
    if tick_size is not None and (not math.isfinite(tick_size) or tick_size <= 0):
        raise ValueError("The declared tick must be positive and finite")
    return scan_validated_trends(rows, intervals, config, tick_size=tick_size)


def scan_validated_trends(
    rows: Sequence[Observation],
    intervals: Sequence[DirectionSpan],
    config: AnalysisConfig,
    *,
    tick_size: float | None = None,
    minimum_log_movement: float | None = None,
) -> PauseScan:
    """Scan an ordered grid and its already validated interval partition."""
    if minimum_log_movement is None:
        minimum_log_movement = math.log1p(config.minimum_relative_change)
    trends = []
    for interval in intervals:
        if (
            interval.direction in (Direction.GROWTH, Direction.DECLINE)
            and interval.stop - interval.start >= 3 * config.min_duration
        ):
            windows = _candidates(
                rows[interval.start : interval.stop],
                interval.direction,
                config,
                tick_size,
                minimum_log_movement,
            )
            trends.append((interval, windows))
    return PauseScan(rows, config, trends)


def find_trend_pauses(
    rows: Sequence[Observation],
    intervals: Sequence[DirectionSpan],
    config: AnalysisConfig,
    *,
    tick_size: float | None = None,
    absolute_limit: bool = True,
    multiple: bool = True,
    gain_multiplier: float = 4.0,
    absolute_multiplier: float = 1.0,
) -> tuple[TrendPause, ...]:
    """Find half-open execution-price plateaus within decoded trends on one instrument."""
    return scan_trend_pauses(rows, intervals, config, tick_size=tick_size).select(
        absolute_limit=absolute_limit,
        multiple=multiple,
        gain_multiplier=gain_multiplier,
        absolute_multiplier=absolute_multiplier,
    )
