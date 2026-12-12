"""Retrospective log-linear segmentation and duration-constrained decoding."""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import pairwise, permutations
from sys import float_info

import numpy as np
from numpy.typing import NDArray

from regimex.annotation_plateaus import turning_plateau
from regimex.contracts import Observation
from regimex.directions import (
    DECODER_VERSION as DECODER_VERSION,
)
from regimex.directions import (
    DIRECTION_NAMES,
    DIRECTION_POLICY,
    DIRECTION_POLICY_4_0,
    DIRECTION_POLICY_4_1,
    DIRECTION_POLICY_4_2,
    EXACT_DECODER_VERSION,
    PREVIOUS_DIRECTION_POLICY,
    AnalysisConfig,
    AnnotationGrid,
    AutomaticPolicy,
    Direction,
    DirectionAnnotations,
    DirectionInterval,
    DirectionSpan,
    IntervalStatus,
    ObservationAvailability,
    instrument_observations,
    is_exchange_direction_policy,
    observation_availability,
    observation_blocks,
    summarize_interval,
    validate_interval_partition,
)
from regimex.duration_decoder import coverage_balance, minimum_cost_path
from regimex.observation_availability import known_no_executions

# Keep a batch's candidate scores under 512 KiB unless one endpoint alone needs more.
_DECODER_COST_BUFFER_ELEMENTS = 65_536
_MIN_DECODER_PROBABILITY = 1e-12


def eligible_mask(
    observations: tuple[Observation, ...], config: AnalysisConfig
) -> NDArray[np.bool_]:
    mask = np.zeros(len(observations), dtype=np.bool_)
    for start, stop, status in observation_blocks(observations, config):
        mask[start:stop] = status == "observed"
    return mask


def _fit(
    values: NDArray[np.float64], policy: AutomaticPolicy = DIRECTION_POLICY
) -> tuple[float, float]:
    """Return the slope and R² of the best fit within a piece.

    Allowing a separate intercept on each side of a level change keeps that
    change from counting as sustained movement.
    """
    known = np.isfinite(values)
    x = np.flatnonzero(known).astype(np.float64)
    y = values[known]
    if len(y) < 2:
        return 0.0, 0.0
    x -= np.mean(x)
    y = y - np.mean(y)
    moments = np.array([[x @ x, y @ y, x @ y]])
    legacy = policy == PREVIOUS_DIRECTION_POLICY
    xx0, yy0, xy0 = moments[0]
    tolerance = 64 * np.finfo(np.float64).eps * (max(yy0, 1e-18) if legacy else yy0)
    # All candidate residuals are nonnegative. A single line already within
    # the tie tolerance of zero wins even against a perfect two-intercept fit.
    if len(y) >= 4 and yy0 - xy0 * xy0 / xx0 > tolerance:
        prefix = np.vstack(
            (np.zeros((1, 5)), np.column_stack((x, y, x * x, y * y, x * y)).cumsum(axis=0))
        )
        # Two observed prices per side let us distinguish a slope from a level change.
        counts = np.arange(2, len(y) - 1, dtype=np.float64)
        left = prefix[2:-2]
        right = prefix[-1] - left
        centered = []
        for sums, count in ((left, counts), (right, len(y) - counts)):
            sx, sy, sxx, syy, sxy = sums.T
            centered.append(
                np.column_stack(
                    (sxx - sx * sx / count, syy - sy * sy / count, sxy - sx * sy / count)
                )
            )
        moments = np.vstack((moments, centered[0] + centered[1]))
    xx = np.maximum(moments[:, 0], np.finfo(np.float64).tiny)
    yy = np.maximum(moments[:, 1], 0.0)
    xy = moments[:, 2]
    errors = np.maximum(0.0, yy - xy * xy / xx)
    # Prefer the simpler line when improvement is only numerical roundoff.
    best = int(np.flatnonzero(errors <= errors.min() + tolerance)[0])
    if best and policy in (DIRECTION_POLICY_4_2, DIRECTION_POLICY):
        # A second intercept can fit ordinary noise, especially when its location
        # is chosen using the same prices. Require a gain above residual noise.
        threshold = 3 * math.log(len(y)) * errors[best] / len(y)
        if errors[0] - errors[best] <= threshold:
            best = 0
    if best and policy == DIRECTION_POLICY:
        # A large level shift can bury the much smaller within-level variance
        # in the prefix-sum differences. Recenter only the chosen fit directly.
        cut = best + 1  # Candidate 1 has two independent prices on the left.
        for side in (slice(None, cut), slice(cut, None)):
            x[side] -= x[side].mean()
            y[side] -= y[side].mean()
        xx[best], yy[best], xy[best] = x @ x, y @ y, x @ y
    slope = float(xy[best] / xx[best])
    variance_floor = 1e-18 if legacy else tolerance
    r_squared = (
        min(1.0, max(0.0, slope**2 * xx[best] / yy[best])) if yy[best] > variance_floor else 0.0
    )
    return slope, r_squared


def _split_penalty(weight: float, size: int, noise: float) -> float:
    log_size = math.log(size)
    try:
        penalty = weight * log_size * noise**2
    except OverflowError:
        penalty = math.inf
    if 0 < penalty < math.inf:
        return penalty
    # A small weight can offset a noise variance too large to represent on its
    # own. Combine the exponents before rounding the product to float64.
    coefficient, exponent = math.frexp(weight)
    scale, shift = math.frexp(noise)
    try:
        return math.ldexp(coefficient * log_size * scale * scale, exponent + 2 * shift)
    except OverflowError:
        return math.inf


def _partition_with_at_most_one_split(
    steps: NDArray[np.int64],
    width: int,
    limits: NDArray[np.int64],
    penalty: float,
    fit_errors: Callable[[NDArray[np.int64], NDArray[np.int64]], NDArray[np.float64]],
) -> list[tuple[int, int]] | None:
    # All piece errors are nonnegative. One split costs at least one penalty,
    # two splits at least two. Keep the original addition order and earliest
    # predecessor on a tie, including ties rounded into equality.
    if limits[-1] <= 0:
        return None
    size = len(steps) - 1
    zero, last = steps[:1], steps[-1:]
    whole = float((-penalty + fit_errors(zero, last)[0]) + penalty)
    if whole <= penalty:
        return [(0, size)]
    splits = steps[width : limits[-1]]
    splits = splits[limits[splits] > 0]
    if not len(splits):
        return None
    left_cost = (-penalty + fit_errors(zero, splits)) + penalty
    options = (left_cost + fit_errors(splits, last)) + penalty
    best = int(options.argmin())
    if min(whole, options[best]) >= penalty + penalty:
        return None
    if whole <= options[best]:
        return [(0, size)]
    cut = int(splits[best])
    return [(0, cut), (cut, size)]


def _fit_pruning_slack(centered: NDArray[np.float64], minimum_count: int, penalty: float) -> float:
    """Keep possible ties when comparing a line fit to two independently fitted lines."""
    # Prefix subtraction can lose precision for short spans far from the origin.
    # The moment and cost bounds for this comparison are in AnnotationPruning.lean.
    size = len(centered)
    if size > 4096:
        return math.inf
    scale = max(float(np.max(np.abs(centered))), float_info.epsilon)
    return 2048 * float_info.epsilon * (size**3 * scale**2 / minimum_count + penalty)


def _pieces(
    values: NDArray[np.float64],
    config: AnalysisConfig,
    *,
    price_coverage: NDArray[np.bool_] | None = None,
) -> list[tuple[int, int]]:
    """Choose piece boundaries by minimizing line-fit error plus a penalty per split."""
    size = len(values)
    if size < 2 * config.min_duration:
        return [(0, size)]
    known = np.isfinite(values)
    observed = values[known]
    covered = known if price_coverage is None else price_coverage
    covered_count = int(np.count_nonzero(covered))
    if (
        len(observed) < config.minimum_observations
        or covered_count / size < config.minimum_price_coverage
    ):
        raise ValueError(
            "eligible observations cannot be partitioned with the configured constraints"
        )
    # Two pieces need disjoint execution evidence. A flat path already attains
    # zero error with one piece, which wins any tie with a split path.
    if len(observed) < 2 * config.minimum_observations or np.all(observed == observed[0]):
        return [(0, size)]
    x = np.arange(size, dtype=np.float64)
    y = np.where(known, values - observed[0], 0.0)
    prefix = [
        np.concatenate((np.zeros(1), np.cumsum(array)))
        for array in (known, x * known, x * x * known, y, y * y, x * y)
    ]
    coverage = prefix[0] if price_coverage is None else np.r_[0, np.cumsum(covered)]
    returns = np.diff(values)
    returns = returns[np.isfinite(returns)]
    scale = config.noise_floor
    if len(returns):
        scale = max(scale, 1.4826 * float(np.median(np.abs(returns - np.median(returns)))))
    penalty = _split_penalty(config.boundary_penalty, size, scale)
    if math.isinf(penalty):
        return [(0, size)]
    steps = np.arange(size + 1)
    width = max(config.min_duration, config.minimum_observations)
    # For dense execution evidence the count difference is exactly the length.
    if len(observed) == size:
        limits = steps - width + 1
    else:
        limits = np.minimum(
            steps - width + 1,
            prefix[0].searchsorted(prefix[0] - config.minimum_observations, side="right"),
        )
    complete_prices = covered_count == size

    def fit_errors(
        starts: slice | NDArray[np.int64], stops: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        count, sx, sxx, sy, syy, sxy = (a[stops] - a[starts] for a in prefix)
        count = np.maximum(count, 1)
        xx = sxx - sx**2 / count
        xy = sxy - sx * sy / count
        yy = syy - sy**2 / count
        error: NDArray[np.float64] = np.maximum(0.0, yy - xy**2 / np.maximum(xx, 1e-12))
        if not complete_prices:
            enough_prices = (coverage[stops] - coverage[starts]) / (
                stops - steps[starts]
            ) >= config.minimum_price_coverage
            np.copyto(error, np.inf, where=~enough_prices)
        return error

    simple = _partition_with_at_most_one_split(steps, width, limits, penalty, fit_errors)
    if simple is not None:
        return simple

    cost = np.full(size + 1, np.inf)
    cost[0] = -penalty
    previous = np.full(size + 1, -1, dtype=np.int64)
    # Endpoints within one minimum duration cannot depend on one another.
    # Keep each matrix of fit moments within 64 KiB, even for long exports.
    first = int(limits.searchsorted(1))
    # With a known carried price, neighboring starts can have identical fit
    # moments. Keep the earliest such start when their prefix costs also match:
    # it qualifies for every duration and wins ties in the original recurrence.
    sparse_starts = complete_prices and 2 * prefix[0][-1] <= size
    retained = np.empty(size + 1, dtype=np.int64) if sparse_starts else None
    retained_count = 1
    if retained is not None:
        retained[0] = 0
    earliest = next_earliest = 0
    # With all prices covered, duration and execution counts can only increase.
    prune_after = first if complete_prices else size + 1
    minimum_count = max(config.minimum_observations, width - (size - len(observed)))
    slack = _fit_pruning_slack(y, minimum_count, penalty)
    while first <= size:
        if first >= prune_after:
            earliest = next_earliest
        if retained is None:
            max_starts = limits[min(size, first + width - 1)] - earliest
        else:
            offset = int(retained[:retained_count].searchsorted(earliest))
            max_starts = retained_count - offset
        batch_size = min(width, max(1, 8192 // max_starts))
        stops = steps[first : first + batch_size]
        limit = limits[stops[-1]]
        candidates: slice | NDArray[np.int64] = slice(earliest, limit)
        starts = steps[candidates]
        if retained is not None:
            earlier = retained[offset:retained_count]
            candidates = starts = earlier[: earlier.searchsorted(limit)]
        error = fit_errors(candidates, stops[:, None])
        options = (cost[candidates] + error) + penalty
        np.copyto(options, np.inf, where=starts >= limits[stops, None])
        best = np.argmin(options, axis=1)
        cost[stops] = options[np.arange(len(stops)), best]
        previous[stops] = starts[best]
        if first >= prune_after:
            # A single line through a longer span cannot beat separate fits on
            # either side of first. Once first itself is a legal cut, any start
            # already behind by more than one extra penalty can never win again.
            # Drop only a contiguous prefix so dense moments remain cheap slices.
            keep = options[0] <= (cost[first] + penalty) + slack
            next_earliest = int(starts[keep.argmax()])
            prune_after = int(limits.searchsorted(first, side="right"))
        if retained is not None:
            distinct = stops[known[stops - 1] | (cost[stops] != cost[stops - 1])]
            retained[retained_count : retained_count + len(distinct)] = distinct
            retained_count += len(distinct)
        first += len(stops)
    if not np.isfinite(cost[-1]):
        raise ValueError(
            "eligible observations cannot be partitioned with the configured constraints"
        )
    result = []
    stop = size
    while stop:
        start = int(previous[stop])
        result.append((start, stop))
        stop = start
    result.reverse()
    return result


@dataclass
class _FittedRun:
    start: int
    stop: int
    sign: int
    log_movement: float


def _fit_prices_without_isolated_prints(
    values: NDArray[np.float64], config: AnalysisConfig
) -> NDArray[np.float64]:
    """Interpolate a single off-level execution only when its neighbors corroborate each other."""
    steps = np.flatnonzero(np.isfinite(values))
    if len(steps) < 5:
        return values
    prices = values[steps]
    returns = np.diff(prices)
    incoming, outgoing = returns[:-1], returns[1:]
    excursion = np.minimum(np.abs(incoming), np.abs(outgoing))
    reverses = (
        (np.signbit(incoming) != np.signbit(outgoing))
        & (excursion > 6 * config.noise_floor)
        & (np.abs(incoming + outgoing) <= excursion / 3)
    )
    if not reverses.any():
        return values
    noise = max(config.noise_floor, 1.4826 * float(np.median(np.abs(returns - np.median(returns)))))
    reverses &= excursion > 6 * noise
    # An alternating sequence provides no independent evidence for which level to keep.
    flagged = np.r_[False, reverses, False]
    isolated = np.flatnonzero(flagged[1:-1] & ~flagged[:-2] & ~flagged[2:]) + 1
    if not len(isolated):
        return values
    left, right = isolated - 1, isolated + 1
    fraction = (steps[isolated] - steps[left]) / (steps[right] - steps[left])
    fitted = values.copy()
    fitted[steps[isolated]] = prices[left] + fraction * (prices[right] - prices[left])
    return fitted


def _directions(
    values: NDArray[np.float64],
    config: AnalysisConfig,
    policy: AutomaticPolicy = DIRECTION_POLICY,
    *,
    price_coverage: NDArray[np.bool_] | None = None,
) -> list[tuple[int, int, Direction]]:
    groups: list[_FittedRun] = []
    minimum_fit = config.minimum_directional_fit
    if policy == DIRECTION_POLICY:
        # Rounding a price ratio near one can cost hundreds of ulps in R²
        # at the default 0.5% movement threshold. Cap the allowance for tiny cutoffs.
        minimum_fit -= min(1024 * float_info.epsilon, minimum_fit * 1e-10)
    for start, stop in _pieces(values, config, price_coverage=price_coverage):
        piece = values[start:stop]
        slope, fit = _fit(piece, policy)
        sign = int(np.sign(slope)) if fit >= minimum_fit else 0
        span = stop - start - 1
        if price_coverage is not None and sign:
            support = np.flatnonzero(np.isfinite(piece))
            span = int(support[-1] - support[0])
        movement = slope * span if sign else 0.0
        if groups and groups[-1].sign == sign:
            groups[-1].stop = stop
            groups[-1].log_movement += movement
        else:
            groups.append(_FittedRun(start, stop, sign, movement))

    # Summing within-piece movement keeps level changes between pieces out of the trend.
    result: list[tuple[int, int, Direction]] = []
    threshold = math.log1p(config.minimum_relative_change)
    if config.version not in ("2.0", "2.1"):
        # A change of quote units can round the same fitted log movement either way.
        threshold -= min(16 * math.ulp(1.0), threshold * 1e-10)
    for group in groups:
        direction = Direction.SIDEWAYS
        if group.sign and abs(group.log_movement) >= threshold:
            direction = Direction.GROWTH if group.sign > 0 else Direction.DECLINE
        if result and result[-1][2] == direction:
            result[-1] = (result[-1][0], group.stop, direction)
        else:
            result.append((group.start, group.stop, direction))
    return result


def _log_prices(rows: tuple[Observation, ...], config: AnalysisConfig) -> NDArray[np.float64]:
    reference = next(row.last_price for row in rows if row.last_price is not None)
    values = np.full(len(rows), np.nan)
    for index, row in enumerate(rows):
        price = row.last_price
        if price is None:
            continue
        if config.version not in ("2.0", "2.1"):
            ratio = price / reference
            # Fall back to separate logs when extreme endpoints lose precision in the ratio.
            if math.isfinite(ratio) and ratio >= float_info.min:
                values[index] = math.log(ratio)
            else:
                values[index] = math.log(price) - math.log(reference)
        else:
            values[index] = math.log(price)
    return values


def _interval(
    rows: tuple[Observation, ...],
    start: int,
    stop: int,
    direction: Direction | None,
    status: str,
    *,
    policy: AutomaticPolicy = DIRECTION_POLICY,
) -> DirectionInterval:
    if status not in {"observed", "no_trades", "insufficient_data"}:
        raise ValueError("unknown availability status")
    return DirectionInterval(
        instrument_id=rows[0].instrument_id,
        start=start,
        stop=stop,
        direction=direction,
        status="observed"
        if status == "observed"
        else ("no_trades" if status == "no_trades" else "insufficient_data"),
        statistics=summarize_interval(rows, start, stop, policy=policy),
    )


def _plateaus(
    rows: tuple[Observation, ...],
    intervals: list[DirectionInterval],
    config: AnalysisConfig,
) -> list[DirectionInterval]:
    from regimex.pause_shape_confirmation import confirm_pauses
    from regimex.trend_pauses import scan_validated_trends

    # These intervals were just fitted on the ordered availability blocks.
    scan = scan_validated_trends(rows, intervals, config)
    pauses = iter(confirm_pauses(scan, "shape-6"))
    pause = next(pauses, None)
    split = []

    known_prefix: list[int] | None = None

    def eligible(start: int, stop: int) -> bool:
        nonlocal known_prefix
        if stop - start < config.min_duration:
            return False
        if known_prefix is None:
            known_prefix = [0]
            for row in rows:
                known_prefix.append(known_prefix[-1] + (row.last_price is not None))
        known = known_prefix[stop] - known_prefix[start]
        return (
            known >= config.minimum_observations
            and known / (stop - start) >= config.minimum_price_coverage
        )

    for interval in intervals:
        start = interval.start
        while pause is not None and pause.start < interval.stop:
            if eligible(start, pause.start) and eligible(pause.stop, interval.stop):
                split.append(_interval(rows, start, pause.start, interval.direction, "observed"))
                split.append(
                    _interval(rows, pause.start, pause.stop, Direction.SIDEWAYS, "observed")
                )
                start = pause.stop
            pause = next(pauses, None)
        split.append(
            interval
            if start == interval.start
            else _interval(rows, start, interval.stop, interval.direction, "observed")
        )

    result: list[DirectionInterval] = []
    for right in split:
        left = result[-1] if result else None
        if (
            left is not None
            and left.direction in (Direction.GROWTH, Direction.DECLINE)
            and right.direction in (Direction.GROWTH, Direction.DECLINE)
            and left.direction != right.direction
        ):
            mid = right.start
            start = max(left.start, mid - 3 * config.min_duration)
            stop = min(right.stop, mid + 3 * config.min_duration)
            block = rows[start:stop]
            signal = _log_prices(block, config)
            signal[[known_no_executions(row) for row in block]] = np.nan
            if left.direction == Direction.DECLINE:
                signal = -signal
            plateau = turning_plateau(signal, mid - start, config)
            if plateau is not None:
                a, b = (start + edge for edge in plateau)
                if eligible(left.start, a) and eligible(a, b) and eligible(b, right.stop):
                    result[-1] = _interval(rows, left.start, a, left.direction, "observed")
                    result.append(_interval(rows, a, b, Direction.SIDEWAYS, "observed"))
                    result.append(_interval(rows, b, right.stop, right.direction, "observed"))
                    continue
        result.append(right)
    return result


def retrospective_intervals(
    rows: tuple[Observation, ...],
    config: AnalysisConfig,
    policy: AutomaticPolicy = DIRECTION_POLICY,
) -> tuple[DirectionInterval, ...]:
    """Label one complete instrument grid using the specified reference policy."""
    return _label_blocks(rows, config, policy, observation_availability(rows, config))


def _has_two_price_changes(rows: tuple[Observation, ...], measured: NDArray[np.bool_]) -> bool:
    # Check the whole block before a split can leave one print on a new level.
    # Comparing the original prices avoids rounding a small tick away in the log.
    prices = (row.last_price for row, known in zip(rows, measured, strict=True) if known)
    changed = False
    for previous, current in pairwise(prices):
        if previous != current:
            if changed:
                return True
            changed = True
    return False


def _label_blocks(
    rows: tuple[Observation, ...],
    config: AnalysisConfig,
    policy: AutomaticPolicy,
    availability: ObservationAvailability,
) -> tuple[DirectionInterval, ...]:
    if not is_exchange_direction_policy(policy):
        raise ValueError("Choose a supported retrospective direction policy")
    intervals = []
    execution_aware = policy in (
        DIRECTION_POLICY_4_0,
        DIRECTION_POLICY_4_1,
        DIRECTION_POLICY_4_2,
        DIRECTION_POLICY,
    )
    no_executions = (
        np.frombuffer(availability.no_executions, dtype=np.bool_)
        if availability.no_executions is not None
        else None
    )
    for start, stop, status in availability.blocks:
        if status != "observed":
            intervals.append(_interval(rows, start, stop, None, status, policy=policy))
            continue
        if (
            execution_aware
            and no_executions is not None
            and stop - start - np.count_nonzero(no_executions[start:stop])
            < config.minimum_observations
        ):
            # Even if all possible executions have prices, there is too little
            # evidence to fit a directional slope.
            intervals.append(
                _interval(rows, start, stop, Direction.SIDEWAYS, status, policy=policy)
            )
            continue
        block = rows[start:stop]
        values = _log_prices(block, config)
        coverage = None
        if execution_aware:
            # A carried close is a known price but gives no new evidence about a slope.
            coverage = np.isfinite(values)
            if no_executions is None:
                values[[known_no_executions(row) for row in block]] = np.nan
            else:
                values[no_executions[start:stop]] = np.nan
            measured = np.isfinite(values)
            if np.count_nonzero(measured) < config.minimum_observations or (
                policy == DIRECTION_POLICY and not _has_two_price_changes(block, measured)
            ):
                intervals.append(
                    _interval(rows, start, stop, Direction.SIDEWAYS, status, policy=policy)
                )
                continue
            if policy in (DIRECTION_POLICY_4_1, DIRECTION_POLICY_4_2, DIRECTION_POLICY):
                values = _fit_prices_without_isolated_prints(values, config)
        for left, right, direction in _directions(values, config, policy, price_coverage=coverage):
            intervals.append(
                _interval(rows, start + left, start + right, direction, status, policy=policy)
            )
    if execution_aware and any(
        i.direction in (Direction.GROWTH, Direction.DECLINE) for i in intervals
    ):
        intervals = _plateaus(rows, intervals, config)
    return tuple(intervals)


def annotate(
    experiment: AnnotationGrid,
    config: AnalysisConfig | None = None,
    *,
    policy: AutomaticPolicy = DIRECTION_POLICY,
) -> DirectionAnnotations:
    """Label sustained price movements in each instrument's available blocks."""
    config = config or AnalysisConfig()
    intervals: list[DirectionInterval] = []
    for instrument_rows in instrument_observations(experiment).values():
        if len(instrument_rows) != experiment.step_count:
            raise ValueError("observations must cover the complete grid")
        rows = tuple(instrument_rows)
        availability = observation_availability(rows, config)
        labeled = _label_blocks(rows, config, policy, availability)
        # _label_blocks derives statistics from these rows. Imported annotations
        # recompute them in validate_for; the partition checks apply to both.
        validate_interval_partition(labeled, rows, availability.blocks, config)
        intervals.extend(labeled)
    return DirectionAnnotations(
        experiment_id=experiment.experiment_id,
        policy=policy,
        policy_config=config.model_dump(mode="json"),
        intervals=tuple(intervals),
    )


def _always_eligible_after(
    known: NDArray[np.int64], minimum: int, config: AnalysisConfig
) -> NDArray[np.int64]:
    """For each start, find an end after which all longer intervals meet the constraints."""
    steps = np.arange(len(known), dtype=np.int64)
    if known[-1] == steps[-1]:
        return steps + max(minimum, config.minimum_observations)
    if config.minimum_price_coverage == 1:
        # A start before the last missing quote can never qualify at every
        # later end. After that gap the prefix count grows once per step.
        after_gap = int(np.flatnonzero(known[1:] == known[:-1])[-1]) + 1
        enough = np.minimum(steps + config.minimum_observations, len(known))
        enough[:after_gap] = len(known)
        return np.maximum(steps + minimum, enough)
    enough_prices = np.searchsorted(known, known + config.minimum_observations)
    balance = coverage_balance(known, config.minimum_price_coverage)
    suffix_minimum = np.minimum.accumulate(balance[::-1])[::-1]
    enough_coverage = np.searchsorted(suffix_minimum, balance)
    return np.maximum(np.maximum(steps + minimum, enough_prices), enough_coverage)


def _competitive_starts(
    candidates: NDArray[np.int64],
    previous_cost: NDArray[np.float64],
    cumulative: NDArray[np.float64],
    eligible_after: NDArray[np.int64],
    stop: int,
    penalty: float,
    roundoff: float,
) -> NDArray[np.int64]:
    # For a fixed class and end, all starts add the same end cost and switch penalty.
    # The unsplit prefix is eligible whenever a partition of it is eligible.
    # A split already eligible at every future end is also a permanent competitor.
    offsets = previous_cost.take(candidates, axis=1) - cumulative.take(candidates, axis=1)
    permanent = eligible_after[candidates] <= stop
    best = offsets.min(axis=1, where=permanent[None, :], initial=-penalty)
    keep = (offsets <= best[:, None] + roundoff).any(axis=0)
    return candidates[keep]


def _pointwise_path_is_optimal(
    losses: NDArray[np.float64],
    known: NDArray[np.int64] | None,
    boundaries: NDArray[np.int64],
    config: AnalysisConfig,
    tolerance: float,
) -> bool:
    lengths = np.diff(boundaries)
    if np.any(lengths < max(config.min_duration, config.minimum_observations)):
        return False
    if known is not None:
        counts = np.diff(known[boundaries])
        if np.any(counts < config.minimum_observations) or np.any(
            counts / lengths < config.minimum_price_coverage
        ):
            return False
    ordered = np.sort(losses, axis=1)
    margins = ordered[:, 1] - ordered[:, 0]
    if margins.min() <= tolerance:
        return False
    # A path that visits the winning label in every run must switch at least
    # as often. Missing a run can save at most its two neighboring switches,
    # but sacrifices at least the sum of its pointwise margins.
    smallest_run_gap = float(np.add.reduceat(margins, boundaries[:-1]).min())
    return (smallest_run_gap - tolerance) / 2 > config.decoder_switch_penalty


def _possible_switches(
    losses: NDArray[np.float64],
    known: NDArray[np.int64],
    changes: NDArray[np.int64],
    config: AnalysisConfig,
    minimum: int,
    tolerance: float,
) -> NDArray[np.int64]:
    """Keep every boundary that can beat a feasible path, including numerical ties."""
    size = len(losses)
    penalty = config.decoder_switch_penalty
    if config.decoder_version == EXACT_DECODER_VERSION:
        # Keep the cheap screen independent of summation order. On at most
        # 4096 rows with losses < 28, the sums below are exact multiples of
        # 2^-32 in binary64. Rounding down one loss and at most one switch per
        # step costs less than 2 * size units, even for an optimal path.
        if penalty >= math.ceil(-math.log(_MIN_DECODER_PROBABILITY)) * size:
            return np.empty(0, dtype=np.int64)
        unit = 2.0**-32
        losses = np.floor(losses / unit) * unit
        penalty = math.floor(penalty / unit) * unit
        tolerance = 2 * size * unit
    width = max(minimum, config.minimum_observations)
    # Subtract the unconstrained best loss at each step. The remaining loss and
    # switch penalties are nonnegative, so any feasible path gives an upper bound.
    regret = np.vstack(
        (
            np.zeros((1, losses.shape[1])),
            np.cumsum(losses - losses.min(axis=1, keepdims=True), axis=0),
        )
    )
    bound = regret[-1].min()
    cuts = [0]
    for boundary in changes:
        if boundary - cuts[-1] >= width and size - boundary >= width:
            cuts.append(int(boundary))
    cuts.append(size)
    if len(cuts) > 2:
        counts = np.diff(known[cuts])
        if np.all(
            (counts >= config.minimum_observations)
            & (counts / np.diff(cuts) >= config.minimum_price_coverage)
        ):
            costs = np.diff(regret[cuts], axis=0)
            labels = costs.argmin(axis=1)
            switches = np.count_nonzero(labels[1:] != labels[:-1])
            if not switches or penalty <= bound / switches:
                bound = min(bound, costs.min(axis=1).sum() + penalty * switches)

    # A switch has two different classes on its flanks for at least width steps.
    # Even granting perfect predictions elsewhere, those costs and one switch
    # must fit within the bound. Check this necessary condition for all positions.
    positions = np.arange(width, size - width + 1, dtype=np.int64)
    left = regret[positions] - regret[positions - width]
    right = regret[positions + width] - regret[positions]
    best = np.full(len(positions), np.inf)
    for previous_label, next_label in permutations(range(losses.shape[1]), 2):
        np.minimum(best, left[:, previous_label] + right[:, next_label], out=best)
    cutoff = (bound - penalty) + tolerance
    keep: NDArray[np.bool_] = best <= cutoff
    if len(cuts) > 3 and penalty > 0:
        # A window straddling a change pays either its cheapest constant-class
        # regret or at least one switch. Charge only whole, disjoint windows
        # outside both mandatory flanks; switches on their edges cost nothing here.
        changes_in_path = np.asarray(cuts[1:-1])
        edges = np.r_[0, (changes_in_path[:-1] + changes_in_path[1:]) // 2, size]
        cheapest = np.diff(regret[edges], axis=0).min(axis=1)
        fees = np.r_[0.0, np.minimum(cheapest, penalty).cumsum()]
        before = edges.searchsorted(positions - width, side="right") - 1
        after = edges.searchsorted(positions + width)
        best += fees[before] + (fees[-1] - fees[after])
        # Profile 2.2 subtracts rounded prefixes and makes at most size further
        # additions. A second allowance is conservative for either profile.
        keep &= best <= cutoff + tolerance
    return positions[keep]


def _decode_block(
    probabilities: NDArray[np.float64],
    known: NDArray[np.int64] | None,
    config: AnalysisConfig,
) -> list[tuple[int, int, Direction]]:
    size = len(probabilities)
    label_count = len(DIRECTION_NAMES)
    # Each step supplies at most one observation. This stronger spacing also
    # makes more endpoints independent when the count exceeds the duration.
    minimum = max(min(size, config.min_duration), config.minimum_observations)
    price_count = size if known is None else int(known[-1])
    if (
        price_count < config.minimum_observations
        or price_count / size < config.minimum_price_coverage
    ):
        raise ValueError("scores cannot be decoded with the observation constraints")
    # A path has at most size segments. Cover the rounding error of the original
    # prefix sums, path additions, and regret bounds before excluding any switch.
    maximum_cost = max(-math.log(_MIN_DECODER_PROBABILITY) * size, config.decoder_switch_penalty)
    tolerance = 64 * float_info.epsilon * size * maximum_cost
    exact = config.decoder_version == EXACT_DECODER_VERSION
    winners = probabilities.argmax(axis=1)
    changes = np.flatnonzero(winners[:-1] != winners[1:]) + 1
    unsplit = not len(changes) and config.decoder_switch_penalty > tolerance
    if not exact and not len(changes):
        winner = int(winners[0])
        first = probabilities[0]
        if unsplit:
            # A probability margin lower-bounds the log-loss margin. If an earlier
            # class could tie in the cumulative sums, use their original arithmetic.
            if winner == 0 or first[winner] - first[:winner].max() > tolerance:
                return [(0, size, Direction(DIRECTION_NAMES[winner]))]
        else:
            # With a tiny or zero switch penalty, require a strict margin at
            # every step. Clipping a tiny alternative still costs at least this gap.
            rival = max(probabilities[:, i].max() for i in range(label_count) if i != winner)
            if probabilities[:, winner].min() - max(rival, _MIN_DECODER_PROBABILITY) > tolerance:
                return [(0, size, Direction(DIRECTION_NAMES[winner]))]
    losses = -np.log(np.maximum(probabilities, _MIN_DECODER_PROBABILITY))
    if exact:
        # A class minimizing every step needs no switches, even when the first
        # argmax changes between rows that tie on different subsets of classes.
        common = np.flatnonzero((losses == losses.min(axis=1, keepdims=True)).all(axis=0))
        if len(common):
            return [(0, size, Direction(DIRECTION_NAMES[common[0]]))]
    can_split = size >= 2 * minimum and price_count >= 2 * config.minimum_observations
    if can_split and len(changes):
        boundaries = np.r_[0, changes, size]
        if _pointwise_path_is_optimal(losses, known, boundaries, config, tolerance):
            return [
                (int(start), int(stop), Direction(DIRECTION_NAMES[winners[start]]))
                for start, stop in pairwise(boundaries)
            ]
    if exact:
        possible = None
        if can_split:
            counts = known if known is not None else np.arange(size + 1, dtype=np.int64)
            possible = _possible_switches(losses, counts, changes, config, minimum, tolerance)
        return minimum_cost_path(losses, known, minimum, config, possible)
    cumulative = np.vstack((np.zeros((1, label_count)), np.cumsum(losses, axis=0))).T.copy()
    if unsplit or not can_split:
        return [(0, size, Direction(DIRECTION_NAMES[int(cumulative[:, -1].argmin())]))]
    all_prices_known = known is None
    if known is None:
        known = np.arange(size + 1, dtype=np.int64)
    possible = _possible_switches(losses, known, changes, config, minimum, tolerance)
    if not len(possible):
        return [(0, size, Direction(DIRECTION_NAMES[int(cumulative[:, -1].argmin())]))]
    sparse = 2 * len(possible) < size
    grid = np.r_[0, possible, size] if sparse else np.arange(size + 1)
    eligible_after = _always_eligible_after(known, minimum, config) if len(grid) >= 256 else None
    if sparse:
        known = known[grid]
        cumulative = cumulative.take(grid, axis=1)
        if eligible_after is not None:
            # Candidate indices are compressed. Their deadlines stay in original steps.
            eligible_after = eligible_after[grid]
    starts = np.zeros((len(grid), label_count), dtype=np.int64)
    # At each possible split, cache the cheapest predecessor distinct from the
    # next label. Its cost and class are independent of the end of the new interval.
    previous_cost = np.full((label_count, len(grid)), np.inf)
    previous_label = np.zeros((label_count, len(grid)), dtype=np.int64)
    steps = np.arange(len(grid))
    classes = np.arange(label_count)
    retained = steps[:0]
    # The offset comparison reassociates two additions and a subtraction. All finite
    # prefix optima are bounded above by the unsplit cost. Keep near-ties and score
    # them in the original arithmetic and start order below.
    roundoff = (
        32
        * float_info.epsilon
        * max(1.0, float(cumulative[:, -1].max()), config.decoder_switch_penalty)
    )
    # Each split precedes its endpoint by at least minimum steps. Endpoints within
    # that distance share only already-computed predecessors and can run together.
    first_candidate = int(grid.searchsorted(minimum))
    first_stop = next_candidate = first_candidate
    while first_stop < len(grid):
        independent_end = (
            int(grid.searchsorted(grid[first_stop] + minimum))
            if sparse
            else min(first_stop + minimum, len(grid))
        )
        max_candidates = (
            first_stop if eligible_after is None else len(retained) + first_stop - next_candidate
        )
        batch_size = max(1, _DECODER_COST_BUFFER_ELEMENTS // (label_count * max(1, max_candidates)))
        end = min(first_stop + batch_size, independent_end)
        stops = steps[first_stop:end]
        stop_positions = grid[first_stop:end]
        known_at_stop = known[first_stop:end]
        end_cost = cumulative[:, first_stop:end].T
        cost = end_cost.copy()
        if not all_prices_known:
            eligible = (known_at_stop >= config.minimum_observations) & (
                known_at_stop / stop_positions >= config.minimum_price_coverage
            )
            cost[~eligible] = np.inf
        limit = (
            int(grid.searchsorted(stop_positions[-1] - minimum, side="right"))
            if sparse
            else end - minimum
        )
        candidates: slice | NDArray[np.int64] = slice(first_candidate, limit)
        candidate_steps = steps[candidates]
        if eligible_after is not None and len(candidate_steps):
            retained = _competitive_starts(
                np.concatenate((retained, steps[next_candidate:limit])),
                previous_cost,
                cumulative,
                eligible_after,
                int(grid[first_stop]),
                config.decoder_switch_penalty,
                roundoff,
            )
            # On dense ties the contiguous exhaustive scan is cheaper. Recompute this
            # batch with its full candidate count so the same memory bound still applies.
            if len(retained) >= 128 and 2 * len(retained) >= len(candidate_steps):
                eligible_after = None
                continue
            candidates = candidate_steps = retained
            next_candidate = limit
        row = steps[: len(stops)]
        if len(candidate_steps):
            lengths = stop_positions[:, None] - (grid[candidates] if sparse else candidate_steps)
            if all_prices_known:
                sufficient = lengths >= minimum
            else:
                counts = known_at_stop[:, None] - known[candidates]
                sufficient = (
                    (lengths >= minimum)
                    & (counts >= config.minimum_observations)
                    & (counts / lengths >= config.minimum_price_coverage)
                )
            # Keep the reduction axis contiguous when gathering a pruned set.
            if isinstance(candidates, slice):
                initial = previous_cost[:, candidates]
                prefix = cumulative[:, candidates]
            else:
                initial = previous_cost.take(candidates, axis=1)
                prefix = cumulative.take(candidates, axis=1)
            options = initial + end_cost[:, :, None]
            options -= prefix
            options += config.decoder_switch_penalty
            np.copyto(options, np.inf, where=~sufficient[:, None, :])
            offsets = options.argmin(axis=2)
            split_cost = options[row[:, None], classes, offsets]
            improved = split_cost < cost
            starts[first_stop:end] = np.where(improved, candidate_steps[offsets], 0)
            np.copyto(cost, split_cost, where=improved)

        # Stable class order also decides ties when reconstructing the path.
        first, second = np.argsort(cost, axis=1, kind="stable")[:, :2].T
        previous_cost[:, first_stop:end] = cost[row, first]
        previous_label[:, first_stop:end] = first
        previous_cost[first, stops] = cost[row, second]
        previous_label[first, stops] = second
        first_stop = end
    result = []
    if not np.isfinite(cost[-1]).any():
        raise ValueError("scores cannot be decoded with the observation constraints")
    stop = len(grid) - 1
    label = int(np.argmin(cost[-1]))
    while stop:
        start = int(starts[stop, label])
        result.append((int(grid[start]), int(grid[stop]), Direction(DIRECTION_NAMES[label])))
        label = int(previous_label[label, start])
        stop = start
    result.reverse()
    return result


def _score_values(
    probabilities: NDArray[np.float32] | NDArray[np.float64], size: int
) -> NDArray[np.float64]:
    scores: NDArray[np.float32 | np.float64] = np.asarray(probabilities)
    if scores.shape != (size, len(DIRECTION_NAMES)):
        raise ValueError("scores must have one row per observation and one column per direction")
    if scores.dtype.kind not in "fiu":
        raise ValueError("scores must be real numbers")
    if scores.size and not (scores.min() >= 0 and scores.max() <= 1):
        raise ValueError("scores must be finite values between zero and one")
    values = scores.astype(np.float64, copy=False)
    totals = values.sum(axis=1)
    if totals.size and max(abs(totals.min() - 1), abs(totals.max() - 1)) > 1e-6:
        raise ValueError("each score row must sum to one")
    return values


@dataclass(frozen=True, slots=True)
class DecoderGrid:
    """Availability of an immutable instrument series under one analysis profile."""

    observations: tuple[Observation, ...]
    config: AnalysisConfig
    _blocks: tuple[tuple[int, int, IntervalStatus, NDArray[np.int64] | None], ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        blocks = []
        for start, stop, status in observation_blocks(self.observations, self.config):
            known = None
            rows = self.observations[start:stop]
            if status == "observed" and any(row.last_price is None for row in rows):
                # Cache incomplete price coverage across checkpoints. A complete block
                # has exactly as many prices as steps and needs no additional storage.
                known = np.empty(stop - start + 1, dtype=np.int64)
                known[0] = 0
                known[1:] = [r.last_price is not None for r in rows]
                np.cumsum(known, out=known)
                known.setflags(write=False)
            blocks.append((start, stop, status, known))
        object.__setattr__(self, "_blocks", tuple(blocks))

    def _ranges(
        self, scores: NDArray[np.float64]
    ) -> Iterator[tuple[int, int, Direction | None, IntervalStatus]]:
        for start, stop, status, known in self._blocks:
            if status != "observed":
                yield start, stop, None, status
                continue
            for left, right, direction in _decode_block(scores[start:stop], known, self.config):
                yield start + left, start + right, direction, status

    def spans_from_validated(self, scores: NDArray[np.float64]) -> tuple[DirectionSpan, ...]:
        return tuple(
            DirectionSpan(
                instrument_id=self.observations[0].instrument_id,
                start=start,
                stop=stop,
                direction=direction,
                status=status,
            )
            for start, stop, direction, status in self._ranges(scores)
        )

    def intervals_from_validated(
        self, scores: NDArray[np.float64]
    ) -> tuple[DirectionInterval, ...]:
        return tuple(
            _interval(self.observations, start, stop, direction, status)
            for start, stop, direction, status in self._ranges(scores)
        )


def decode_spans(
    probabilities: NDArray[np.float32] | NDArray[np.float64],
    observations: tuple[Observation, ...],
    config: AnalysisConfig | None = None,
) -> tuple[DirectionSpan, ...]:
    """Return the boundaries and directions needed to evaluate a model."""
    values = _score_values(probabilities, len(observations))
    return DecoderGrid(observations, config or AnalysisConfig()).spans_from_validated(values)


def decode(
    probabilities: NDArray[np.float32] | NDArray[np.float64],
    observations: tuple[Observation, ...],
    config: AnalysisConfig | None = None,
) -> tuple[DirectionInterval, ...]:
    """Decode each available block and summarize its intervals on the original grid."""
    values = _score_values(probabilities, len(observations))
    return DecoderGrid(observations, config or AnalysisConfig()).intervals_from_validated(values)
