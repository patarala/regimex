"""Retrospective log-linear segmentation and duration-constrained decoding."""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import pairwise
from sys import float_info

import numpy as np
from numpy.typing import NDArray

from regimex.annotation_plateaus import turning_plateau
from regimex.contracts import Observation
from regimex.directions import (
    DECODER_VERSION as DECODER_VERSION,
)
from regimex.directions import (
    DIRECTION_POLICY,
    DIRECTION_POLICY_4_0,
    DIRECTION_POLICY_4_1,
    DIRECTION_POLICY_4_2,
    DIRECTION_POLICY_4_3,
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
from regimex.duration_decoder import decode_block
from regimex.interval_coverage import coverage_balance, permanent_coverage
from regimex.observation_availability import known_no_executions
from regimex.probabilities import validated_scores
from regimex.trend_fit import fit_trend, movement_threshold, uses_local_returns


def eligible_mask(
    observations: tuple[Observation, ...], config: AnalysisConfig
) -> NDArray[np.bool_]:
    mask = np.zeros(len(observations), dtype=np.bool_)
    for start, stop, status in observation_blocks(observations, config):
        mask[start:stop] = status == "observed"
    return mask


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


def _apply_partition_bounds(
    steps: NDArray[np.int64],
    width: int,
    limits: NDArray[np.int64],
    penalty: float,
    fit_errors: Callable[[NDArray[np.int64], NDArray[np.int64]], NDArray[np.float64]],
) -> list[tuple[int, int]] | None:
    """Solve simple paths outright or narrow the intermediate start limits in place."""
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
        return [(0, size)]
    left_cost = (-penalty + fit_errors(zero, splits)) + penalty
    right_error = fit_errors(splits, last)
    options = (left_cost + right_error) + penalty
    best = int(options.argmin())
    if min(whole, options[best]) >= penalty + penalty:
        # A suffix that costs at most one penalty never benefits from a
        # further split. Going straight to the end also wins a rounded tie
        # by using the earlier last cut. Keep all starts at the final end.
        expensive = splits[right_error > penalty]
        if len(expensive):
            np.minimum(limits[:-1], expensive[-1] + 1, out=limits[:-1])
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
    balance = None
    if covered_count < size:
        counts = np.r_[0, np.cumsum(covered, dtype=np.int64)]
        candidate = coverage_balance(counts, config.minimum_price_coverage)
        # A few missing closes need no mask if every start that meets duration
        # and execution count already qualifies for price coverage.
        reachable = limits > 0
        if np.any(np.maximum.accumulate(candidate)[limits[reachable] - 1] > candidate[reachable]):
            balance = candidate

    def fit_errors(
        starts: slice | NDArray[np.int64], stops: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        count, sx, sxx, sy, syy, sxy = (a[stops] - a[starts] for a in prefix)
        count = np.maximum(count, 1)
        xx = sxx - sx**2 / count
        xy = sxy - sx * sy / count
        yy = syy - sy**2 / count
        error: NDArray[np.float64] = np.maximum(0.0, yy - xy**2 / np.maximum(xx, 1e-12))
        if balance is not None:
            np.copyto(error, np.inf, where=balance[stops] < balance[starts])
        return error

    simple = _apply_partition_bounds(steps, width, limits, penalty, fit_errors)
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
    sparse_starts = balance is None and 2 * prefix[0][-1] <= size
    retained = np.empty(size + 1, dtype=np.int64) if sparse_starts else None
    retained_count = 1
    if retained is not None:
        retained[0] = 0
    earliest = next_earliest = 0
    prune_after = first
    if balance is not None:
        covered_after = permanent_coverage(balance)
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
        options = fit_errors(candidates, stops[:, None])
        options += cost[candidates]
        options += penalty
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
            after = int(limits.searchsorted(first, side="right"))
            if balance is not None:
                # A masked cost proves nothing about a longer span. Retain
                # such starts and defer pruning until the replacement cut
                # satisfies coverage at every remaining endpoint.
                keep |= balance[starts] > balance[first]
                after = max(after, int(covered_after[first]))
            if after <= size:
                next_earliest = int(starts[keep.argmax()])
                prune_after = after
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
    movement_roundoff: float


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
    original_rows: tuple[Observation, ...] | None = None,
) -> list[tuple[int, int, Direction]]:
    groups: list[_FittedRun] = []
    for start, stop in _pieces(values, config, price_coverage=price_coverage):
        piece = values[start:stop]
        fit = fit_trend(
            piece,
            policy,
            config=config,
            original_rows=original_rows[start:stop] if original_rows is not None else None,
        )
        sign = fit.sign(config.minimum_directional_fit, policy)
        span = fit.support_span if price_coverage is not None else stop - start - 1
        movement = fit.slope * span if sign else 0.0
        roundoff = fit.slope_roundoff * span
        if groups and groups[-1].sign == sign:
            groups[-1].stop = stop
            groups[-1].log_movement += movement
            groups[-1].movement_roundoff += roundoff
        else:
            groups.append(_FittedRun(start, stop, sign, movement, roundoff))

    # Summing within-piece movement keeps level changes between pieces out of the trend.
    result: list[tuple[int, int, Direction]] = []
    for group in groups:
        threshold = movement_threshold(config, group.movement_roundoff)
        direction = Direction.SIDEWAYS
        if group.sign and abs(group.log_movement) >= threshold:
            direction = Direction.GROWTH if group.sign > 0 else Direction.DECLINE
        if result and result[-1][2] == direction:
            result[-1] = (result[-1][0], group.stop, direction)
        else:
            result.append((group.start, group.stop, direction))
    return result


def _log_prices(
    rows: tuple[Observation, ...], config: AnalysisConfig, *, measured_origin: bool = False
) -> NDArray[np.float64]:
    values = np.full(len(rows), np.nan)
    reference = next(
        (
            row.last_price
            for row in rows
            if row.last_price is not None and (not measured_origin or not known_no_executions(row))
        ),
        None,
    )
    if reference is None:
        return values
    for index, row in enumerate(rows):
        price = row.last_price
        if price is None:
            continue
        if config.version not in ("2.0", "2.1"):
            ratio = price / reference
            # Fall back to separate logs when extreme endpoints lose precision in the ratio.
            if measured_origin and 0.5 <= ratio <= 1.5:
                values[index] = math.log1p((price - reference) / reference)
            elif math.isfinite(ratio) and ratio >= float_info.min:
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
        DIRECTION_POLICY_4_3,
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
        values = _log_prices(block, config, measured_origin=uses_local_returns(policy))
        coverage = None
        original_rows = None
        if execution_aware:
            # A carried close is a known price but gives no new evidence about a slope.
            coverage = np.isfinite(values)
            if no_executions is None:
                values[[known_no_executions(row) for row in block]] = np.nan
            else:
                values[no_executions[start:stop]] = np.nan
            measured = np.isfinite(values)
            if np.count_nonzero(measured) < config.minimum_observations or (
                uses_local_returns(policy) and not _has_two_price_changes(block, measured)
            ):
                intervals.append(
                    _interval(rows, start, stop, Direction.SIDEWAYS, status, policy=policy)
                )
                continue
            if policy in (
                DIRECTION_POLICY_4_1,
                DIRECTION_POLICY_4_2,
                DIRECTION_POLICY_4_3,
                DIRECTION_POLICY,
            ):
                filtered = _fit_prices_without_isolated_prints(values, config)
                # Never reintroduce a removed print during the final refit.
                if uses_local_returns(policy) and filtered is values:
                    original_rows = block
                values = filtered
        for left, right, direction in _directions(
            values, config, policy, price_coverage=coverage, original_rows=original_rows
        ):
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
            for left, right, direction in decode_block(scores[start:stop], known, self.config):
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
    values = validated_scores(probabilities, len(observations))
    return DecoderGrid(observations, config or AnalysisConfig()).spans_from_validated(values)


def decode(
    probabilities: NDArray[np.float32] | NDArray[np.float64],
    observations: tuple[Observation, ...],
    config: AnalysisConfig | None = None,
) -> tuple[DirectionInterval, ...]:
    """Decode each available block and summarize its intervals on the original grid."""
    values = validated_scores(probabilities, len(observations))
    return DecoderGrid(observations, config or AnalysisConfig()).intervals_from_validated(values)
