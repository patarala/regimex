"""Retrospective log-linear segmentation and duration-constrained decoding."""

import math
from collections.abc import Iterator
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
    DIRECTION_POLICY_3_1,
    DIRECTION_POLICY_4_0,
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
from regimex.duration_decoder import decode_block
from regimex.observation_availability import known_no_executions
from regimex.probabilities import validated_scores
from regimex.trend_fit import TrendEvidence, movement_threshold, trend_evidence, uses_local_returns
from regimex.trend_partition import partition_trend


def eligible_mask(
    observations: tuple[Observation, ...], config: AnalysisConfig
) -> NDArray[np.bool_]:
    mask = np.zeros(len(observations), dtype=np.bool_)
    for start, stop, status in observation_blocks(observations, config):
        mask[start:stop] = status == "observed"
    return mask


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


@dataclass(frozen=True, slots=True)
class _FittedBlock:
    pieces: tuple[tuple[int, int, TrendEvidence], ...]
    policy: AutomaticPolicy
    execution_aware: bool

    def directions(self, config: AnalysisConfig) -> list[tuple[int, int, Direction]]:
        groups: list[_FittedRun] = []
        for start, stop, evidence in self.pieces:
            fit = evidence.select(config)
            sign = fit.sign(config.minimum_directional_fit, self.policy)
            span = fit.support_span if self.execution_aware else stop - start - 1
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


def fit_price_block(
    values: NDArray[np.float64],
    config: AnalysisConfig,
    policy: AutomaticPolicy,
    *,
    price_coverage: NDArray[np.bool_] | None = None,
    original_rows: tuple[Observation, ...] | None = None,
) -> _FittedBlock:
    """Partition and fit once before varying the movement threshold."""
    pieces = []
    for start, stop in partition_trend(values, config, price_coverage=price_coverage):
        evidence = trend_evidence(
            values[start:stop],
            policy,
            noise_floor=config.noise_floor,
            original_rows=original_rows[start:stop] if original_rows is not None else None,
        )
        pieces.append((start, stop, evidence))
    return _FittedBlock(tuple(pieces), policy, price_coverage is not None)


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


def _span(
    rows: tuple[Observation, ...],
    start: int,
    stop: int,
    direction: Direction | None,
    status: IntervalStatus = "observed",
) -> DirectionSpan:
    return DirectionSpan(
        instrument_id=rows[0].instrument_id,
        start=start,
        stop=stop,
        direction=direction,
        status=status,
    )


def _interval(
    rows: tuple[Observation, ...],
    start: int,
    stop: int,
    direction: Direction | None,
    status: IntervalStatus,
    *,
    policy: AutomaticPolicy = DIRECTION_POLICY,
) -> DirectionInterval:
    return DirectionInterval(
        instrument_id=rows[0].instrument_id,
        start=start,
        stop=stop,
        direction=direction,
        status=status,
        statistics=summarize_interval(rows, start, stop, policy=policy),
    )


def _plateaus(
    rows: tuple[Observation, ...],
    intervals: list[DirectionSpan],
    config: AnalysisConfig,
    policy: AutomaticPolicy,
) -> list[DirectionSpan]:
    from regimex.pause_shape_confirmation import confirm_pauses
    from regimex.trend_pauses import scan_validated_trends

    # A proposal on an inclusive movement threshold must reach the final refit.
    # Earlier annotations and report markers compare the unrounded threshold.
    verify_flanks = policy == DIRECTION_POLICY
    scan = scan_validated_trends(
        rows,
        intervals,
        config,
        minimum_log_movement=movement_threshold(config, 0.0) if verify_flanks else None,
    )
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

    def supported(start: int, stop: int, direction: Direction) -> bool:
        if not eligible(start, stop):
            return False
        if not verify_flanks:
            return True
        # A previous cut can shorten a flank. Fit the surviving trend at the
        # proposed boundaries. Repartitioning would test different boundaries.
        block = _fit_observed_block(rows[start:stop], config, policy, fixed_span=True)
        return block is not None and block.directions(config) == [(0, stop - start, direction)]

    for interval in intervals:
        start = interval.start
        while pause is not None and pause.start < interval.stop:
            if supported(start, pause.start, pause.direction) and supported(
                pause.stop, interval.stop, pause.direction
            ):
                split.append(_span(rows, start, pause.start, interval.direction))
                split.append(_span(rows, pause.start, pause.stop, Direction.SIDEWAYS))
                start = pause.stop
            pause = next(pauses, None)
        split.append(
            interval
            if start == interval.start
            else _span(rows, start, interval.stop, interval.direction)
        )

    result: list[DirectionSpan] = []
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
            plateau = turning_plateau(
                signal, mid - start, config, search_flat_centers=verify_flanks
            )
            if plateau is not None:
                a, b = (start + edge for edge in plateau)
                if (
                    eligible(a, b)
                    and supported(left.start, a, left.direction)
                    and supported(b, right.stop, right.direction)
                ):
                    result[-1] = _span(rows, left.start, a, left.direction)
                    result.append(_span(rows, a, b, Direction.SIDEWAYS))
                    result.append(_span(rows, b, right.stop, right.direction))
                    continue
        result.append(right)
    return result


def retrospective_intervals(
    rows: tuple[Observation, ...],
    config: AnalysisConfig,
    policy: AutomaticPolicy = DIRECTION_POLICY,
) -> tuple[DirectionInterval, ...]:
    """Label one complete instrument grid using the specified reference policy."""
    return tuple(
        _interval(rows, span.start, span.stop, span.direction, span.status, policy=policy)
        for span in _fit_instrument(rows, config, policy).spans()
    )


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


def _execution_aware(policy: AutomaticPolicy) -> bool:
    return policy not in (PREVIOUS_DIRECTION_POLICY, DIRECTION_POLICY_3_1)


def _fit_observed_block(
    block: tuple[Observation, ...],
    config: AnalysisConfig,
    policy: AutomaticPolicy,
    no_executions: NDArray[np.bool_] | None = None,
    *,
    fixed_span: bool = False,
) -> _FittedBlock | None:
    """Fit an available interval or return None for insufficient trend evidence."""
    values = _log_prices(block, config, measured_origin=uses_local_returns(policy))
    if not _execution_aware(policy):
        return fit_price_block(values, config, policy)

    # A carried close is a known price but gives no new evidence about a slope.
    coverage = np.isfinite(values)
    if no_executions is None:
        values[[known_no_executions(row) for row in block]] = np.nan
    else:
        values[no_executions] = np.nan
    measured = np.isfinite(values)
    if np.count_nonzero(measured) < config.minimum_observations or (
        uses_local_returns(policy) and not _has_two_price_changes(block, measured)
    ):
        return None

    original_rows = None
    if policy != DIRECTION_POLICY_4_0:
        filtered = _fit_prices_without_isolated_prints(values, config)
        # Never reintroduce a removed print during the final refit.
        if uses_local_returns(policy) and filtered is values:
            original_rows = block
        values = filtered
    if fixed_span:
        fit = trend_evidence(
            values, policy, noise_floor=config.noise_floor, original_rows=original_rows
        )
        return _FittedBlock(((0, len(block), fit),), policy, execution_aware=True)
    return fit_price_block(
        values, config, policy, price_coverage=coverage, original_rows=original_rows
    )


def _fit_blocks(
    rows: tuple[Observation, ...],
    config: AnalysisConfig,
    policy: AutomaticPolicy,
    availability: ObservationAvailability,
) -> Iterator[DirectionSpan | tuple[int, _FittedBlock]]:
    no_executions = (
        np.frombuffer(availability.no_executions, dtype=np.bool_)
        if _execution_aware(policy) and availability.no_executions is not None
        else None
    )
    for start, stop, status in availability.blocks:
        if status != "observed":
            yield _span(rows, start, stop, None, status)
            continue
        inactive = no_executions[start:stop] if no_executions is not None else None
        if (
            inactive is not None
            and stop - start - np.count_nonzero(inactive) < config.minimum_observations
        ):
            # Even if all possible executions have prices, there is too little
            # evidence to fit a directional slope.
            yield _span(rows, start, stop, Direction.SIDEWAYS)
            continue
        fitted = _fit_observed_block(rows[start:stop], config, policy, inactive)
        if fitted is None:
            yield _span(rows, start, stop, Direction.SIDEWAYS)
        else:
            yield start, fitted


@dataclass(frozen=True, slots=True)
class _FittedInstrument:
    rows: tuple[Observation, ...]
    config: AnalysisConfig
    availability: ObservationAvailability
    policy: AutomaticPolicy
    blocks: tuple[DirectionSpan | tuple[int, _FittedBlock], ...]

    def spans(self, threshold: float | None = None) -> tuple[DirectionSpan, ...]:
        # Only the movement threshold can vary after fitting. It affects
        # offset selection, grouping and plateau confirmation.
        profile = self.config
        if threshold is not None:
            profile = profile.model_copy(update={"minimum_relative_change": threshold})
        intervals: list[DirectionSpan] = []
        for block in self.blocks:
            if isinstance(block, DirectionSpan):
                intervals.append(block)
                continue
            start, fitted = block
            for left, right, direction in fitted.directions(profile):
                intervals.append(_span(self.rows, start + left, start + right, direction))
        if _execution_aware(self.policy) and any(
            i.direction in (Direction.GROWTH, Direction.DECLINE) for i in intervals
        ):
            intervals = _plateaus(self.rows, intervals, profile, self.policy)
        validate_interval_partition(intervals, self.rows, self.availability.blocks, profile)
        return tuple(intervals)


def _fit_instrument(
    rows: tuple[Observation, ...],
    config: AnalysisConfig,
    policy: AutomaticPolicy,
) -> _FittedInstrument:
    if not is_exchange_direction_policy(policy):
        raise ValueError("Choose a supported retrospective direction policy")
    availability = observation_availability(rows, config)
    blocks = tuple(_fit_blocks(rows, config, policy, availability))
    return _FittedInstrument(rows, config, availability, policy, blocks)


def _ordered_rows(experiment: AnnotationGrid) -> Iterator[tuple[Observation, ...]]:
    for rows in instrument_observations(experiment).values():
        if len(rows) != experiment.step_count:
            raise ValueError("observations must cover the complete grid")
        yield tuple(rows)


def annotate_spans(
    experiment: AnnotationGrid,
    config: AnalysisConfig,
    *,
    policy: AutomaticPolicy = DIRECTION_POLICY,
) -> tuple[DirectionSpan, ...]:
    """Fit the same validated partition as annotate, without computing report statistics."""
    return tuple(
        span
        for rows in _ordered_rows(experiment)
        for span in _fit_instrument(rows, config, policy).spans()
    )


def annotate_movement_thresholds(
    experiment: AnnotationGrid,
    config: AnalysisConfig,
    thresholds: tuple[float, ...],
    *,
    policy: AutomaticPolicy = DIRECTION_POLICY,
) -> tuple[tuple[DirectionSpan, ...], ...]:
    """Return one complete partition per threshold in the supplied order."""
    if any(not 0 < value < 1 for value in thresholds):
        raise ValueError("Movement thresholds must be between zero and one")
    if not thresholds:
        return ()
    results: list[list[DirectionSpan]] = [[] for _ in thresholds]
    for rows in _ordered_rows(experiment):
        fitted = _fit_instrument(rows, config, policy)
        for result, threshold in zip(results, thresholds, strict=True):
            result.extend(fitted.spans(threshold))
    return tuple(tuple(result) for result in results)


def annotate(
    experiment: AnnotationGrid,
    config: AnalysisConfig | None = None,
    *,
    policy: AutomaticPolicy = DIRECTION_POLICY,
) -> DirectionAnnotations:
    """Label sustained price movements in each instrument's available blocks."""
    config = config or AnalysisConfig()
    intervals = tuple(
        interval
        for rows in _ordered_rows(experiment)
        for interval in retrospective_intervals(rows, config, policy)
    )
    return DirectionAnnotations(
        experiment_id=experiment.experiment_id,
        policy=policy,
        policy_config=config.model_dump(mode="json"),
        intervals=intervals,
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
            _span(self.observations, start, stop, direction, status)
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
