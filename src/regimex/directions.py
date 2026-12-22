"""Contracts for retrospective direction intervals and their observed descriptors."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise
from types import MappingProxyType
from typing import Annotated, Final, Literal, NamedTuple, Protocol, Self, TypeIs

from pydantic import Field, JsonValue, model_validator

from regimex.contracts import MAX_STEPS, Identifier, Instrument, Observation, StrictModel
from regimex.finite_statistics import population_std
from regimex.observation_availability import availability_masks

type AutomaticPolicy = Literal[
    "retrospective-directions/3.0",
    "retrospective-directions/3.1",
    "retrospective-directions/4.0",
    "retrospective-directions/4.1",
    "retrospective-directions/4.2",
    "retrospective-directions/4.3",
    "retrospective-directions/4.4",
    "retrospective-directions/4.5",
    "retrospective-directions/4.6",
]
PREVIOUS_DIRECTION_POLICY: Final = "retrospective-directions/3.0"
DIRECTION_POLICY_3_1: Final = "retrospective-directions/3.1"
DIRECTION_POLICY_4_0: Final = "retrospective-directions/4.0"
DIRECTION_POLICY_4_1: Final = "retrospective-directions/4.1"
DIRECTION_POLICY_4_2: Final = "retrospective-directions/4.2"
DIRECTION_POLICY_4_3: Final = "retrospective-directions/4.3"
DIRECTION_POLICY_4_4: Final = "retrospective-directions/4.4"
DIRECTION_POLICY_4_5: Final = "retrospective-directions/4.5"
DIRECTION_POLICY: Final = "retrospective-directions/4.6"
type MixedDirectionPolicy = Literal[
    "exchange-and-drift/1.0",
    "exchange-and-drift/1.1",
    "exchange-and-drift/2.0",
    "exchange-and-drift/2.1",
    "exchange-and-drift/2.2",
    "exchange-and-drift/2.3",
    "exchange-and-drift/2.4",
    "exchange-and-drift/2.5",
    "exchange-and-drift/2.6",
]
PREVIOUS_MIXED_DIRECTION_POLICY: Final = "exchange-and-drift/1.0"
MIXED_DIRECTION_POLICY_1_1: Final = "exchange-and-drift/1.1"
MIXED_DIRECTION_POLICY_2_0: Final = "exchange-and-drift/2.0"
MIXED_DIRECTION_POLICY_2_1: Final = "exchange-and-drift/2.1"
MIXED_DIRECTION_POLICY_2_2: Final = "exchange-and-drift/2.2"
MIXED_DIRECTION_POLICY_2_3: Final = "exchange-and-drift/2.3"
MIXED_DIRECTION_POLICY_2_4: Final = "exchange-and-drift/2.4"
MIXED_DIRECTION_POLICY_2_5: Final = "exchange-and-drift/2.5"
MIXED_DIRECTION_POLICY: Final = "exchange-and-drift/2.6"
type ReferencePolicy = AutomaticPolicy | MixedDirectionPolicy


@dataclass(frozen=True, slots=True, kw_only=True)
class DirectionRules:
    """Numerical and segmentation choices pinned by an exchange reference."""

    stable_returns: bool = False
    execution_aware: bool = False
    filter_isolated_prints: bool = False
    penalize_offset: bool = False
    local_returns: bool = False
    extra_offsets: bool = False
    opposing_levels: bool = False
    verify_pause_flanks: bool = False


def _direction_rules() -> MappingProxyType[AutomaticPolicy, DirectionRules]:
    v30 = DirectionRules()
    v31 = replace(v30, stable_returns=True)
    v40 = replace(v31, execution_aware=True)
    v41 = replace(v40, filter_isolated_prints=True)
    v42 = replace(v41, penalize_offset=True)
    v43 = replace(v42, local_returns=True)
    v44 = replace(v43, extra_offsets=True)
    v45 = replace(v44, opposing_levels=True)
    v46 = replace(v45, verify_pause_flanks=True)
    return MappingProxyType(
        {
            PREVIOUS_DIRECTION_POLICY: v30,
            DIRECTION_POLICY_3_1: v31,
            DIRECTION_POLICY_4_0: v40,
            DIRECTION_POLICY_4_1: v41,
            DIRECTION_POLICY_4_2: v42,
            DIRECTION_POLICY_4_3: v43,
            DIRECTION_POLICY_4_4: v44,
            DIRECTION_POLICY_4_5: v45,
            DIRECTION_POLICY: v46,
        }
    )


DIRECTION_RULES = _direction_rules()
_MIXED_EXCHANGE: MappingProxyType[MixedDirectionPolicy, AutomaticPolicy] = MappingProxyType(
    {
        PREVIOUS_MIXED_DIRECTION_POLICY: DIRECTION_POLICY_3_1,
        MIXED_DIRECTION_POLICY_1_1: DIRECTION_POLICY_3_1,
        MIXED_DIRECTION_POLICY_2_0: DIRECTION_POLICY_4_0,
        MIXED_DIRECTION_POLICY_2_1: DIRECTION_POLICY_4_1,
        MIXED_DIRECTION_POLICY_2_2: DIRECTION_POLICY_4_2,
        MIXED_DIRECTION_POLICY_2_3: DIRECTION_POLICY_4_3,
        MIXED_DIRECTION_POLICY_2_4: DIRECTION_POLICY_4_4,
        MIXED_DIRECTION_POLICY_2_5: DIRECTION_POLICY_4_5,
        MIXED_DIRECTION_POLICY: DIRECTION_POLICY,
    }
)
SAVED_DIRECTION_POLICIES = (*DIRECTION_RULES, *_MIXED_EXCHANGE)
type TrainingProfileId = Literal["direction-32/2.2", "direction-32/2.3"]
DEFAULT_ANALYSIS_PROFILE: Final = "direction-32/2.2"
DECODER_VERSION = "duration-viterbi/1.0"
EXACT_DECODER_VERSION = "duration-viterbi/1.1"


def is_exchange_direction_policy(value: str) -> TypeIs[AutomaticPolicy]:
    return value in DIRECTION_RULES


def is_mixed_direction_policy(value: str) -> TypeIs[MixedDirectionPolicy]:
    return value in _MIXED_EXCHANGE


def exchange_policy(policy: MixedDirectionPolicy) -> AutomaticPolicy:
    """The exchange component is part of the saved mixed policy, including on retries."""
    return _MIXED_EXCHANGE[policy]


class AnnotationGrid(Protocol):
    """Observation view needed for annotation validation, without simulator metadata."""

    @property
    def experiment_id(self) -> str: ...

    @property
    def step_count(self) -> int: ...

    @property
    def instruments(self) -> Sequence[Instrument]: ...

    @property
    def observations(self) -> Sequence[Observation]: ...


def instrument_observations(experiment: AnnotationGrid) -> dict[str, list[Observation]]:
    """Collect rows once, preserving instrument and timestamp order on the supplied grid."""
    grouped: dict[str, list[Observation]] = {
        item.instrument_id: [] for item in experiment.instruments
    }
    if len(grouped) != len(experiment.instruments):
        raise ValueError("the annotation grid declares an instrument more than once")
    for row in experiment.observations:
        if row.instrument_id not in grouped:
            raise ValueError("an observation belongs to an undeclared instrument")
        grouped[row.instrument_id].append(row)
    return grouped


class Direction(StrEnum):
    SIDEWAYS = "sideways"
    GROWTH = "growth"
    DECLINE = "decline"


DIRECTION_NAMES = tuple(direction.value for direction in Direction)
PROBABILITY_SUM_TOLERANCE = 1e-6
Fraction = Annotated[float, Field(ge=0, le=1)]
Nonnegative = Annotated[float, Field(ge=0)]


class AnalysisConfig(StrictModel):
    """Versioned analysis scale; thresholds are provisional annotation conventions.

    The fit penalty is boundary_penalty * log(block length) * noise_scale**2,
    where noise_scale is the robust scale of adjacent log returns, floored at
    noise_floor. minimum_relative_change applies to a fitted sustained trend.
    Short missing spans and trading pauses remain inside intervals and lower
    their coverage.
    """

    version: Literal["2.0", "2.1", "2.2", "2.3"] = "2.2"
    min_duration: Annotated[int, Field(ge=2, le=MAX_STEPS)] = 32
    boundary_penalty: Annotated[float, Field(gt=0)] = 8.0
    noise_floor: Annotated[float, Field(gt=0)] = 0.001
    minimum_relative_change: Annotated[float, Field(gt=0, lt=1)] = 0.005
    minimum_directional_fit: Fraction = 0.5
    minimum_observations: Annotated[int, Field(ge=2, le=MAX_STEPS)] = 4
    minimum_price_coverage: Annotated[float, Field(gt=0, le=1)] = 0.8
    decoder_switch_penalty: Annotated[float, Field(ge=0)] = 3.0

    @property
    def decoder_version(self) -> str:
        """A saved profile determines both the loss arithmetic and tie order."""
        return EXACT_DECODER_VERSION if self.version == "2.3" else DECODER_VERSION


# A training profile pins every threshold as well as the decoder. Older and
# custom settings remain readable for replay but cannot start new service fits.
TRAINING_PROFILES = MappingProxyType(
    {
        DEFAULT_ANALYSIS_PROFILE: AnalysisConfig(),
        "direction-32/2.3": AnalysisConfig(version="2.3"),
    }
)


class IntervalStatistics(StrictModel):
    """Observed totals, adjacent one-step returns, and explicit coverage.

    Price change uses the first and last available prices at the reported steps.
    Return standard deviation uses population normalization and only adjacent
    observed prices; it is absent when fewer than two returns are available.
    Trade totals include known values only and are absent at zero coverage.
    A percentage or volume total outside the finite float range is also null.
    The price endpoints and volume coverage remain available in that case.
    """

    price_change_percent: float | None
    first_price_step: Annotated[int, Field(ge=0)] | None
    last_price_step: Annotated[int, Field(ge=0)] | None
    return_std: Nonnegative | None
    return_count: Annotated[int, Field(ge=0)]
    trade_count: Annotated[int, Field(ge=0)] | None
    trade_volume: Nonnegative | None
    trade_active_fraction: Fraction | None
    price_coverage: Fraction
    trade_count_coverage: Fraction
    trade_volume_coverage: Fraction
    longest_no_trade_run: Annotated[int, Field(ge=0)]


IntervalStatus = Literal["observed", "no_trades", "insufficient_data"]


class DirectionSpan(StrictModel):
    instrument_id: Identifier
    start: Annotated[int, Field(ge=0, lt=MAX_STEPS)]
    stop: Annotated[int, Field(gt=0, le=MAX_STEPS)]
    direction: Direction | None
    status: IntervalStatus

    @model_validator(mode="after")
    def meaningful_interval(self) -> Self:
        if self.stop <= self.start:
            raise ValueError("interval stop must exceed start")
        if (self.direction is not None) != (self.status == "observed"):
            raise ValueError("only observed intervals have a direction")
        return self


class DirectionInterval(DirectionSpan):
    statistics: IntervalStatistics


def log_price_return(first: float, last: float) -> float:
    """Log return between positive finite prices, including changes of a single tick."""
    change = (last - first) / first
    if abs(change) <= 0.5:
        return math.log1p(change)
    # Separate logs also cover finite endpoints whose ratio overflows or underflows.
    return math.log(last) - math.log(first)


def _log_return_v3_0(first: float, last: float) -> float:
    return math.log(last) - math.log(first)


def summarize_interval(
    observations: tuple[Observation, ...],
    start: int,
    stop: int,
    *,
    policy: AutomaticPolicy = DIRECTION_POLICY,
) -> IntervalStatistics:
    """Summarize an interval in a complete, step-ordered instrument sequence."""
    if not 0 <= start < stop <= len(observations):
        raise ValueError("invalid interval bounds")
    stable = DIRECTION_RULES[policy].stable_returns
    log_return = log_price_return if stable else _log_return_v3_0
    first_price = last_price = previous_price = None
    first_step = last_step = None
    known_prices = known_counts = trades = active = run = longest = 0
    returns: list[float] = []
    volumes: list[float] = []
    for i in range(start, stop):
        row = observations[i]
        price = row.last_price
        if price is not None:
            if first_price is None:
                first_price, first_step = price, row.step
            if previous_price is not None:
                returns.append(
                    0.0 if price == previous_price else log_return(previous_price, price)
                )
            known_prices += 1
            last_price, last_step = price, row.step
        previous_price = price
        count = row.trade_count
        if count is not None:
            known_counts += 1
            trades += count
            active += count > 0
        if count == 0:
            run += 1
            longest = max(longest, run)
        else:
            run = 0
        if row.trade_volume is not None:
            volumes.append(row.trade_volume)
    change = None
    if known_prices >= 2 and first_price is not None and last_price is not None:
        change = (
            100 * ((last_price - first_price) / first_price)
            if stable
            else 100 * (last_price / first_price - 1)
        )
    try:
        volume = math.fsum(volumes) if volumes else None
    except OverflowError:
        volume = None
    std = None
    if len(returns) >= 2:
        std = 0.0 if returns.count(returns[0]) == len(returns) else population_std(returns)
    length = stop - start
    return IntervalStatistics(
        price_change_percent=change if change is not None and math.isfinite(change) else None,
        first_price_step=first_step,
        last_price_step=last_step,
        return_std=std,
        return_count=len(returns),
        trade_count=trades if known_counts else None,
        trade_volume=volume,
        trade_active_fraction=active / known_counts if known_counts else None,
        price_coverage=known_prices / length,
        trade_count_coverage=known_counts / length,
        trade_volume_coverage=len(volumes) / length,
        longest_no_trade_run=longest,
    )


class ObservationAvailability(NamedTuple):
    blocks: tuple[tuple[int, int, IntervalStatus], ...]
    no_executions: bytes | None


def observation_blocks(
    observations: tuple[Observation, ...], config: AnalysisConfig
) -> tuple[tuple[int, int, IntervalStatus], ...]:
    """Share the same availability policy between annotations and model outputs."""
    return observation_availability(observations, config).blocks


def observation_availability(
    observations: tuple[Observation, ...], config: AnalysisConfig
) -> ObservationAvailability:
    """Return availability blocks and the per-step no-execution evidence, when collected."""
    size = len(observations)
    counts_only = config.version == "2.0"
    no_trades, missing = availability_masks(observations, counts_only=counts_only)
    if not counts_only and b"\x00" not in no_trades:
        # A full trading pause overrides missing prices on every step since 2.1.
        return ObservationAvailability(((0, size, "no_trades"),), no_trades)
    rules: list[tuple[bytes, Literal["no_trades", "insufficient_data"]]] = [
        (no_trades, "no_trades"),
        (missing, "insufficient_data"),
    ]
    if not counts_only:
        # Since 2.1 a known pause takes precedence when its prices are also missing.
        rules.reverse()
    statuses: list[IntervalStatus] = ["observed"] * size
    required = b"\x01" * min(config.min_duration, size)
    boundaries = {0, size}
    for flags, unavailable_status in rules:
        start = flags.find(required)
        while start >= 0:
            stop = flags.find(b"\x00", start + len(required))
            if stop < 0:
                stop = size
            statuses[start:stop] = [unavailable_status] * (stop - start)
            boundaries.update((start, stop))
            start = flags.find(required, stop)

    result: list[tuple[int, int, IntervalStatus]] = []
    # Every boundary touches an unavailable run, so an uncovered span here is a
    # whole observed run even when the two kinds of interruption overlap.
    for start, stop in pairwise(sorted(boundaries)):
        status = statuses[start]
        if status == "observed":
            length = stop - start
            known = length - missing.count(b"\x01", start, stop)
            if (
                known < config.minimum_observations
                or known / length < config.minimum_price_coverage
            ):
                status = "insufficient_data"
        if result and result[-1][2] == status:
            result[-1] = (result[-1][0], stop, status)
        else:
            result.append((start, stop, status))
    # Version 2.0 blocks were based on trade counts alone. That mask cannot
    # stand in for the broader execution evidence used by a fitted model.
    return ObservationAvailability(tuple(result), None if counts_only else no_trades)


def _validate_interval_availability(
    interval: DirectionSpan,
    observations: tuple[Observation, ...],
    block: tuple[int, int, str],
    config: AnalysisConfig,
) -> None:
    start, stop, status = block
    if interval.status != status or interval.stop > stop:
        raise ValueError("interval status contradicts observed availability")
    if interval.status == "observed":
        if interval.stop - interval.start < min(config.min_duration, stop - start):
            raise ValueError("observed interval is shorter than the minimum duration")
        known = sum(
            row.last_price is not None for row in observations[interval.start : interval.stop]
        )
        if (
            known < config.minimum_observations
            or known / (interval.stop - interval.start) < config.minimum_price_coverage
        ):
            raise ValueError("observed interval has insufficient price coverage")


def _statistic_mismatch(actual: IntervalStatistics, expected: IntervalStatistics) -> str | None:
    if actual == expected:
        return None
    values = expected.model_dump()
    for name, observed in actual.model_dump().items():
        value = values[name]
        if isinstance(observed, float) and isinstance(value, float):
            # One tick can produce a return far below 1e-12. Its sign and the
            # distinction between a real measurement and zero must survive.
            if not math.isclose(observed, value, rel_tol=1e-10):
                return name
        elif observed != value:
            return name
    return None


def _validate_interval_statistics(
    interval: DirectionInterval,
    observations: tuple[Observation, ...],
    policy: AutomaticPolicy | None,
) -> None:
    def mismatch(arithmetic: AutomaticPolicy) -> str | None:
        computed = summarize_interval(
            observations, interval.start, interval.stop, policy=arithmetic
        )
        return _statistic_mismatch(interval.statistics, computed)

    name = mismatch(policy or DIRECTION_POLICY)
    if name is None:
        return
    # A saved prediction has no statistics version. Check the entire earlier
    # formula as a unit so fields from two different calculations cannot mix.
    if (
        policy is None
        and name in ("price_change_percent", "return_std")
        and mismatch(PREVIOUS_DIRECTION_POLICY) is None
    ):
        return
    raise ValueError(f"interval statistic {name} does not match observations")


def validate_interval_partition(
    intervals: Sequence[DirectionSpan],
    observations: tuple[Observation, ...],
    availability: tuple[tuple[int, int, IntervalStatus], ...],
    config: AnalysisConfig,
) -> None:
    """Check that the intervals partition the instrument's observed availability blocks."""
    step_count = len(observations)
    block_index = 0
    expected_start = 0
    previous_interval: DirectionSpan | None = None
    for interval in intervals:
        if interval.start != expected_start or interval.stop > step_count:
            raise ValueError("intervals must be ordered and cover the complete grid without gaps")
        if (
            previous_interval is not None
            and previous_interval.status == interval.status
            and previous_interval.direction == interval.direction
        ):
            raise ValueError("adjacent intervals with the same interpretation must be merged")
        _validate_interval_availability(interval, observations, availability[block_index], config)
        if interval.stop == availability[block_index][1]:
            block_index += 1
        expected_start = interval.stop
        previous_interval = interval
    if expected_start != step_count:
        raise ValueError("intervals must cover the complete grid")


class DirectionAnnotations(StrictModel):
    schema_version: Literal["3.0"] = "3.0"
    experiment_id: Identifier
    # Producers stamp the explicit policy; unversioned documents retain their previous meaning.
    policy: Identifier = DIRECTION_POLICY_3_1
    policy_config: dict[str, JsonValue] = Field(default_factory=dict)
    reference_kind: Literal["automatic", "human"] = "automatic"
    reviewer: Identifier | None = None
    intervals: Annotated[tuple[DirectionInterval, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def reference_provenance(self) -> Self:
        AnalysisConfig.model_validate(self.policy_config)
        if self.reference_kind == "human":
            if (
                self.reviewer is None
                or not self.reviewer.strip()
                or self.policy != "human-directions/1.0"
            ):
                raise ValueError(
                    "human references require a reviewer and human-directions/1.0 policy"
                )
        elif self.reviewer is not None or self.policy not in SAVED_DIRECTION_POLICIES:
            raise ValueError(
                "automatic annotations require the automatic policy and no human reviewer"
            )
        return self

    def matches_snapshot(self, snapshot_id: str, export_sha256: str | None) -> bool:
        return self.experiment_id == snapshot_id or (
            self.reference_kind == "human" and self.experiment_id == export_sha256
        )

    def validate_for(self, experiment: AnnotationGrid, *, export_sha256: str | None = None) -> None:
        """Check instrument coverage, interval scale, and observed evidence."""
        checked = DirectionAnnotations.checked_copy(self)
        if not checked.matches_snapshot(experiment.experiment_id, export_sha256):
            raise ValueError("annotations reference a different experiment")
        policy: AutomaticPolicy = (
            PREVIOUS_DIRECTION_POLICY
            if checked.policy == PREVIOUS_DIRECTION_POLICY
            else DIRECTION_POLICY
        )
        validate_interval_evidence(
            experiment,
            checked.intervals,
            AnalysisConfig.model_validate(checked.policy_config),
            statistics_policy=policy,
        )


def validate_interval_evidence(
    experiment: AnnotationGrid,
    intervals: Sequence[DirectionInterval],
    config: AnalysisConfig,
    *,
    statistics_policy: AutomaticPolicy | None,
) -> None:
    """Check parsed intervals. Only saved predictions lack a statistics policy."""
    grouped = instrument_observations(experiment)
    by_instrument: dict[str, list[DirectionInterval]] = {}
    for interval in intervals:
        by_instrument.setdefault(interval.instrument_id, []).append(interval)
    if grouped.keys() != by_instrument.keys():
        raise ValueError("intervals must cover every instrument and no unknown instruments")
    for instrument_id, rows in grouped.items():
        if len(rows) != experiment.step_count:
            raise ValueError("observations must cover the complete grid")
        observations = tuple(rows)
        series = by_instrument[instrument_id]
        validate_interval_partition(
            series, observations, observation_blocks(observations, config), config
        )
        for interval in series:
            _validate_interval_statistics(interval, observations, statistics_policy)
