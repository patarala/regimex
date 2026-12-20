"""Direction semantics, honest observation coverage, and interval decoding."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import accumulate

import pytest
from pydantic import ValidationError

from regimex.contracts import Instrument, Observation
from regimex.directions import (
    DIRECTION_POLICY_4_2,
    AnalysisConfig,
    Direction,
    DirectionAnnotations,
    DirectionInterval,
    observation_blocks,
    summarize_interval,
)
from regimex.storage import content_hash

pytest.importorskip("numpy")

import numpy as np

from regimex import duration_decoder as decoder
from regimex import segmentation


@dataclass(frozen=True)
class AnalyticGrid:
    experiment_id: str
    step_count: int
    instruments: tuple[Instrument, ...]
    observations: tuple[Observation, ...]


def experiment(
    prices: Sequence[float | None], counts: Sequence[int | None] | None = None
) -> AnalyticGrid:
    counts = counts if counts is not None else [1] * len(prices)
    return AnalyticGrid(
        experiment_id="analytic",
        step_count=len(prices),
        instruments=(
            Instrument(instrument_id="A/Q", base_asset="A", quote_asset="Q", initial_price=100.0),
        ),
        observations=tuple(
            Observation(
                instrument_id="A/Q",
                step=step,
                last_price=price,
                trade_count=count,
                trade_volume=float(count) if count is not None else None,
                buy_order_count=None,
                buy_order_volume=None,
                sell_order_count=None,
                sell_order_volume=None,
                best_bid=None,
                best_ask=None,
            )
            for step, (price, count) in enumerate(zip(prices, counts, strict=True))
        ),
    )


@pytest.mark.parametrize("factor,direction", [(1.1, Direction.GROWTH), (0.9, Direction.DECLINE)])
def test_slow_sustained_movement_covers_the_whole_experiment(
    factor: float, direction: Direction
) -> None:
    data = experiment([100 * math.exp(math.log(factor) * step / 511) for step in range(512)])
    annotations = segmentation.annotate(data)
    assert len(annotations.intervals) == 1
    interval = annotations.intervals[0]
    assert (interval.start, interval.stop, interval.direction) == (0, 512, direction)
    assert interval.statistics.price_change_percent == pytest.approx(100 * (factor - 1))
    assert annotations.reference_kind == "automatic"


@pytest.mark.parametrize("noise", [1e154, 1e155])
def test_prohibitive_split_penalty_keeps_one_eligible_piece(noise: float) -> None:
    config = AnalysisConfig(noise_floor=noise)
    values = np.linspace(0, 0.5, 96)
    annotations = segmentation.annotate(experiment(np.exp(values).tolist()), config)
    assert [(i.start, i.stop, i.direction) for i in annotations.intervals] == [
        (0, 96, Direction.GROWTH)
    ]
    for count in (3, 75):
        sparse = values.copy()
        sparse[count:] = np.nan
        with pytest.raises(ValueError, match="cannot be partitioned"):
            segmentation._pieces(sparse, config)


def test_piece_search_preserves_earliest_tied_cuts_and_fractional_price_coverage() -> None:
    steps = np.arange(48)
    executed = steps % 3 == 0
    config = AnalysisConfig(min_duration=4, minimum_observations=2, noise_floor=0.01)
    coverage = np.ones(48, dtype=bool)
    reversal = np.abs(steps - 24) / 8
    observed = np.where(executed, reversal, np.nan)
    # Cuts 22, 23 and 24 fit the same execution prices on either side.
    assert segmentation._pieces(observed, config, price_coverage=coverage) == [(0, 22), (22, 48)]
    wave = np.where(executed, np.abs(steps % 24 - 12) / 8, np.nan)
    assert segmentation._pieces(wave, config, price_coverage=coverage) == [
        (0, 10),
        (10, 22),
        (22, 34),
        (34, 48),
    ]
    coverage[13:18] = False
    observed[~coverage] = np.nan
    assert segmentation._pieces(observed, config, price_coverage=coverage) == [(0, 25), (25, 48)]


@pytest.mark.parametrize(
    "duration,threshold,period,missing,expected",
    [
        # A proposed replacement cut loses coverage again at later endpoints.
        (4, 13 / 16, 9, [1, 10, 13], [(0, 16)]),
        # A masked start can recover when one more price arrives.
        (2, 0.8, 10, [8, 9], [(0, 4), (4, 9), (9, 16)]),
    ],
)
def test_missing_prices_cannot_eliminate_a_later_winning_start(
    duration: int,
    threshold: float,
    period: int,
    missing: list[int],
    expected: list[tuple[int, int]],
) -> None:
    config = AnalysisConfig(
        min_duration=duration, minimum_observations=2, minimum_price_coverage=threshold
    )
    values = np.abs(np.arange(16) % period - period // 2) * 0.01
    values[missing] = np.nan
    assert segmentation._pieces(values, config) == expected


def test_last_cut_can_follow_the_entire_intermediate_search_range() -> None:
    config = AnalysisConfig(min_duration=2, minimum_observations=2)
    values = np.minimum(np.abs(np.arange(16) - 5), 4) * 0.01
    values[8] = np.nan
    # Starts 8 and later can go directly to the end. Removing them from
    # the final comparison too would lose the best cut on the plateau.
    assert segmentation._pieces(values, config) == [(0, 2), (2, 5), (5, 10), (10, 16)]


def test_executions_before_the_first_legal_cut_cannot_support_a_second_piece() -> None:
    values = np.full(64, np.nan)
    values[:16:2] = [0.0, 0.02] * 4
    coverage = np.ones(64, dtype=bool)
    assert segmentation._pieces(values, AnalysisConfig(), price_coverage=coverage) == [(0, 64)]


@pytest.mark.parametrize(
    "duration,minimum,spacing",
    [(32, 4, 1), (12, 4, 3), (3, 8, 4), (7, 2, 1)],
)
def test_pruned_fit_matches_all_predecessors(
    duration: int, minimum: int, spacing: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = AnalysisConfig(min_duration=duration, minimum_observations=minimum)
    rng = np.random.default_rng(8143)
    steps = np.arange(519)
    coverage = np.ones(len(steps), dtype=bool)
    # Adjacent tied cuts, a smooth reversal and a brief gap in execution evidence.
    cases = [
        np.cumsum(rng.standard_normal(len(steps))) * 0.002,
        np.abs(steps % 120 - 60) * 0.003,
        np.sin(steps / 22) * 0.02 + rng.standard_normal(len(steps)) * 0.0002,
    ]
    for values in cases:
        values[(steps % spacing != 0) | ((steps > 135) & (steps < 171))] = np.nan
        pruned = segmentation._pieces(values, config, price_coverage=coverage)
        with monkeypatch.context() as context:
            context.setattr(segmentation, "_fit_pruning_slack", lambda *_: math.inf)
            context.setattr(segmentation, "_apply_partition_bounds", lambda *_: None)
            exhaustive = segmentation._pieces(values, config, price_coverage=coverage)
        assert pruned == exhaustive


@pytest.mark.parametrize("gap", ["isolated", "clustered", "scattered"])
def test_sparse_execution_fits_with_missing_prices_match_unpruned_search(
    gap: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = AnalysisConfig()
    rng = np.random.default_rng(90731)
    steps = np.arange(523)
    available = {
        "isolated": steps != 121,
        "clustered": steps % 125 >= 20,
        "scattered": rng.random(len(steps)) > 0.14,
    }[gap]
    prices = np.sin(steps * 0.029) * 0.024 + rng.normal(0.0, 0.0003, len(steps))
    values = np.where(available & (steps % 3 == 0), prices, np.nan)
    pruned = segmentation._pieces(values, config, price_coverage=available)
    assert len(pruned) > 2
    monkeypatch.setattr(segmentation, "_fit_pruning_slack", lambda *_: math.inf)
    monkeypatch.setattr(segmentation, "_apply_partition_bounds", lambda *_: None)
    assert segmentation._pieces(values, config, price_coverage=available) == pruned


def test_generated_annotations_check_the_declared_grid_length() -> None:
    data = experiment([100.0] * 64)
    truncated = replace(data, step_count=data.step_count + 1)
    with pytest.raises(ValueError, match="observations must cover the complete grid"):
        segmentation.annotate(truncated)


@pytest.mark.parametrize(("sign", "direction"), [(1, Direction.GROWTH), (-1, Direction.DECLINE)])
def test_fit_quality_of_a_small_trend_scales_with_its_variance(
    sign: int, direction: Direction
) -> None:
    prices = 100 * np.exp(sign * np.linspace(0, 2e-10, 32))
    config = AnalysisConfig(minimum_relative_change=1e-10)
    small_trend = segmentation.annotate(experiment(prices.tolist()), config)
    assert [item.direction for item in small_trend.intervals] == [direction]
    previous = segmentation.annotate(
        experiment(prices.tolist()), config, policy="retrospective-directions/3.0"
    )
    assert [item.direction for item in previous.intervals] == [Direction.SIDEWAYS]
    flat = segmentation.annotate(experiment([float(prices[0])] * 32), config)
    assert [item.direction for item in flat.intervals] == [Direction.SIDEWAYS]


@pytest.mark.parametrize(("sign", "direction"), [(1, Direction.GROWTH), (-1, Direction.DECLINE)])
def test_small_oscillations_do_not_imply_a_change_of_price_level(
    sign: int, direction: Direction
) -> None:
    steps = np.arange(32)
    prices = np.exp(sign * (0.00018 * steps + 0.0004 * np.sin(0.75 * steps)))
    data = experiment(prices.tolist())
    (previous,) = segmentation.annotate(data, policy="retrospective-directions/4.1").intervals
    (current,) = segmentation.annotate(data).intervals
    assert previous.direction == Direction.SIDEWAYS
    assert segmentation.annotate(data, policy=DIRECTION_POLICY_4_2).intervals == (current,)
    assert (current.start, current.stop, current.direction) == (0, 32, direction)
    assert current.statistics == previous.statistics


def test_isolated_execution_affects_observed_statistics_but_not_the_fitted_trend() -> None:
    prices = [100 * math.exp(0.00016 * step) for step in range(64)]
    clean = experiment(prices)
    prices[32] *= 0.97
    data = experiment(prices)
    (current,) = segmentation.annotate(data).intervals
    (previous,) = segmentation.annotate(data, policy="retrospective-directions/4.0").intervals
    assert previous.direction == Direction.SIDEWAYS
    assert segmentation.annotate(data, policy=DIRECTION_POLICY_4_2).intervals == (current,)
    assert (current.start, current.stop, current.direction) == (0, 64, Direction.GROWTH)
    assert current.statistics == previous.statistics == summarize_interval(data.observations, 0, 64)
    assert current.statistics != summarize_interval(clean.observations, 0, 64)


@pytest.mark.parametrize("scale", [0.01, 100.0, 1e100])
@pytest.mark.parametrize("sign", [-1, 1])
def test_short_return_to_the_same_level_cannot_establish_drift(scale: float, sign: int) -> None:
    data = experiment([scale * math.exp(sign * 0.012 * (6 <= i < 12)) for i in range(32)])
    (previous,) = segmentation.annotate(data, policy="retrospective-directions/4.3").intervals
    (current,) = segmentation.annotate(data).intervals
    assert previous.direction == (Direction.DECLINE if sign > 0 else Direction.GROWTH)
    assert (current.start, current.stop, current.direction) == (0, 32, Direction.SIDEWAYS)
    assert current.statistics == previous.statistics


@pytest.mark.parametrize("where", [0, 31])
@pytest.mark.parametrize(("sign", "direction"), [(1, Direction.GROWTH), (-1, Direction.DECLINE)])
def test_one_displaced_edge_price_does_not_hide_drift(
    where: int, sign: int, direction: Direction
) -> None:
    data = experiment(
        [100 * math.exp(sign * 0.012 * i / 31 + 0.04 * (i == where)) for i in range(32)]
    )
    (current,) = segmentation.annotate(data).intervals
    assert (current.start, current.stop, current.direction) == (0, 32, direction)
    assert current.statistics == summarize_interval(data.observations, 0, 32)


@pytest.mark.parametrize("offset", [-0.025, 0.025])
@pytest.mark.parametrize("sign", [-1, 1])
def test_two_discontinuities_leave_a_shared_slope_on_irregular_trades(
    sign: int, offset: float
) -> None:
    prices: list[float] = []
    counts = []
    for i in range(42):
        trade = i % 5 in (0, 1, 3) or i in (12, 14, 29, 41)
        change = sign * 0.02 * i / 41 + 0.025 * (i >= 12) + offset * (i >= 29)
        prices.append(100 * math.exp(change) if trade else prices[-1])
        counts.append(int(trade))
    data = experiment(prices, counts)
    result = segmentation.annotate(data)
    result.validate_for(data)
    (interval,) = result.intervals
    assert interval.direction == (Direction.GROWTH if sign > 0 else Direction.DECLINE)
    assert interval.statistics == summarize_interval(data.observations, 0, 42)


def test_lone_price_before_a_long_gap_cannot_extend_the_fitted_movement() -> None:
    # The last four independent prices move by less than the direction threshold.
    prices = [125.0] * 28 + [100.0, 100.1, 100.2, 100.3]
    data = experiment(prices, [1] + [0] * 27 + [1] * 4)
    (interval,) = segmentation.annotate(data).intervals
    assert interval.direction == Direction.SIDEWAYS


def test_repeated_progress_on_a_coarse_price_grid_remains_visible() -> None:
    data = experiment([100.0 + i // 8 for i in range(32)])
    (interval,) = segmentation.annotate(data).intervals
    assert interval.direction == Direction.GROWTH


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("amplitude", [0.0, 1e-8, 0.025])
def test_price_rounding_cannot_turn_a_two_step_staircase_sideways(
    sign: int, amplitude: float
) -> None:
    prices = [
        100.0 + sign * (2 * (i >= 8) + 3 * (i >= 20)) + amplitude * math.sin(1.7 * i)
        for i in range(32)
    ]
    (interval,) = segmentation.annotate(experiment(prices)).intervals
    assert interval.direction == (Direction.GROWTH if sign > 0 else Direction.DECLINE)


@pytest.mark.parametrize(
    "offsets",
    [
        [0] * 8 + [1] * 8,
        [0] * 8 + [1, 1] + [0] * 8,
        [0] * 8 + [1, 0, 1] + [0] * 8,
        [0, 0, 1, 0],
    ],
)
def test_price_filter_preserves_level_shifts_and_ambiguous_reversals(offsets: list[int]) -> None:
    values = np.asarray(offsets, dtype=np.float64) * 0.05
    filtered = segmentation._fit_prices_without_isolated_prints(values, AnalysisConfig())
    np.testing.assert_array_equal(filtered, values)


def test_price_filter_interpolates_between_executions_on_the_original_grid() -> None:
    values = np.array([0, 0, 0, 0, np.nan, 0.02, np.nan, np.nan, 0.001, 0.001])
    expected = values.copy()
    expected[5] = 0.001 * (5 - 3) / (8 - 3)
    actual = segmentation._fit_prices_without_isolated_prints(values, AnalysisConfig())
    np.testing.assert_allclose(actual, expected)
    assert values[5] == 0.02


def test_execution_support_is_distinct_from_price_coverage_and_unknown_activity() -> None:
    prices = [100.0] * 8 + [102.0] * 12 + [105.0] * 12
    counts = [int(step in (0, 8, 20)) for step in range(len(prices))]
    sparse = experiment(prices, counts)
    (interval,) = segmentation.annotate(sparse).intervals
    assert interval.status == "observed" and interval.direction == Direction.SIDEWAYS
    assert interval.statistics.price_coverage == 1.0
    unknown = experiment(prices, [None] * len(prices))
    assert segmentation.annotate(unknown).intervals[0].direction == Direction.GROWTH


def test_unversioned_annotation_document_keeps_its_original_policy() -> None:
    data = experiment([100.0] * 64)
    old = segmentation.annotate(data, policy="retrospective-directions/3.1")
    restored = DirectionAnnotations.model_validate_json(old.model_dump_json(exclude={"policy"}))
    assert restored == old


def test_annotation_grid_rejects_undeclared_observations_and_duplicate_instruments() -> None:
    data = experiment([100.0] * 32)
    marked = segmentation.annotate(data)
    other = data.observations[0].model_copy(update={"instrument_id": "B/Q"})
    extra = replace(data, observations=(*data.observations, other))
    duplicate = replace(data, instruments=(*data.instruments, data.instruments[0]))
    for grid, error in ((extra, "undeclared instrument"), (duplicate, "more than once")):
        with pytest.raises(ValueError, match=error):
            marked.validate_for(grid)
        with pytest.raises(ValueError, match=error):
            segmentation.annotate(grid)


def test_close_prices_preserve_change_and_return_variability() -> None:
    first = 9_000_000_000_000_000.0
    last = first + 1
    rows = experiment([first, last, first]).observations
    change = summarize_interval(rows, 0, 2).price_change_percent
    assert change == pytest.approx(100 / first, rel=1e-15, abs=0)
    stats = summarize_interval(rows, 0, 3)
    assert stats.return_count == 2
    assert stats.return_std == pytest.approx(math.log1p(1 / first), rel=1e-15, abs=0)


def test_small_weight_offsets_an_unrepresentable_noise_variance() -> None:
    values = np.r_[np.linspace(0, 1, 48), np.linspace(1, 0, 48)]
    pieces = segmentation._pieces(
        values, AnalysisConfig(noise_floor=1e155, boundary_penalty=1e-318)
    )
    assert pieces == [(0, 48), (48, 96)]


@pytest.mark.parametrize(
    ("factor", "direction"),
    [
        (Decimal("1.005"), Direction.GROWTH),
        (1 / Decimal("1.005"), Direction.DECLINE),
        (Decimal("1.00499999"), Direction.SIDEWAYS),
    ],
)
def test_fitted_movement_at_threshold_is_independent_of_price_units(
    factor: Decimal, direction: Direction
) -> None:
    for scale in (Decimal("0.01"), Decimal(1), Decimal(10), Decimal("1e200")):
        data = experiment([float(scale * factor ** (Decimal(step) / 31)) for step in range(32)])
        intervals = segmentation.annotate(data).intervals
        assert [(i.start, i.stop, i.direction) for i in intervals] == [(0, 32, direction)]


@pytest.mark.parametrize(("sign", "direction"), [(1, Direction.GROWTH), (-1, Direction.DECLINE)])
def test_half_explained_variance_is_inclusive_across_price_units(
    sign: int, direction: Direction
) -> None:
    # Equal log increments give R² = 1/2 after fitting the change in level.
    # The unrounded fit is the same in dollars and cents.
    levels = ([0] * 4 + [1, 2] + [3] * 4)[::sign]
    counts = [int(i % 4 == 0) for i in range(40)]
    stricter = AnalysisConfig(minimum_directional_fit=0.500000000001)
    for scale in (Decimal("0.01"), Decimal(100), Decimal(10000)):
        prices = [float(scale * Decimal("1.01") ** level) for level in levels for _ in range(4)]
        data = experiment(prices, counts)
        (at_threshold,) = segmentation.annotate(data).intervals
        (below_threshold,) = segmentation.annotate(data, stricter).intervals
        assert (at_threshold.start, at_threshold.stop, at_threshold.direction) == (0, 40, direction)
        assert below_threshold.direction == Direction.SIDEWAYS


@pytest.mark.parametrize(("sign", "direction"), [(1, Direction.GROWTH), (-1, Direction.DECLINE)])
def test_large_level_change_preserves_the_fit_of_irregular_executions(
    sign: int, direction: Direction
) -> None:
    # Within each level the time differences are (3, 9) and the log changes
    # are proportional to (2, 1). R² = (3*2 + 9*1)² / ((3² + 9²) * (2² + 1²)) = 1/2.
    ratio = Decimal("1.0036")
    shift = Decimal("1.5")
    levels = [Decimal(1), ratio**2, shift, shift * ratio][::sign]
    widths = (3, 4, 9, 16) if sign > 0 else (9, 4, 3, 16)
    counts = [int(i == 0) for width in widths for i in range(width)]
    for scale in (Decimal(1), Decimal(100), Decimal(10000)):
        prices = [
            float(scale * price)
            for price, width in zip(levels, widths, strict=True)
            for _ in range(width)
        ]
        data = experiment(prices, counts)
        (interval,) = segmentation.annotate(data).intervals
        assert (interval.start, interval.stop, interval.direction) == (0, 32, direction)


def four_executions(
    prices: tuple[Decimal, Decimal, Decimal, Decimal],
    widths: tuple[int, int, int, int],
    scale: Decimal,
    *,
    opening: float | None = None,
) -> AnalyticGrid:
    closes = [float(scale * p) for p, w in zip(prices, widths, strict=True) for _ in range(w)]
    counts = [int(i == 0) for width in widths for i in range(width)]
    if opening is not None:
        closes.insert(0, opening)
        counts.insert(0, 0)
    return experiment(closes, counts)


@pytest.mark.parametrize("opening", [None, 99.0, 100.0])
@pytest.mark.parametrize("shift", [Decimal("1.1"), Decimal("0.001"), Decimal("1e-100")])
def test_sparse_fit_at_half_explained_variance_ignores_units_and_carried_open(
    opening: float | None,
    shift: Decimal,
) -> None:
    # Within-level time differences (1, 3) and log movements (2, 1) give R² = 1/2.
    ratio = Decimal("1.0004")
    levels = (Decimal(1), ratio**2, shift, shift * ratio)
    stricter = AnalysisConfig(minimum_directional_fit=0.500000000001)
    for scale in (Decimal(1), Decimal(100), Decimal("0.001"), Decimal("1e200")):
        data = four_executions(levels, (1, 27, 3, 1), scale, opening=opening)
        (interval,) = segmentation.annotate(data).intervals
        assert interval.direction == Direction.GROWTH
        (below,) = segmentation.annotate(data, stricter).intervals
        assert below.direction == Direction.SIDEWAYS


def test_sparse_movement_at_threshold_survives_extrapolation_between_levels() -> None:
    ratio = Decimal("1.005") ** (Decimal(1) / 33)
    shift = Decimal("1.05")
    levels = (Decimal(1), ratio, shift, shift * ratio)
    stricter = AnalysisConfig(minimum_relative_change=0.005000000001)
    for scale in (Decimal(1), Decimal(100), Decimal("0.01"), Decimal("1e200")):
        data = four_executions(levels, (1, 31, 1, 1), scale)
        (interval,) = segmentation.annotate(data).intervals
        assert interval.direction == Direction.GROWTH
        (below,) = segmentation.annotate(data, stricter).intervals
        assert below.direction == Direction.SIDEWAYS


def test_level_shift_cannot_hide_small_perfectly_aligned_changes() -> None:
    ratio = Decimal("1.000000001")
    shift = Decimal(2)
    config = AnalysisConfig(minimum_relative_change=1e-8)
    for scale in (Decimal(1), Decimal(100)):
        levels = (Decimal(1), ratio, shift, shift * ratio)
        data = four_executions(levels, (1, 29, 1, 1), scale)
        (interval,) = segmentation.annotate(data, config).intervals
        assert interval.direction == Direction.GROWTH


@pytest.mark.parametrize("noisy", [False, True])
def test_flat_and_oscillating_flat_prices_have_one_sideways_interval(noisy: bool) -> None:
    data = experiment(
        [100 * math.exp(0.01 * math.sin(step / 2)) if noisy else 100.0 for step in range(512)]
    )
    annotations = segmentation.annotate(data)
    assert len(annotations.intervals) == 1
    assert annotations.intervals[0].direction == Direction.SIDEWAYS
    assert annotations.intervals[0].statistics.return_std is not None
    if noisy:
        assert annotations.intervals[0].statistics.return_std > 0.001


def test_reversal_has_two_sustained_directions_and_no_tiny_fragments() -> None:
    data = experiment([100 * math.exp(0.001 * min(step, 511 - step)) for step in range(512)])
    annotations = segmentation.annotate(data)
    assert [item.direction for item in annotations.intervals] == [
        Direction.GROWTH,
        Direction.DECLINE,
    ]
    assert abs(annotations.intervals[0].stop - 256) <= 2
    assert all(item.stop - item.start >= 32 for item in annotations.intervals)


def test_growth_then_plateau_preserves_both_interpretations() -> None:
    data = experiment([100 * math.exp(0.001 * min(step, 255)) for step in range(512)])
    annotations = segmentation.annotate(data)
    assert [item.direction for item in annotations.intervals] == [
        Direction.GROWTH,
        Direction.SIDEWAYS,
    ]
    assert abs(annotations.intervals[0].stop - 256) <= 2


def test_isolated_level_change_does_not_create_a_one_step_direction() -> None:
    data = experiment([100.0] * 256 + [120.0] * 256)
    annotations = segmentation.annotate(data)
    assert len(annotations.intervals) == 1
    assert annotations.intervals[0].direction == Direction.SIDEWAYS
    assert annotations.intervals[0].statistics.price_change_percent == pytest.approx(20)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    ("length", "spacing", "change"), [(4, 1, 1), (32, 8, 24), (192, 8, 24), (4096, 8, 4088)]
)
def test_one_price_change_cannot_establish_a_trend(
    length: int, spacing: int, change: int, sign: int
) -> None:
    prices = [100.0] * change + [100.0 + sign] * (length - change)
    data = experiment(prices, [int(i % spacing == 0) for i in range(length)])
    (interval,) = segmentation.annotate(data).intervals
    assert (interval.start, interval.stop, interval.direction) == (0, length, Direction.SIDEWAYS)
    assert interval.statistics == summarize_interval(data.observations, 0, length)


def test_saved_policy_replays_the_trend_it_fitted_across_a_single_level_change() -> None:
    data = experiment([100.0] * 24 + [101.0] * 168, [int(i % 8 == 0) for i in range(192)])
    previous = segmentation.annotate(data, policy=DIRECTION_POLICY_4_2)
    assert [(s.start, s.stop, s.direction) for s in previous.intervals] == [
        (0, 32, Direction.GROWTH),
        (32, 192, Direction.SIDEWAYS),
    ]
    assert content_hash(previous.model_dump(mode="json")) == (
        "fa962bbd103f46126b10d7245132b031be914f45f4169be450de0dbd27d14850"
    )


@pytest.mark.parametrize(("sign", "direction"), [(1, Direction.GROWTH), (-1, Direction.DECLINE)])
@pytest.mark.parametrize("gap", ["insufficient_data", "no_trades"])
def test_price_changes_use_independent_measurements_in_each_available_block(
    sign: int, direction: Direction, gap: str
) -> None:
    # The initial carried close and the short gap give no independent prices.
    prices: list[float | None] = [100.0] * 3
    prices.extend([101.0] * 28 + [102.0])
    counts: list[int | None] = [int(i in (3, 11, 19, 31)) for i in range(32)]
    prices[12] = counts[12] = None
    prices.extend([None if gap == "insufficient_data" else 102.0] * 32)
    counts.extend([None if gap == "insufficient_data" else 0] * 32)
    # The second block has exactly two independent price changes and a measurable trend.
    prices.extend([100.0] * 16 + [100.0 + sign] * 8 + [100.0 + 2 * sign] * 8)
    counts.extend(int(i % 8 == 0) for i in range(32))
    data = experiment(prices, counts)
    labels = segmentation.annotate(data)
    labels.validate_for(data)
    assert [(s.start, s.stop, s.direction) for s in labels.intervals] == [
        (0, 32, Direction.SIDEWAYS),
        (32, 64, None),
        (64, 96, direction),
    ]
    assert labels.intervals[1].status == gap


@pytest.mark.parametrize("length", [16, 32, 48, 63, 64, 96])
@pytest.mark.parametrize("offset", [-0.2, 0.2])
def test_short_level_offset_does_not_supply_sustained_direction(length: int, offset: float) -> None:
    data = experiment([100 * math.exp(offset * (step >= length // 2)) for step in range(length)])
    result = segmentation.annotate(data)
    assert [(item.start, item.stop, item.direction) for item in result.intervals] == [
        (0, length, Direction.SIDEWAYS)
    ]
    assert result.intervals[0].statistics.price_change_percent == pytest.approx(
        100 * math.expm1(offset)
    )


@pytest.mark.parametrize("length", [16, 32, 48, 63, 64, 96])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset", [-0.2, 0.0, 0.2])
def test_short_sustained_drift_survives_an_independent_level_offset(
    length: int, sign: int, offset: float
) -> None:
    data = experiment(
        [
            100 * math.exp(sign * 0.01 * step / (length - 1) + offset * (step >= length // 2))
            for step in range(length)
        ]
    )
    result = segmentation.annotate(data)
    assert [(item.start, item.stop, item.direction) for item in result.intervals] == [
        (0, length, Direction.GROWTH if sign > 0 else Direction.DECLINE)
    ]


@pytest.mark.parametrize("length", [16, 32, 48, 63, 64, 96])
def test_short_reversal_does_not_invent_a_net_direction(length: int) -> None:
    data = experiment(
        [
            100 * math.exp(0.1 * min(step, length - 1 - step) / (length - 1))
            for step in range(length)
        ]
    )
    result = segmentation.annotate(data)
    expected = [Direction.SIDEWAYS] if length < 64 else [Direction.GROWTH, Direction.DECLINE]
    assert [item.direction for item in result.intervals] == expected
    result.validate_for(data)


@pytest.mark.parametrize("length", [16, 32, 48, 63, 64, 96])
@pytest.mark.parametrize("sign", [-1, 0, 1])
def test_short_noisy_drift_and_oscillating_plateau(length: int, sign: int) -> None:
    data = experiment(
        [
            100 * math.exp(sign * 0.01 * step / (length - 1) + 0.001 * math.sin(step * 1.23))
            for step in range(length)
        ]
    )
    result = segmentation.annotate(data)
    direction = (
        Direction.GROWTH if sign > 0 else Direction.DECLINE if sign < 0 else Direction.SIDEWAYS
    )
    assert [(item.start, item.stop, item.direction) for item in result.intervals] == [
        (0, length, direction)
    ]


@pytest.mark.parametrize("price_scale", [0.01, 100.0, 1000000.0])
@pytest.mark.parametrize("movement", [-0.01, 0.0, 0.01])
def test_level_offset_evidence_preserves_timestamps_missingness_and_price_units(
    price_scale: float, movement: float
) -> None:
    prices = [
        price_scale * math.exp(movement * step / 47 + 0.2 * (step >= 24)) if step % 7 != 3 else None
        for step in range(48)
    ]
    data = experiment([None] * 64 + prices + [None] * 64)
    result = segmentation.annotate(data)
    expected = (
        Direction.GROWTH
        if movement > 0
        else Direction.DECLINE
        if movement < 0
        else Direction.SIDEWAYS
    )
    assert [(item.start, item.stop, item.direction) for item in result.intervals] == [
        (0, 64, None),
        (64, 112, expected),
        (112, 176, None),
    ]
    assert result.intervals[1].statistics.price_coverage == pytest.approx(41 / 48)
    result.validate_for(data)


def drift_with_level_offset(drift_per_step: float, jump_factor: float) -> AnalyticGrid:
    """A smooth log-price slope with one independent midpoint level offset."""
    return experiment(
        [
            100 * math.exp(drift_per_step * step) * (jump_factor if step >= 256 else 1)
            for step in range(512)
        ]
    )


@pytest.mark.parametrize("drift_per_step", [-0.000001, 0.000001])
@pytest.mark.parametrize("jump_factor", [0.8, 1.2])
def test_level_offset_does_not_turn_subthreshold_drift_into_direction(
    drift_per_step: float, jump_factor: float
) -> None:
    config = AnalysisConfig()
    assert abs(math.expm1(drift_per_step * 511)) < config.minimum_relative_change
    for data in (
        drift_with_level_offset(drift_per_step, 1.0),
        drift_with_level_offset(0.0, jump_factor),
        drift_with_level_offset(drift_per_step, jump_factor),
    ):
        annotations = segmentation.annotate(data, config)
        assert [(item.start, item.stop, item.direction) for item in annotations.intervals] == [
            (0, 512, Direction.SIDEWAYS)
        ]


@pytest.mark.parametrize(
    "drift_per_step, jump_factor, direction",
    [(0.0001, 0.8, Direction.GROWTH), (-0.0001, 1.2, Direction.DECLINE)],
)
def test_opposing_level_offset_does_not_reverse_supported_drift(
    drift_per_step: float, jump_factor: float, direction: Direction
) -> None:
    annotations = segmentation.annotate(drift_with_level_offset(drift_per_step, jump_factor))
    assert [(item.start, item.stop, item.direction) for item in annotations.intervals] == [
        (0, 512, direction)
    ]
    change = annotations.intervals[0].statistics.price_change_percent
    assert change is not None
    assert change * drift_per_step < 0


@pytest.mark.parametrize("drift_per_step", [-0.000001, 0.0, 0.000001])
@pytest.mark.parametrize("offset", [-0.1, 0.1])
def test_repeated_resolved_level_offsets_do_not_accumulate_as_trend(
    drift_per_step: float, offset: float
) -> None:
    data = experiment(
        [100 * math.exp(drift_per_step * step + offset * (step // 128)) for step in range(512)]
    )
    annotations = segmentation.annotate(data)
    assert [(item.start, item.stop, item.direction) for item in annotations.intervals] == [
        (0, 512, Direction.SIDEWAYS)
    ]


@pytest.mark.parametrize(
    "drift_per_step, direction", [(0.000015, Direction.GROWTH), (-0.000015, Direction.DECLINE)]
)
def test_supported_movement_accumulates_across_multiple_fitted_levels(
    drift_per_step: float, direction: Direction
) -> None:
    """Each 128-bin slope is subthreshold; their sustained sum exceeds 0.5%."""
    config = AnalysisConfig()
    assert abs(math.expm1(drift_per_step * 127)) < config.minimum_relative_change
    assert abs(math.expm1(drift_per_step * 508)) > config.minimum_relative_change
    data = experiment(
        [100 * math.exp(drift_per_step * step + 0.2 * ((step // 128) % 2)) for step in range(512)]
    )
    annotations = segmentation.annotate(data, config)
    assert [(item.start, item.stop, item.direction) for item in annotations.intervals] == [
        (0, 512, direction)
    ]


@pytest.mark.parametrize("sign", [-1, 1])
def test_flat_piece_breaks_accumulation_of_subthreshold_slopes(sign: int) -> None:
    data = experiment(
        [
            100
            * math.exp(
                sign
                * (
                    0.00003 * min(step, 127)
                    + 0.2 * (step >= 128)
                    + 0.2 * (step >= 384)
                    + 0.00003 * max(step - 384, 0)
                )
            )
            for step in range(512)
        ]
    )
    annotations = segmentation.annotate(data)
    assert [(item.start, item.stop, item.direction) for item in annotations.intervals] == [
        (0, 512, Direction.SIDEWAYS)
    ]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("price_scale", [0.01, 100.0, 1000000.0])
def test_noisy_drift_with_level_offset_is_invariant_to_price_units(
    sign: int, price_scale: float
) -> None:
    data = experiment(
        [
            price_scale
            * math.exp(sign * 0.0001 * step + 0.001 * math.sin(step * 1.23) - 0.2 * (step >= 256))
            for step in range(512)
        ]
    )
    annotations = segmentation.annotate(data)
    assert [(item.start, item.stop, item.direction) for item in annotations.intervals] == [
        (0, 512, Direction.GROWTH if sign > 0 else Direction.DECLINE)
    ]


@pytest.mark.parametrize("settings", [{"version": "1.0"}, {"jump_threshold": 0.025}])
def test_removed_price_event_configuration_is_rejected(settings: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AnalysisConfig.model_validate(settings)


@pytest.mark.parametrize("change", ["previous_version", "events"])
def test_previous_annotation_shape_is_rejected(change: str) -> None:
    annotations = segmentation.annotate(experiment([100.0] * 32))
    payload = annotations.model_dump(mode="json")
    assert payload["schema_version"] == "3.0"
    assert "events" not in payload
    if change == "previous_version":
        payload["schema_version"] = "2.0"
    else:
        payload["events"] = []
    with pytest.raises(ValidationError):
        DirectionAnnotations.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize("previous", ["1.0", "2.0"])
def test_previous_automatic_policy_is_not_silently_reinterpreted(previous: str) -> None:
    payload = segmentation.annotate(experiment([100.0] * 32)).model_dump(mode="json")
    assert payload["policy"] == "retrospective-directions/4.4"
    payload["policy"] = f"retrospective-directions/{previous}"
    with pytest.raises(ValidationError, match="automatic policy"):
        DirectionAnnotations.model_validate_json(json.dumps(payload))


def test_known_no_trades_are_not_observed_sideways_or_missing_counts() -> None:
    no_trades = segmentation.annotate(experiment([100.0] * 64, [0] * 64)).intervals[0]
    unknown = segmentation.annotate(experiment([100.0] * 64, [None] * 64)).intervals[0]
    missing = segmentation.annotate(experiment([None] * 64, [None] * 64)).intervals[0]
    assert no_trades.status == "no_trades" and no_trades.direction is None
    assert no_trades.statistics.trade_count == 0
    assert no_trades.statistics.trade_active_fraction == 0
    assert unknown.status == "observed" and unknown.direction == Direction.SIDEWAYS
    assert unknown.statistics.trade_count is None
    assert unknown.statistics.trade_active_fraction is None
    assert unknown.statistics.trade_count_coverage == 0
    assert missing.status == "insufficient_data" and missing.direction is None
    assert missing.statistics.price_change_percent is None
    assert missing.statistics.return_std is None


def test_short_pauses_and_missing_values_reduce_coverage_without_fragmentation() -> None:
    prices: list[float | None] = [100 + step / 100 for step in range(128)]
    prices[30] = None
    prices[31] = None
    counts: list[int | None] = [1] * 128
    counts[70:72] = [0, 0]
    data = experiment(prices, counts)
    annotations = segmentation.annotate(data)
    assert len(annotations.intervals) == 1
    interval = annotations.intervals[0]
    assert interval.direction == Direction.GROWTH
    assert interval.statistics.price_coverage == 126 / 128
    assert interval.statistics.return_count == 124
    assert interval.statistics.longest_no_trade_run == 2
    assert segmentation.eligible_mask(data.observations, AnalysisConfig()).all()


def test_sustained_gaps_create_explicit_unavailable_intervals() -> None:
    data = experiment([100.0] * 40 + [None] * 40 + [100.0] * 40, [1] * 80 + [0] * 40)
    annotations = segmentation.annotate(data)
    assert [(item.start, item.stop, item.status) for item in annotations.intervals] == [
        (0, 40, "observed"),
        (40, 80, "insufficient_data"),
        (80, 120, "no_trades"),
    ]
    assert segmentation.eligible_mask(data.observations, AnalysisConfig()).sum() == 40


def test_sparse_prices_are_insufficient_without_imputing_a_trend() -> None:
    data = experiment([100.0 if step % 2 == 0 else None for step in range(64)])
    assert observation_blocks(data.observations, AnalysisConfig()) == (
        (0, 64, "insufficient_data"),
    )
    interval = segmentation.annotate(data).intervals[0]
    assert interval.direction is None and interval.statistics.price_coverage == 0.5
    assert interval.statistics.return_count == 0
    assert interval.statistics.return_std is None


def test_observed_sums_disclose_unknown_coverage() -> None:
    data = experiment([None, 100.0, 101.0, None], [None, 0, 3, None])
    stats = summarize_interval(data.observations, 0, 4)
    assert stats.trade_count == 3 and stats.trade_volume == 3.0
    assert stats.trade_count_coverage == 0.5 and stats.trade_volume_coverage == 0.5
    assert stats.trade_active_fraction == 0.5
    assert (stats.first_price_step, stats.last_price_step) == (1, 2)
    assert stats.price_change_percent == pytest.approx(1)
    assert stats.return_count == 1 and stats.return_std is None


def test_decoder_removes_isolated_score_flips_and_keeps_sustained_reversal() -> None:
    data = experiment([100.0] * 128)
    scores = np.full((128, 3), 0.01)
    scores[:64, 1] = 0.98
    scores[64:, 2] = 0.98
    scores[20] = [0.98, 0.01, 0.01]
    scores[90:92] = [0.01, 0.98, 0.01]
    intervals = segmentation.decode(scores, data.observations)
    assert [(item.start, item.stop, item.direction) for item in intervals] == [
        (0, 64, Direction.GROWTH),
        (64, 128, Direction.DECLINE),
    ]


@pytest.mark.parametrize("last_label", [0, 1, 2])
def test_decoder_prefers_the_first_eligible_class_on_a_tie(last_label: int) -> None:
    config = AnalysisConfig(min_duration=4)
    scores = np.full((8, 3), 0.49)
    scores[:4, last_label] = 0.02
    scores[4:] = 0.01
    scores[4:, last_label] = 0.98
    directions = tuple(Direction)
    first_label = next(index for index in range(3) if index != last_label)
    decoded = segmentation.decode(scores, experiment([100.0] * 8).observations, config)
    assert [(item.start, item.stop, item.direction) for item in decoded] == [
        (0, 4, directions[first_label]),
        (4, 8, directions[last_label]),
    ]

    # The preferred split has only three known prices on its left side.
    missing = experiment([100.0, None, 100.0, 100.0] + [100.0] * 4)
    decoded = segmentation.decode(scores, missing.observations, config)
    assert [(item.start, item.stop, item.direction) for item in decoded] == [
        (0, 8, directions[last_label])
    ]


@pytest.mark.parametrize("missing,first_split", [((), 5), ((4, 6), 6), ((8, 10), None)])
def test_each_decoded_piece_needs_enough_known_prices(
    missing: tuple[int, ...], first_split: int | None
) -> None:
    rows = experiment([None if step in missing else 100.0 for step in range(13)]).observations
    scores = np.full((13, 3), 0.01)
    scores[:5] = [0.005, 0.99, 0.005]
    scores[5:10, 2] = 0.98
    scores[10:, 0] = 0.98
    config = AnalysisConfig(min_duration=3, minimum_observations=5, minimum_price_coverage=0.8)
    decoded = segmentation.decode(scores, rows, config)
    expected = (
        [(0, 13, Direction.GROWTH)]
        if first_split is None
        else [(0, first_split, Direction.GROWTH), (first_split, 13, Direction.DECLINE)]
    )
    assert [(item.start, item.stop, item.direction) for item in decoded] == expected


def reference_duration_path(
    prefix_loss: list[list[float]], prices: list[float | None], config: AnalysisConfig
) -> tuple[tuple[int, int, Direction], ...]:
    """Try every eligible split in order and retain the full path for each ending class."""
    directions = tuple(Direction)
    size = len(prices)
    minimum = min(config.min_duration, size)
    known = list(accumulate((price is not None for price in prices), initial=0))
    costs = [[math.inf] * len(directions) for _ in range(size + 1)]
    paths: dict[tuple[int, int], tuple[tuple[int, int, Direction], ...]] = {}
    for stop in range(minimum, size + 1):
        for start in range(stop - minimum + 1):
            count = known[stop] - known[start]
            if (
                count < config.minimum_observations
                or count / (stop - start) < config.minimum_price_coverage
            ):
                continue
            for label, direction in enumerate(directions):
                cost = prefix_loss[stop][label]
                parent = 0
                if start:
                    others = (index for index in range(len(directions)) if index != label)
                    parent = min(others, key=costs[start].__getitem__)
                    # Regrouping the additions changes the chosen split at float64 precision.
                    cost = (
                        costs[start][parent]
                        + cost
                        - prefix_loss[start][label]
                        + config.decoder_switch_penalty
                    )
                if cost < costs[stop][label]:
                    costs[stop][label] = cost
                    path = paths[(start, parent)] if start else ()
                    paths[(stop, label)] = (*path, (start, stop, direction))
    return paths[(size, min(range(len(directions)), key=costs[size].__getitem__))]


@pytest.mark.parametrize(
    "length,minimum,missing_every,coverage,spread,penalty",
    [
        pytest.param(321, 7, 0, 1.0, 1.0, 0.7, id="complete"),
        pytest.param(321, 7, 3, 2 / 3, 1.0, 0.3, id="coverage-at-threshold"),
        pytest.param(321, 4, 0, 1.0, 0.0, 0.0, id="identical-scores"),
        pytest.param(321, 4, 0, 1.0, 2**-47, 0.0, id="nearly-tied-scores"),
        pytest.param(17, 32, 2, 0.5, 1.0, 3.0, id="short-observed-block"),
    ],
)
def test_decoder_matches_exhaustive_split_search(
    length: int, minimum: int, missing_every: int, coverage: float, spread: float, penalty: float
) -> None:
    rng = np.random.default_rng(298)
    weights = 1 + spread * rng.uniform(-0.99, 0.99, size=(length, 3))
    scores = weights / weights.sum(axis=1, keepdims=True)
    prices = [
        None if missing_every and (step + 1) % missing_every == 0 else 100.0
        for step in range(length)
    ]
    config = AnalysisConfig(
        min_duration=minimum, minimum_price_coverage=coverage, decoder_switch_penalty=penalty
    )
    prefix_loss = np.vstack((np.zeros(3), np.cumsum(-np.log(scores), axis=0)))
    expected = reference_duration_path(prefix_loss.tolist(), prices, config)
    decoded = segmentation.decode(scores, experiment(prices).observations, config)
    assert (
        tuple((interval.start, interval.stop, interval.direction) for interval in decoded)
        == expected
    )


@pytest.mark.parametrize("with_gaps", [False, True])
def test_sparse_switches_preserve_duration_coverage_and_original_steps(with_gaps: bool) -> None:
    # Short excursions around a reversal make the pointwise best path infeasible.
    direction = np.repeat([0, 2, 1, 0, 1, 2], [71, 3, 5, 6, 79, 76])
    scores = np.full((len(direction), 3), 0.02)
    scores[np.arange(len(scores)), direction] = 0.96
    prices = [
        None if with_gaps and 56 <= step < 100 and step % 3 else 100.0
        for step in range(len(direction))
    ]
    config = AnalysisConfig(min_duration=10, minimum_observations=14, minimum_price_coverage=0.75)
    cumulative = np.vstack((np.zeros(3), np.cumsum(-np.log(scores), axis=0)))
    expected = reference_duration_path(cumulative.tolist(), prices, config)
    assert 2 <= len(expected) < 6
    intervals = segmentation.decode(scores, experiment(prices).observations, config)
    assert tuple((i.start, i.stop, i.direction) for i in intervals) == expected


@pytest.mark.parametrize("gap_at_boundary", [False, True])
def test_distant_switch_costs_preserve_tied_boundary_choices(gap_at_boundary: bool) -> None:
    labels = np.repeat([0, 1, 2, 1, 0, 2], 20)
    labels[7] = 1  # A single contrary observation cannot become a separate interval.
    scores = np.full((len(labels), 3), 0.1)
    scores[np.arange(len(labels)), labels] = 0.8
    scores[39] = [0.1, 0.45, 0.45]  # Either neighboring label has the same loss.
    config = AnalysisConfig(min_duration=5, minimum_observations=5, decoder_switch_penalty=3)
    prices = [None if gap_at_boundary and i in (38, 40) else 100.0 for i in range(len(scores))]
    losses = -np.log(scores)
    changes = np.flatnonzero(np.diff(scores.argmax(axis=1))) + 1
    known = np.r_[0, np.cumsum([p is not None for p in prices])]
    possible = decoder._possible_switches(losses, known, changes, config, 5, 1e-8)
    assert {20, 39, 40, 60, 80, 100}.issubset(possible)
    assert 10 not in possible  # Local flanks alone cannot rule out this switch.
    cumulative = np.vstack((np.zeros(3), np.cumsum(losses, axis=0)))
    expected = reference_duration_path(cumulative.tolist(), prices, config)
    spans = segmentation.decode_spans(scores, experiment(prices).observations, config)
    assert tuple((s.start, s.stop, s.direction) for s in spans) == expected


def test_competitive_starts_on_a_compressed_grid_use_original_price_counts() -> None:
    steps = np.arange(864)
    labels = steps // 16 % 3
    labels[3] = 2
    scores = np.full((len(steps), 3), 0.05)
    scores[steps, labels] = 0.90
    prices = [None if step % 17 == 6 else 100.0 for step in steps]
    config = AnalysisConfig(min_duration=8)
    known = np.r_[0, np.cumsum([price is not None for price in prices])]
    losses = -np.log(scores)
    changes = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    possible = decoder._possible_switches(losses, known, changes, config, 8, 1e-8)
    assert 256 <= len(possible) < len(steps) // 2
    prefix = np.vstack((np.zeros(3), np.cumsum(losses, axis=0)))
    expected = reference_duration_path(prefix.tolist(), prices, config)
    assert tuple(decoder.decode_block(scores, known, config)) == expected


def test_observation_count_can_set_a_longer_minimum_than_duration() -> None:
    rng = np.random.default_rng(413)
    weights = rng.uniform(0.01, 1, (271, 3))
    scores = weights / weights.sum(axis=1, keepdims=True)
    config = AnalysisConfig(min_duration=2, minimum_observations=36)
    prefix = np.vstack((np.zeros(3), np.cumsum(-np.log(scores), axis=0)))
    expected = reference_duration_path(prefix.tolist(), [100.0] * len(scores), config)
    assert tuple(decoder.decode_block(scores, None, config)) == expected


@pytest.mark.parametrize("middle_gain,kept", [(5.0, False), (7.0, True)])
def test_omitting_a_middle_run_can_save_two_switch_penalties(
    middle_gain: float, kept: bool
) -> None:
    config = AnalysisConfig(min_duration=32, decoder_switch_penalty=3)
    weights = np.tile([0.96, 0.02, 0.02], (160, 1))
    weights[64:96] = [1.0, math.exp(middle_gain / 32), 0.01]
    scores = weights / weights.sum(axis=1, keepdims=True)
    rows = experiment([100.0] * len(scores)).observations
    expected = (
        [(0, 64, Direction.SIDEWAYS), (64, 96, Direction.GROWTH), (96, 160, Direction.SIDEWAYS)]
        if kept
        else [(0, 160, Direction.SIDEWAYS)]
    )
    assert [
        (i.start, i.stop, i.direction) for i in segmentation.decode(scores, rows, config)
    ] == expected


def test_uniform_winner_preserves_the_class_order_of_cumulative_costs() -> None:
    # The second probability wins every step by one ULP. Its accumulated
    # log loss can still round to exactly the first class's accumulated loss.
    scores = np.tile([0.49, np.nextafter(0.49, 1.0), 0.02], (512, 1))
    expected = tuple(Direction)[np.cumsum(-np.log(scores), axis=0)[-1].argmin()]
    rows = experiment([100.0] * len(scores)).observations
    spans = segmentation.decode_spans(scores, rows)
    assert [(s.start, s.stop, s.direction) for s in spans] == [(0, 512, expected)]


@pytest.mark.parametrize(
    "coverage,expected",
    [(math.nextafter(0.8, 0), (2, 11)), (0.8, (2, 11)), (math.nextafter(0.8, 1), (11, 12))],
)
def test_permanent_split_eligibility_at_four_prices_in_five_steps(
    coverage: float, expected: tuple[int, int]
) -> None:
    # Both the five-step and ten-step prefixes have exactly 80% coverage.
    known = np.r_[0, np.cumsum([1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1])]
    config = AnalysisConfig(min_duration=2, minimum_observations=2, minimum_price_coverage=coverage)
    after = decoder._always_eligible_after(known, config.min_duration, config)
    assert tuple(after[:2]) == expected


def test_decoder_workspace_size_keeps_the_same_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(287)
    rows = experiment([None if step % 13 == 0 else 100.0 for step in range(157)]).observations
    weights = rng.integers(1, 4, size=(len(rows), 3))
    scores = weights / weights.sum(axis=1, keepdims=True)
    config = AnalysisConfig(min_duration=7, decoder_switch_penalty=0)
    decoded = segmentation.decode(scores, rows, config)
    assert len(decoded) > 2
    for elements in (1000, 1):
        monkeypatch.setattr(decoder, "_DECODER_COST_BUFFER_ELEMENTS", elements)
        assert segmentation.decode(scores, rows, config) == decoded


@pytest.mark.parametrize(
    "row,accepted",
    [
        ((0.01, 0.18, 0.809999), True),
        ((0.01, 0.12, 0.870001), False),
        ((0.0, 0.0, 1.0), True),
        ((-1e-8, 0.5, 0.5), False),
    ],
)
def test_normalization_matches_during_scoring_decoding_and_saving(
    row: tuple[float, float, float], accepted: bool
) -> None:
    from regimex.analysis_result import PredictionSequence
    from regimex.evaluation import probabilities_valid

    data = experiment([100.0] * 4)
    scores = np.tile(row, (data.step_count, 1))

    def save(intervals: tuple[DirectionInterval, ...]) -> PredictionSequence:
        return PredictionSequence(
            instrument_id="A/Q", probabilities=(row,) * data.step_count, intervals=intervals
        )

    if accepted:
        probabilities_valid(scores, data.step_count)
        saved = save(segmentation.decode(scores, data.observations))
        assert PredictionSequence.model_validate_json(saved.model_dump_json()) == saved
    else:
        with pytest.raises(ValueError, match="invalid class scores"):
            probabilities_valid(scores, data.step_count)
        with pytest.raises(ValueError, match=r"sum to one|finite"):
            segmentation.decode(scores, data.observations)
        with pytest.raises(ValidationError, match="normalized and bounded"):
            save(segmentation.annotate(data).intervals)


def test_decoder_and_annotation_share_availability_and_validate_scores() -> None:
    data = experiment([100.0] * 32 + [None] * 32 + [100.0] * 32, [1] * 64 + [0] * 32)
    scores = np.tile([0.1, 0.8, 0.1], (96, 1))
    decoded = segmentation.decode(scores, data.observations)
    expected = segmentation.annotate(data).intervals
    assert [(item.start, item.stop, item.status) for item in decoded] == [
        (item.start, item.stop, item.status) for item in expected
    ]
    with pytest.raises(ValueError, match="sum to one"):
        segmentation.decode(np.zeros((96, 3)), data.observations)
    with pytest.raises(ValueError, match="finite"):
        segmentation.decode(np.full((96, 3), np.nan), data.observations)
    with pytest.raises(ValueError, match="one row"):
        segmentation.decode(scores[:-1], data.observations)


def test_decoder_rejects_nonreal_scores_before_converting_to_float() -> None:
    rows = experiment([100.0] * 8).observations
    for row in (["0", "1", "0"], [False, True, False], [2j, 1 - 2j, 0]):
        scores = np.tile(row, (len(rows), 1))
        for decode in (segmentation.decode, segmentation.decode_spans):
            with pytest.raises(ValueError, match="real numbers"):
                decode(scores, rows)


def test_human_references_require_explicit_provenance_and_keep_human_directions() -> None:
    data = experiment([100.0] * 64)
    automatic = segmentation.annotate(data)
    payload = automatic.model_dump(mode="json")
    payload["reference_kind"] = "human"
    with pytest.raises(ValidationError, match="reviewer"):
        DirectionAnnotations.model_validate_json(json.dumps(payload))
    payload["policy"] = "human-directions/1.0"
    payload["reviewer"] = "reviewer-1"
    payload["intervals"][0]["direction"] = "growth"
    human = DirectionAnnotations.model_validate_json(json.dumps(payload))
    human.validate_for(data)
    assert human.intervals[0].direction == Direction.GROWTH
    assert human.reference_kind == "human"
    payload["reviewer"] = "   "
    with pytest.raises(ValidationError, match="reviewer"):
        DirectionAnnotations.model_validate_json(json.dumps(payload))
    automatic_payload = automatic.model_dump(mode="json")
    automatic_payload["policy"] = "human-directions/1.0"
    with pytest.raises(ValidationError, match="automatic policy"):
        DirectionAnnotations.model_validate_json(json.dumps(automatic_payload))


def test_annotation_validation_rejects_gaps_and_fabricated_descriptors() -> None:
    data = experiment([100.0] * 64)
    annotations = segmentation.annotate(data)
    item = annotations.intervals[0]
    gap = annotations.model_copy(update={"intervals": (item.model_copy(update={"start": 1}),)})
    with pytest.raises(ValueError, match="without gaps"):
        gap.validate_for(data)
    fabricated = item.statistics.model_copy(update={"trade_count": 999})
    bad = annotations.model_copy(
        update={"intervals": (item.model_copy(update={"statistics": fabricated}),)}
    )
    with pytest.raises(ValueError, match="does not match"):
        bad.validate_for(data)


@pytest.mark.parametrize("change", ["provenance", "direction", "count", "start", "policy"])
def test_annotation_validation_checks_the_typed_copy_before_comparing_observations(
    change: str,
) -> None:
    data = experiment([100.0] * 64)
    record = segmentation.annotate(data)
    interval = record.intervals[0]
    if change == "provenance":
        record = record.model_copy(update={"reference_kind": "human"})
    elif change == "policy":
        record = record.model_copy(update={"policy": "unregistered"})
    else:
        if change == "direction":
            interval = interval.model_copy(update={"direction": None})
        elif change == "count":
            stats = interval.statistics.model_copy(update={"trade_count": 64.0})
            interval = interval.model_copy(update={"statistics": stats})
        else:
            interval = interval.model_copy(update={"start": False})
        record = record.model_copy(update={"intervals": (interval,)})
    with pytest.raises(ValidationError):
        record.validate_for(data)


@pytest.mark.parametrize("reference_kind", ["automatic", "human"])
@pytest.mark.parametrize(
    "bounds, message",
    [
        ([(0, 4, Direction.GROWTH), (4, 96, Direction.SIDEWAYS)], "minimum duration"),
        ([(0, 32, Direction.SIDEWAYS), (32, 96, Direction.SIDEWAYS)], "must be merged"),
    ],
)
def test_imported_references_follow_duration_and_merging_contracts(
    reference_kind: str, bounds: list[tuple[int, int, Direction]], message: str
) -> None:
    data = experiment([100.0] * 96)
    payload = segmentation.annotate(data).model_dump(mode="json")
    if reference_kind == "human":
        payload.update(reference_kind="human", policy="human-directions/1.0", reviewer="reviewer-1")
    payload["intervals"] = [
        DirectionInterval(
            instrument_id="A/Q",
            start=start,
            stop=stop,
            direction=direction,
            status="observed",
            statistics=summarize_interval(data.observations, start, stop),
        ).model_dump(mode="json")
        for start, stop, direction in bounds
    ]
    imported = DirectionAnnotations.model_validate_json(json.dumps(payload))
    with pytest.raises(ValueError, match=message):
        imported.validate_for(data)


def test_short_availability_blocks_allow_one_direction_but_not_shorter_fragments() -> None:
    data = experiment([100.0] * 16 + [None] * 32 + [100.0] * 16)
    annotations = segmentation.annotate(data)
    assert [(item.start, item.stop, item.status) for item in annotations.intervals] == [
        (0, 16, "observed"),
        (16, 48, "insufficient_data"),
        (48, 64, "observed"),
    ]
    annotations.validate_for(data)
    split = tuple(
        DirectionInterval(
            instrument_id="A/Q",
            start=start,
            stop=stop,
            direction=direction,
            status="observed",
            statistics=summarize_interval(data.observations, start, stop),
        )
        for start, stop, direction in [(0, 8, Direction.GROWTH), (8, 16, Direction.SIDEWAYS)]
    )
    fragmented = annotations.model_copy(update={"intervals": (*split, *annotations.intervals[1:])})
    with pytest.raises(ValueError, match="minimum duration"):
        fragmented.validate_for(data)


def test_observed_interval_cannot_bridge_a_trading_pause_between_known_prices() -> None:
    data = experiment([100.0] * 96, [1] * 32 + [0] * 32 + [1] * 32)
    annotations = segmentation.annotate(data)
    annotations.validate_for(data)
    combined = annotations.intervals[0].model_copy(
        update={"stop": 96, "statistics": summarize_interval(data.observations, 0, 96)}
    )
    with pytest.raises(ValueError, match="status contradicts observed availability"):
        annotations.model_copy(update={"intervals": (combined,)}).validate_for(data)


def test_unavailable_references_cannot_invent_extra_boundaries() -> None:
    data = experiment([100.0] * 64, [0] * 64)
    annotations = segmentation.annotate(data)
    fragments = tuple(
        DirectionInterval(
            instrument_id="A/Q",
            start=start,
            stop=stop,
            direction=None,
            status="no_trades",
            statistics=summarize_interval(data.observations, start, stop),
        )
        for start, stop in [(0, 32), (32, 64)]
    )
    fragmented = annotations.model_copy(update={"intervals": fragments})
    with pytest.raises(ValueError, match="must be merged"):
        fragmented.validate_for(data)


def test_annotation_is_deterministic_without_generator_metadata() -> None:
    data = experiment([100 + step / 100 for step in range(128)])
    first = segmentation.annotate(data)
    second = segmentation.annotate(data)
    assert first.model_dump_json() == second.model_dump_json()


def test_tiny_observed_volume_cannot_be_reported_as_zero() -> None:
    data = experiment([100.0] * 64)
    data = replace(
        data,
        observations=tuple(
            row.model_copy(update={"trade_volume": 1e-16}) for row in data.observations
        ),
    )
    result = segmentation.annotate(data)
    (item,) = result.intervals
    assert item.statistics.trade_volume is not None and item.statistics.trade_volume > 0
    statistics = item.statistics.model_copy(update={"trade_volume": 0.0})
    altered = result.model_copy(
        update={"intervals": (item.model_copy(update={"statistics": statistics}),)}
    )
    with pytest.raises(ValueError, match="trade_volume"):
        altered.validate_for(data)


@pytest.mark.parametrize(
    "statistic", ["price_change_percent", "return_std", "trade_active_fraction"]
)
def test_annotation_statistics_cannot_erase_or_invent_tiny_measurements(statistic: str) -> None:
    price = 9_000_000_000_000_000.0
    data = experiment([price] * 63 + [price + 1])
    if statistic == "trade_active_fraction":
        data = experiment([price] * 64, [0] * 64)
    record = segmentation.annotate(data)
    payload = record.model_dump(mode="json")
    values = payload["intervals"][0]["statistics"]
    assert 0 <= values[statistic] < 1e-12
    values[statistic] = 0.0 if values[statistic] else 1e-14
    with pytest.raises(ValueError, match=statistic):
        DirectionAnnotations.model_validate_json(json.dumps(payload)).validate_for(data)


def test_sparse_split_certificate_distinguishes_covered_prices_from_executions() -> None:
    profile = AnalysisConfig(min_duration=5, minimum_observations=5, minimum_price_coverage=0.8)
    values = np.full(32, np.nan)
    values[[0, 3, 10, 15, 20, 23, 28, 30]] = [0, 1, 0, 1, 0, 1, 0, 1]
    carried = np.ones(32, dtype=bool)
    assert segmentation._pieces(values, profile, price_coverage=carried) == [(0, 32)]
    with pytest.raises(ValueError, match="cannot be partitioned"):
        segmentation._pieces(values, profile)


@pytest.mark.parametrize("gap", [0, 1, 31, 62, 63])
def test_permanent_full_coverage_begins_after_last_missing_price(gap: int) -> None:
    mask = np.ones(64, dtype=bool)
    mask[gap] = False
    known = np.r_[0, np.cumsum(mask)]
    profile = AnalysisConfig(min_duration=3, minimum_observations=7, minimum_price_coverage=1.0)
    guaranteed = decoder._always_eligible_after(known, 3, profile)
    for start in range(len(known)):
        for end in range(start + 1, len(known)):
            future_ok = all(
                stop - start >= 7 and known[stop] - known[start] == stop - start
                for stop in range(end, len(known))
            )
            assert bool(guaranteed[start] <= end) == future_ok
