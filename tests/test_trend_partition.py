"""Compare bounded annotation searches against every feasible predecessor."""

import math

import pytest

from regimex.directions import AnalysisConfig

pytest.importorskip("numpy")

import numpy as np
from numpy.typing import NDArray

from regimex.trend_partition import partition_trend


def exhaustive_pieces(
    values: NDArray[np.float64], config: AnalysisConfig, coverage: NDArray[np.bool_]
) -> list[tuple[int, int]]:
    """Evaluate every legal predecessor using the same binary64 moment arithmetic."""
    n = len(values)
    known = np.isfinite(values)
    steps = np.arange(n, dtype=float)
    y = np.where(known, values - values[known][0], 0.0)
    prefix = [
        np.r_[0.0, np.cumsum(column)]
        for column in (known, steps * known, steps**2 * known, y, y**2, steps * y)
    ]
    prices = np.r_[0, np.cumsum(coverage)]
    returns = np.diff(values)
    returns = returns[np.isfinite(returns)]
    noise = config.noise_floor
    if len(returns):
        noise = max(noise, 1.4826 * float(np.median(np.abs(returns - np.median(returns)))))
    penalty = config.boundary_penalty * math.log(n) * noise**2
    cost = np.full(n + 1, math.inf)
    previous = np.zeros(n + 1, dtype=np.int64)
    cost[0] = -penalty
    for end in range(config.min_duration, n + 1):
        choices = np.arange(end - config.min_duration + 1)
        legal = (
            (prefix[0][end] - prefix[0][choices] >= config.minimum_observations)
            & ((prices[end] - prices[choices]) / (end - choices) >= config.minimum_price_coverage)
            & np.isfinite(cost[choices])
        )
        starts = choices[legal]
        if not len(starts):
            continue
        count, sx, sxx, sy, syy, sxy = (a[end] - a[starts] for a in prefix)
        xx = sxx - sx**2 / count
        xy = sxy - sx * sy / count
        yy = syy - sy**2 / count
        errors = np.maximum(0.0, yy - xy**2 / np.maximum(xx, 1e-12))
        options = (cost[starts] + errors) + penalty
        best = int(options.argmin())
        cost[end] = options[best]
        previous[end] = starts[best]
    assert np.isfinite(cost[-1])
    path = []
    while n:
        pos = int(previous[n])
        path.append((pos, n))
        n = pos
    return path[::-1]


def test_piece_search_preserves_earliest_tied_cuts_and_fractional_price_coverage() -> None:
    steps = np.arange(48)
    executed = steps % 3 == 0
    config = AnalysisConfig(min_duration=4, minimum_observations=2, noise_floor=0.01)
    coverage = np.ones(48, dtype=bool)
    reversal = np.abs(steps - 24) / 8
    observed = np.where(executed, reversal, np.nan)
    # Cuts 22, 23 and 24 fit the same execution prices on either side.
    assert partition_trend(observed, config, price_coverage=coverage) == [(0, 22), (22, 48)]
    wave = np.where(executed, np.abs(steps % 24 - 12) / 8, np.nan)
    assert partition_trend(wave, config, price_coverage=coverage) == [
        (0, 10),
        (10, 22),
        (22, 34),
        (34, 48),
    ]
    coverage[13:18] = False
    observed[~coverage] = np.nan
    assert partition_trend(observed, config, price_coverage=coverage) == [(0, 25), (25, 48)]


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
    assert partition_trend(values, config) == expected


def test_last_cut_can_follow_the_entire_intermediate_search_range() -> None:
    config = AnalysisConfig(min_duration=2, minimum_observations=2)
    values = np.minimum(np.abs(np.arange(16) - 5), 4) * 0.01
    values[8] = np.nan
    # Starts 8 and later can go directly to the end. Removing them from
    # the final comparison too would lose the best cut on the plateau.
    assert partition_trend(values, config) == [(0, 2), (2, 5), (5, 10), (10, 16)]


def test_executions_before_the_first_legal_cut_cannot_support_a_second_piece() -> None:
    values = np.full(64, np.nan)
    values[:16:2] = [0.0, 0.02] * 4
    coverage = np.ones(64, dtype=bool)
    assert partition_trend(values, AnalysisConfig(), price_coverage=coverage) == [(0, 64)]


@pytest.mark.parametrize("spacing", [1, 3, 5])
@pytest.mark.parametrize("amplitude", [0.0, 1e-8, 0.0007])
def test_long_straight_ends_preserve_the_first_eligible_tied_cut(
    spacing: int, amplitude: float
) -> None:
    config = AnalysisConfig(min_duration=12, minimum_observations=4)
    steps = np.arange(201)
    # Most of the initial and final lines cost less than another split.
    # Repeated prices between executions leave several equal choices of cut.
    prices = np.interp(steps, [0, 81, 102, 120, 200], [0, 0.03, -0.02, 0.06, 0.0])
    prices += amplitude * np.sin(steps * 1.7)
    prices[steps % spacing != 0] = np.nan
    coverage = np.ones(201, dtype=bool)
    expected = exhaustive_pieces(prices, config, coverage)
    assert len(expected) >= 3
    assert partition_trend(prices, config, price_coverage=coverage) == expected


@pytest.mark.parametrize(
    "duration,minimum,spacing",
    [(32, 4, 1), (12, 4, 3), (3, 8, 4), (7, 2, 1)],
)
def test_pruned_fit_matches_all_predecessors(duration: int, minimum: int, spacing: int) -> None:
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
        pruned = partition_trend(values, config, price_coverage=coverage)
        exhaustive = exhaustive_pieces(values, config, coverage)
        assert pruned == exhaustive


@pytest.mark.parametrize("gap", ["isolated", "clustered", "scattered"])
def test_sparse_execution_fits_with_missing_prices_match_unpruned_search(gap: str) -> None:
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
    pruned = partition_trend(values, config, price_coverage=available)
    assert len(pruned) > 2
    assert exhaustive_pieces(values, config, available) == pruned


@pytest.mark.parametrize("jump", [640, 1152])
@pytest.mark.parametrize("pauses", [False, True])
def test_long_windows_preserve_earliest_cuts_and_newly_eligible_starts(
    pauses: bool, jump: int
) -> None:
    from unittest.mock import patch

    from regimex import trend_partition

    config = AnalysisConfig()
    steps = np.arange(jump + 384)
    values = np.random.default_rng(117).normal(0, 0.001, len(steps))
    values[steps > jump] += 0.15
    coverage = np.ones(len(values), dtype=bool)
    if pauses:
        # The step before the shift has a carried close. Both adjacent cuts tie.
        values[steps % 8 == 0] = np.nan
    expected = exhaustive_pieces(values, config, coverage)
    assert len(expected) == 2
    with patch.object(
        trend_partition._Path,
        "score_window",
        autospec=True,
        side_effect=trend_partition._Path.score_window,
    ) as score:
        assert partition_trend(values, config, price_coverage=coverage) == expected
        assert score.called


def test_small_weight_offsets_an_unrepresentable_noise_variance() -> None:
    values = np.r_[np.linspace(0, 1, 48), np.linspace(1, 0, 48)]
    pieces = partition_trend(values, AnalysisConfig(noise_floor=1e155, boundary_penalty=1e-318))
    assert pieces == [(0, 48), (48, 96)]


def test_sparse_split_certificate_distinguishes_covered_prices_from_executions() -> None:
    profile = AnalysisConfig(min_duration=5, minimum_observations=5, minimum_price_coverage=0.8)
    values = np.full(32, np.nan)
    values[[0, 3, 10, 15, 20, 23, 28, 30]] = [0, 1, 0, 1, 0, 1, 0, 1]
    carried = np.ones(32, dtype=bool)
    assert partition_trend(values, profile, price_coverage=carried) == [(0, 32)]
    with pytest.raises(ValueError, match="cannot be partitioned"):
        partition_trend(values, profile)
