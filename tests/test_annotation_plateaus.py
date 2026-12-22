"""Shortening a fitted trend must preserve its direction on the remaining evidence."""

import math

import pytest
from test_segmentation import AnalyticGrid, experiment

from regimex.directions import DIRECTION_POLICY_4_5, AnalysisConfig, Direction
from regimex.segmentation import annotate, annotate_movement_thresholds, annotate_spans
from regimex.storage import content_hash
from regimex.trend_pauses import find_trend_pauses


def test_early_stop_matches_exhaustive_turn_and_flat_top_regression() -> None:
    np = pytest.importorskip("numpy")
    from regimex.annotation_plateaus import turning_plateau

    profile = AnalysisConfig()
    rng = np.random.default_rng(10891)
    steps = np.arange(160)
    results = set()
    for width in (0, 32, 48, 64):
        for density in (0.35, 1.0):
            first = 80 - width // 2
            last = first + max(width - 1, 0)
            prices = 0.0003 * np.minimum(steps - first, 0) - 0.0002 * np.maximum(steps - last, 0)
            prices += rng.normal(0, 0.0008, len(steps))
            prices[rng.random(len(steps)) > density] = np.nan
            x = steps[np.isfinite(prices)]
            y = prices[x]
            sharp = math.inf
            flat = []
            # Enumerate every feasible pair on the default four-step grid. Fit
            # an explicit intercept and both slopes, even after a failed gain.
            for start in range(32, 97, 4):
                for length in (0, *range(32, 65, 4)):
                    stop = start + length
                    if not 64 <= stop <= 128:
                        continue
                    middle = (start <= x) & (x < stop)
                    if min((x < start).sum(), (x >= stop).sum()) < profile.minimum_observations:
                        continue
                    if length and middle.sum() < profile.minimum_observations:
                        continue
                    end = stop - 1 if length else stop
                    design = np.column_stack(
                        (np.ones(len(x)), np.minimum(x - start, 0), np.maximum(x - end, 0))
                    )
                    beta = np.linalg.lstsq(design, y, rcond=None)[0]
                    if not beta[1] > 0 > beta[2]:
                        continue
                    error = float(np.sum((design @ beta - y) ** 2))
                    if not length:
                        sharp = min(sharp, error)
                    else:
                        slope = np.polyfit(x[middle], y[middle], 1)[0]
                        if 4 * abs(slope) < min(beta[1], -beta[2]):
                            flat.append((error, start, stop))
            valid = [
                (error, start, stop)
                for error, start, stop in flat
                if math.isfinite(sharp)
                and sharp - error
                > 2 * math.log(len(x)) * max(profile.noise_floor**2, error / len(x))
            ]
            expected = min(valid)[1:] if valid else None
            assert turning_plateau(prices, 80, profile) == expected
            results.add(expected is not None)
    assert results == {False, True}


def sparse_pause(sign: int, slope: float) -> AnalyticGrid:
    # Trades cover 20 elapsed steps on each flank. The rest are carried closes.
    counts = [int(11 <= i <= 84) for i in range(96)]
    elapsed = [max(0, min(i, 84) - 11) - max(0, min(i - 32, 31)) for i in range(96)]
    prices = [round(100 * math.exp(sign * slope * t), 5) for t in elapsed]
    return experiment(prices, counts)


@pytest.mark.parametrize(("sign", "direction"), [(1, Direction.GROWTH), (-1, Direction.DECLINE)])
def test_carried_closes_do_not_extend_the_movement_on_a_pause_flank(
    sign: int, direction: Direction
) -> None:
    weak = sparse_pause(sign, 0.0002)
    (trend,) = annotate(weak).intervals
    assert (trend.start, trend.stop, trend.direction) == (0, 96, direction)
    strong = sparse_pause(sign, 0.0003)
    assert [(s.start, s.stop, s.direction) for s in annotate(strong).intervals] == [
        (0, 32, direction),
        (32, 64, Direction.SIDEWAYS),
        (64, 96, direction),
    ]

    profile = AnalysisConfig()
    relaxed, strict = annotate_movement_thresholds(weak, profile, (0.0035, 0.005))
    assert [s.direction for s in relaxed] == [direction, Direction.SIDEWAYS, direction]
    assert relaxed == annotate_spans(weak, AnalysisConfig(minimum_relative_change=0.0035))
    assert strict == annotate_spans(weak, profile)
    assert len(strict) == 1


def test_saved_annotations_and_report_pause_markers_keep_their_original_rules() -> None:
    data = sparse_pause(1, 0.0002)
    saved = annotate(data, policy=DIRECTION_POLICY_4_5)
    assert content_hash(saved.model_dump(mode="json")) == (
        "26528bdff48abb004f2e8b6336ed229c18d53b44625ebf60aba79f4215c1e60a"
    )
    assert [(s.start, s.stop) for s in saved.intervals] == [(0, 32), (32, 64), (64, 96)]
    profile = AnalysisConfig()
    (pause,) = find_trend_pauses(data.observations, annotate_spans(data, profile), profile)
    assert (pause.start, pause.stop) == (32, 64)


@pytest.mark.parametrize(("sign", "direction"), [(1, Direction.GROWTH), (-1, Direction.DECLINE)])
@pytest.mark.parametrize("scale", [0.01, 1.0, 100.0, 1e6])
def test_pause_flanks_exactly_at_the_movement_threshold_keep_their_direction(
    sign: int, direction: Direction, scale: float
) -> None:
    slope = sign * math.log1p(0.005) / 31
    elapsed = [i - max(0, min(i - 32, 31)) for i in range(96)]
    data = experiment([scale * math.exp(slope * t) for t in elapsed])
    assert [s.direction for s in annotate(data).intervals] == [
        direction,
        Direction.SIDEWAYS,
        direction,
    ]


@pytest.mark.parametrize(("sign", "direction"), [(1, Direction.GROWTH), (-1, Direction.DECLINE)])
def test_a_second_pause_requires_sustained_movement_since_the_first(
    sign: int, direction: Direction
) -> None:
    def path(middle_slope: float) -> AnalyticGrid:
        # Two long trends and two flat sections flank the shorter middle trend.
        movement = [
            0.0002 * min(i, 40) + middle_slope * min(max(i - 71, 0), 33) + 0.0002 * max(i - 135, 0)
            for i in range(176)
        ]
        return experiment([round(100 * math.exp(sign * value), 5) for value in movement])

    weak = path(0.00009)
    saved = annotate(weak, policy=DIRECTION_POLICY_4_5)
    middle = saved.intervals[2]
    assert (middle.start, middle.stop, middle.direction) == (68, 108, direction)
    (alone,) = annotate(experiment([r.last_price for r in weak.observations[68:108]])).intervals
    assert alone.direction == Direction.SIDEWAYS
    assert [(s.start, s.stop, s.direction) for s in annotate(weak).intervals] == [
        (0, 36, direction),
        (36, 68, Direction.SIDEWAYS),
        (68, 176, direction),
    ]
    strong = path(0.00016)
    assert [s.direction for s in annotate(strong).intervals] == [
        direction,
        Direction.SIDEWAYS,
        direction,
        Direction.SIDEWAYS,
        direction,
    ]


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("weak_left", [True, False])
def test_flat_peak_or_valley_requires_both_remaining_trends(sign: int, weak_left: bool) -> None:
    def path(slope: float) -> AnalyticGrid:
        left, right = (slope, 0.0004) if weak_left else (0.0004, slope)
        movement = [left * min(i, 32) - right * max(i - 63, 0) for i in range(96)]
        return experiment([round(100 * math.exp(sign * value), 5) for value in movement])

    first, last = Direction.GROWTH, Direction.DECLINE
    if sign < 0:
        first, last = last, first
    weak = path(0.00015)
    original = annotate(weak, policy=DIRECTION_POLICY_4_5)
    expected = [(0, 32, first), (32, 64, Direction.SIDEWAYS), (64, 96, last)]
    assert [(s.start, s.stop, s.direction) for s in original.intervals] == expected
    assert [s.direction for s in annotate(weak).intervals] == [first, last]
    strong = annotate(path(0.00017))
    assert [(s.start, s.stop, s.direction) for s in strong.intervals] == expected
