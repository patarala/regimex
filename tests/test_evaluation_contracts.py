"""Verify service-side measurements independently of scientific dependencies."""

import pytest
from pydantic import ValidationError

from regimex.directions import Direction, DirectionSpan
from regimex.evaluation_contracts import ConfidenceIntervals, ExperimentMetrics
from regimex.score_contracts import (
    EVALUATION_REPETITIONS,
    ClassScore,
    reference_grid_sha256,
)


def test_score_tolerance_is_absolute_even_at_a_perfect_score() -> None:
    counts = dict(support=1, predicted=1, matched=1)
    ClassScore(precision=1, recall=1, f1=1 - 1e-13, **counts)
    with pytest.raises(ValidationError, match="disagree"):
        ClassScore(precision=1, recall=1, f1=1 - 1e-10, **counts)


def test_sampling_budget_is_bounded_even_without_cached_draws() -> None:
    sampling = {
        "seed": 1,
        "confidence_level": 0.95,
        "repetitions": EVALUATION_REPETITIONS,
        "experiment_count": 1,
        "segment_macro_f1_percentile_interval": None,
        "point_macro_f1_percentile_interval": None,
        "boundary_f1_percentile_interval": None,
        "typed_boundary_f1_percentile_interval": None,
    }
    ConfidenceIntervals.model_validate(sampling)
    with pytest.raises(ValidationError, match="repetitions"):
        ConfidenceIntervals.model_validate({**sampling, "repetitions": EVALUATION_REPETITIONS + 1})


@pytest.mark.parametrize("changed", ["steps", "boundaries", "transitions"])
def test_grid_digest_alone_cannot_certify_reference_population(changed: str) -> None:
    def span(start: int, stop: int, direction: Direction | None) -> DirectionSpan:
        return DirectionSpan(
            instrument_id="A/Q",
            start=start,
            stop=stop,
            direction=direction,
            status="observed" if direction else "no_trades",
        )

    spans = [
        span(0, 3, Direction.GROWTH),
        span(3, 5, Direction.GROWTH),
        span(5, 6, Direction.DECLINE),
        span(6, 9, None),
        span(9, 10, Direction.DECLINE),
    ]
    grid = [("A/Q", 10, spans)]
    # All predictions abstain. Every reported F1 stays at zero even if a count changes.
    metrics = ExperimentMetrics(
        experiment_id="first",
        reference_grid_sha256=reference_grid_sha256(grid),
        segment_counts=[[0, 0, 0], [0, 0, 2], [0, 0, 2]],
        point_counts=[[0, 0, 0], [0, 0, 5], [0, 0, 2]],
        boundary_counts=[0, 0, 2],
        typed_boundary_counts=[0, 0, 1],
        typed_boundary_lags=[],
        segment_macro_f1=0,
        point_macro_f1=0,
        boundary_f1=0,
        typed_boundary_f1=0,
    )
    metrics.check_references(grid)
    if changed == "steps":
        metrics.point_counts[1][2] -= 1
        metrics.point_counts[2][2] += 1
    elif changed == "boundaries":
        metrics.boundary_counts[2] += 1
    else:
        metrics.typed_boundary_counts[2] += 1
    with pytest.raises(ValueError, match="sealed reference"):
        metrics.check_references(grid)


def test_saved_duration_summary_requires_attainable_median_and_total() -> None:
    from regimex.evaluation_contracts import LengthSummary

    def summary(count: int, median: float) -> LengthSummary:
        return LengthSummary(
            interval_count=count,
            minimum_steps=3,
            maximum_steps=9,
            median_steps=median,
            one_or_two_step_fraction=0.0,
        )

    for count, median in [(1, 3.0), (2, 4.0), (3, 4.5), (4, 3.25)]:
        with pytest.raises(ValueError, match="median duration"):
            summary(count, median)
    assert summary(3, 4).covers_steps(16) and not summary(3, 4).covers_steps(18)
    assert summary(4, 4.5).covers_steps(21) and not summary(4, 4.5).covers_steps(23)


def test_browser_comparison_checks_saved_draws_against_reported_bounds() -> None:
    from regimex.paired_scores import _Sampling

    sample = dict(
        seed=3,
        experiment_count=2,
        repetitions=3,
        confidence_level=0.95,
        segment_draws_pcg64=[0.0, 0.5, 1.0],
        segment_macro_f1_percentile_interval=[0, 0],
    )
    with pytest.raises(ValueError, match="percentiles of the saved"):
        _Sampling.model_validate(sample)
    with pytest.raises(ValueError):
        _Sampling.model_validate({**sample, "segment_draws_pcg64": [False, 0.5, 1.0]})


def test_fragmentation_median_agrees_with_short_interval_majority() -> None:
    from regimex.evaluation_contracts import LengthSummary

    # Lengths 1, 1, 2, 8.
    values = {
        "interval_count": 4,
        "minimum_steps": 1,
        "median_steps": 1.5,
        "maximum_steps": 8,
        "one_or_two_step_fraction": 0.75,
    }
    assert LengthSummary.model_validate(values).covers_steps(12)
    with pytest.raises(ValueError, match="short interval fraction"):
        LengthSummary.model_validate({**values, "median_steps": 6})
    # Lengths 1, 2, 3, 10.
    tied = {**values, "median_steps": 2.5, "maximum_steps": 10, "one_or_two_step_fraction": 0.5}
    assert LengthSummary.model_validate(tied).covers_steps(16)
    with pytest.raises(ValueError, match="short interval fraction"):
        LengthSummary.model_validate({**tied, "median_steps": 9})
