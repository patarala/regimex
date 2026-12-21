"""Private diagnostics must explain the scored assignment without changing it."""

from typing import Any
from unittest.mock import patch

import pytest
from support.evaluation import intervals, rows

from regimex.data_catalog import LabeledSnapshot
from regimex.directions import Direction

np = pytest.importorskip("numpy")


@pytest.mark.parametrize("direction", list(Direction))
def test_diagnosis_keeps_match_priority_and_accounts_for_extra_intervals(
    direction: Direction,
) -> None:
    from regimex.interval_errors import Outcome, diagnose

    observations = rows(24)
    other = next(item for item in Direction if item != direction)
    expected = intervals(observations, [(0, 12, direction), (12, 24, other)])
    split = intervals(
        observations, [(0, 4, direction), (4, 8, other), (8, 12, direction), (12, 24, None)]
    )
    first = diagnose(expected, split)
    assert first.matches == {}
    assert first.outcomes == {0: Outcome.SPLIT, 1: Outcome.UNAVAILABLE}
    assert first.extras == [0, 1, 2]
    tied = intervals(observations, [(0, 6, direction), (6, 12, direction), (12, 24, other)])
    second = diagnose(expected, tied)
    assert second.matches == {0: 0, 1: 2}
    assert second.outcomes == {0: Outcome.MATCHED, 1: Outcome.MATCHED}
    assert second.extras == [1]


def test_step_calibration_ignores_missing_references_and_preserves_input() -> None:
    from regimex.validation_review import calibration

    scores = np.array([[1.0, 0, 0], [0.2, 0.8, 0], [0, 0.8, 0.2], [0, 0.5, 0.5]])
    original = scores.copy()
    result = calibration(np.array([0, 1, 2, -1]), scores)
    assert result is not None
    assert result["step_count"] == 3
    assert result["brier"] == pytest.approx((0.08 + 1.28) / 3)
    assert result["expected_calibration_error"] == pytest.approx(0.2)
    assert result["bins"] == [
        {"lower": 0.8, "upper": 0.9, "steps": 2, "accuracy": 0.5, "confidence": 0.8},
        {"lower": 0.9, "upper": 1.0, "steps": 1, "accuracy": 1.0, "confidence": 1.0},
    ]
    assert calibration(np.full(4, -1), scores) is None
    np.testing.assert_array_equal(scores, original)


def test_review_tracks_follow_identity_and_budgets_leave_full_counts_intact() -> None:
    from test_application_training import prepared_data

    from regimex.application.training import observation_inputs, reference_intervals
    from regimex.evaluation import dense_labels
    from regimex.validation_review import validation_review

    data, _ = prepared_data()
    samples = (*data.validation, *data.train)

    def review(order: tuple[LabeledSnapshot, ...], *, flat: bool = False) -> dict[str, Any]:
        inputs = observation_inputs(order)
        reference = reference_intervals(order)
        labels = np.concatenate([dense_labels(spans, 192) for spans in reference])
        predictions = reference
        if flat:
            predictions = tuple(
                (spans[0].model_copy(update={"stop": 192, "direction": Direction.SIDEWAYS}),)
                for spans in reference
            )
        return validation_review(
            inputs, reference, predictions, order, labels, np.full((len(labels), 3), 1 / 3)
        )

    full = review(samples)
    assert full["total_series"] == 2 and len(full["series"]) == 2
    assert full["outcomes"]["extra"] == 0
    assert full["outcomes"]["matched"] == sum(len(s["reference"]) for s in full["series"])
    for series in full["series"]:
        assert len(series["prices"]) == 192
        assert series["extras"] == []
        for i, span in enumerate(series["reference"]):
            assert span["match"] == i
            assert ("price_steps" in span) == (
                series["experiment_id"] == data.train[0].experiment_id
            )
    with patch("regimex.validation_review.MAX_REVIEW_STEPS", 192):
        smaller = review(samples[::-1])
        changed = review(samples, flat=True)
        assert smaller["series"] == full["series"][:1]
        assert smaller["outcomes"] == full["outcomes"]
        assert changed["series"][0]["experiment_id"] == full["series"][0]["experiment_id"]
        assert changed["outcomes"] != full["outcomes"]
    with patch("regimex.validation_review.MAX_REVIEW_BYTES", 1):
        clipped = review(samples)
        assert clipped["series"] == [] and clipped["outcomes"] == full["outcomes"]
    with pytest.raises(ValueError, match="validation grid"):
        refs = reference_intervals(samples)
        validation_review(
            observation_inputs(samples),
            refs,
            refs,
            samples[::-1],
            np.zeros(384, dtype=np.int64),
            np.full((384, 3), 1 / 3),
        )
