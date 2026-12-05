"""Verify pooled interval F1 from the counts delivered for a paired comparison."""

import pytest

from regimex.mixed_scores import MixedIntervalScores, SourceIntervalScore
from regimex.paired_scores import compare_interval_scores


def _evidence(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        "scope": "fixed_model_validation",
        "evaluation_version": "2.5",
        "dataset_sha256": "1" * 64,
        "reference_sha256": "2" * 64,
        "analysis_profile_sha256": "3" * 64,
        "decoder_version": "duration-viterbi/1.0",
        "experiment_count": len(rows),
        "segment_metrics": {"iou_threshold": 0.5, "class_names": ["sideways", "growth", "decline"]},
        "confidence_intervals": {"seed": 1, "repetitions": 10, "confidence_level": 0.95},
        "experiment_statistics": rows,
    }


@pytest.mark.parametrize(
    ("pooled", "status"),
    [
        (0.8, "available"),
        (0.8 + 5e-13, "available"),
        (0.5, "insufficient_evidence"),
        (0.8 + 2e-12, "insufficient_evidence"),
    ],
)
def test_paired_evidence_checks_the_mixed_summary_without_a_top_level_score(
    pooled: float, status: str
) -> None:
    # Each simulator experiment matched two intervals of every direction; the drift
    # experiment missed both. Pooling yields 8/10, while equal source weights yield 1/2.
    groups = [
        ("exchange-1", "simulator", (2, 0, 0)),
        ("exchange-2", "simulator", (2, 0, 0)),
        ("drift-1", "known_direction", (0, 0, 2)),
    ]
    evidence = _evidence(
        [
            {
                "experiment_id": experiment,
                "reference_source": source,
                "reference_grid_sha256": "4" * 64,
                "segment_counts": [counts] * 3,
            }
            for experiment, source, counts in groups
        ]
    )
    evidence.update(
        primary_metric="equal_source_macro_f1",
        mixed_interval_scores={
            "simulator": {"group_count": 2, "interval_macro_f1": 1.0},
            "known_direction": {"group_count": 1, "interval_macro_f1": 0.0},
            "pooled_macro_f1": pooled,
            "equal_source_macro_f1": 0.5,
        },
    )
    comparison = compare_interval_scores(evidence, evidence)
    assert comparison.status == status
    if status == "available":
        assert comparison.scores == (0.5, 0.5)


def test_mixed_scores_accept_decimal_f1_for_recomputed_sources() -> None:
    rows = [(2, 0, 1)] * 3
    exchange = SourceIntervalScore(group_count=1, interval_macro_f1=0.8)
    drift = SourceIntervalScore(group_count=1, interval_macro_f1=0.1)
    summary = MixedIntervalScores(
        simulator=exchange,
        known_direction=drift,
        pooled_macro_f1=8 / 45,
        equal_source_macro_f1=0.45 + 1e-16,
    )
    summary.check_counts([("simulator", rows), ("known_direction", [(2, 0, 36)] * 3)])
    single = MixedIntervalScores(
        simulator=exchange,
        known_direction=None,
        pooled_macro_f1=0.8 + 1e-16,
        equal_source_macro_f1=None,
    )
    single.check_counts([("simulator", rows)])


@pytest.mark.parametrize("recorded", [0.8 + 2e-12, None])
def test_source_score_must_match_labeled_counts(recorded: float | None) -> None:
    summary = MixedIntervalScores(
        simulator=SourceIntervalScore(group_count=1, interval_macro_f1=recorded),
        known_direction=None,
        pooled_macro_f1=recorded or 0.0,
        equal_source_macro_f1=None,
    )
    with pytest.raises(ValueError, match="Source F1 disagrees"):
        summary.check_counts([("simulator", [(2, 0, 1)] * 3)])


def test_an_unlabeled_source_cannot_claim_a_measured_zero_score() -> None:
    summary = MixedIntervalScores(
        simulator=SourceIntervalScore(group_count=1, interval_macro_f1=0.0),
        known_direction=None,
        pooled_macro_f1=0.0,
        equal_source_macro_f1=None,
    )
    with pytest.raises(ValueError, match="Source F1 disagrees"):
        summary.check_counts([("simulator", [(0, 1, 0)] * 3)])


def test_permuting_class_scores_does_not_exclude_zero_from_a_tied_comparison() -> None:
    def population(hits: tuple[int, int, int]) -> dict[str, object]:
        counts = [(tp, 11 - tp, 9 - tp) for tp in hits]
        return _evidence(
            [
                {
                    "experiment_id": group,
                    "reference_grid_sha256": "4" * 64,
                    "segment_counts": counts,
                }
                for group in ("first", "second")
            ]
        )

    pair = compare_interval_scores(population((1, 2, 3)), population((3, 2, 1)))
    assert pair.scores == (sum((0.1, 0.2, 0.3)) / 3,) * 2
    assert pair.delta == 0
    assert pair.percentile_interval == (0.0, 0.0)
