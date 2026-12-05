"""Verify pooled interval F1 from the counts delivered for a paired comparison."""

import pytest

from regimex.paired_scores import compare_interval_scores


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
    evidence = {
        "scope": "fixed_model_validation",
        "evaluation_version": "2.5",
        "primary_metric": "equal_source_macro_f1",
        "dataset_sha256": "1" * 64,
        "reference_sha256": "2" * 64,
        "analysis_profile_sha256": "3" * 64,
        "decoder_version": "duration-viterbi/1.0",
        "experiment_count": len(groups),
        "segment_metrics": {"iou_threshold": 0.5, "class_names": ["sideways", "growth", "decline"]},
        "confidence_intervals": {"seed": 1, "repetitions": 2, "confidence_level": 0.95},
        "experiment_statistics": [
            {
                "experiment_id": experiment,
                "reference_source": source,
                "reference_grid_sha256": "4" * 64,
                "segment_counts": [counts] * 3,
            }
            for experiment, source, counts in groups
        ],
        "mixed_interval_scores": {
            "simulator": {"group_count": 2, "interval_macro_f1": 1.0},
            "known_direction": {"group_count": 1, "interval_macro_f1": 0.0},
            "pooled_macro_f1": pooled,
            "equal_source_macro_f1": 0.5,
        },
    }
    comparison = compare_interval_scores(evidence, evidence)
    assert comparison.status == status
    if status == "available":
        assert comparison.scores == (0.5, 0.5)
