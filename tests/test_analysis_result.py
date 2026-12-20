"""Rechecking a saved prediction must validate the original probability grid."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from support.report_fixtures import prediction_for

from regimex.analysis_result import AnalysisResult, PredictionSequence
from regimex.exports import load_export_v2


@pytest.fixture(scope="module")
def saved() -> AnalysisResult:
    return prediction_for(load_export_v2(Path(__file__).parent / "fixtures" / "experiment-v2.json"))


@pytest.mark.parametrize(
    "row",
    [
        (float("nan"), 0.0, 1.0),
        (0.0, float("nan"), 1.0),
        (0.0, 1.0, float("nan")),
        (True, 0.0, False),
        ("0", 0.0, 1.0),
        (0.0, 1.0),
        (0.0, 1.0, 0.0, 0.0),
        [0.0, 1.0, 0.0],
    ],
)
def test_copied_probability_rows_are_rechecked_at_both_boundaries(
    saved: AnalysisResult, row: object
) -> None:
    first, *others = saved.sequences
    copied = first.model_copy(update={"probabilities": (row, *first.probabilities[1:])})
    result = saved.model_copy(update={"sequences": (copied, *others)})
    with pytest.raises(ValidationError, match="probabilities"):
        PredictionSequence.model_validate(copied)
    with pytest.raises(ValidationError, match="probabilities"):
        AnalysisResult.model_validate(result)


def test_exact_probability_edges_round_trip(saved: AnalysisResult) -> None:
    first, *others = saved.sequences
    rows = ((0.0, 0.0, 1.0), (-0.0, 1e-100, 1.0), *first.probabilities[2:])
    sequence = first.model_copy(update={"probabilities": rows})
    result = saved.model_copy(update={"sequences": (sequence, *others)})
    assert AnalysisResult.model_validate(result).model_dump_json() == result.model_dump_json()
