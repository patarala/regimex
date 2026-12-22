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


@pytest.mark.parametrize(
    ("field", "update"),
    [
        ("analysis", {"min_duration": False}),
        ("time_grid", {"origin": "0"}),
        ("inference_runtime", {"threads": 0}),
        ("source", {"run_id": ""}),
        ("model", {"bundle_sha256": "wrong"}),
    ],
)
def test_result_rechecks_copied_metadata(
    saved: AnalysisResult, field: str, update: dict[str, object]
) -> None:
    damaged = getattr(saved, field).model_copy(update=update)
    with pytest.raises(ValidationError, match=field):
        AnalysisResult.model_validate(saved.model_copy(update={field: damaged}))


def test_result_rechecks_instrument_and_interval_fields(saved: AnalysisResult) -> None:
    instrument, *rest = saved.instruments
    damaged = instrument.model_copy(update={"initial_price": -1.0})
    with pytest.raises(ValidationError, match="initial_price"):
        AnalysisResult.model_validate(saved.model_copy(update={"instruments": (damaged, *rest)}))

    sequence, *others = saved.sequences
    first, *following = sequence.intervals
    invalid = first.statistics.model_copy(update={"return_count": True})
    for copied in (
        first.model_copy(update={"start": False}),
        first.model_copy(update={"statistics": invalid}),
    ):
        changed = sequence.model_copy(update={"intervals": (copied, *following)})
        with pytest.raises(ValidationError, match="intervals"):
            PredictionSequence.model_validate(changed)
        with pytest.raises(ValidationError, match="intervals"):
            AnalysisResult.model_validate(
                saved.model_copy(update={"sequences": (changed, *others)})
            )
