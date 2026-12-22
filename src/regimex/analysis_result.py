"""Saved direction predictions on the complete instrument and time grid."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BeforeValidator, ConfigDict, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from regimex.contracts import MAX_STEPS, Identifier, StrictModel
from regimex.directions import PROBABILITY_SUM_TOLERANCE, AnalysisConfig, DirectionInterval
from regimex.exports import ExportInstrument, ModelTimeGrid, SourceIdentity
from regimex.model_registry import InferenceRuntime
from regimex.operations import ResolvedModel


def _metadata_fields(value: object) -> object:
    # Revalidating a parent does not revalidate nested model_copy updates. Keep
    # Python types intact so a boolean cannot pass as a step or a count.
    if isinstance(value, StrictModel):
        return value.model_dump(round_trip=True, warnings=False)
    return value


_recheck = BeforeValidator(_metadata_fields)
_Interval = Annotated[DirectionInterval, _recheck]
_Instrument = Annotated[ExportInstrument, _recheck]


class PredictionSequence(StrictModel):
    """Predictions preserve every input bin, including unavailable price periods."""

    # A model_copy update may bypass tuple length, scalar type and finiteness checks.
    model_config = ConfigDict(revalidate_instances="always")

    instrument_id: Identifier
    probabilities: Annotated[
        tuple[tuple[float, float, float], ...], Field(min_length=1, max_length=MAX_STEPS)
    ]
    intervals: Annotated[tuple[_Interval, ...], Field(min_length=1, max_length=MAX_STEPS)]

    @model_validator(mode="after")
    def full_grid(self) -> PredictionSequence:
        if not self.probabilities or not self.intervals:
            raise ValueError("predictions require the complete nonempty observation grid")
        for sideways, growth, decline in self.probabilities:
            # Match the left-to-right float64 addition in scoring and decoding.
            # Python's compensated sum can round across the tolerance boundary.
            total = sideways + growth + decline
            if not (
                0.0 <= sideways <= 1.0
                and 0.0 <= growth <= 1.0
                and 0.0 <= decline <= 1.0
                and abs(total - 1.0) <= PROBABILITY_SUM_TOLERANCE
            ):
                raise ValueError("probability rows must be normalized and bounded")
        previous = 0
        for interval in self.intervals:
            if interval.instrument_id != self.instrument_id or interval.start != previous:
                raise ValueError("prediction intervals must cover one instrument without gaps")
            previous = interval.stop
        if previous != len(self.probabilities):
            raise ValueError("prediction intervals must cover every probability row")
        return self


class AnalysisResult(StrictModel):
    model_config = ConfigDict(revalidate_instances="always")

    result_version: Literal["2.0"]
    # Omit the field when round-tripping a result saved before formula versioning.
    statistics_version: Literal["1.0"] | SkipJsonSchema[None] = Field(
        default_factory=lambda: None, exclude_if=lambda value: value is None
    )
    analysis_id: UUID
    snapshot_id: UUID
    snapshot_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    source: Annotated[SourceIdentity, _recheck]
    model: Annotated[ResolvedModel, _recheck]
    architecture_id: Identifier
    implementation_version: Identifier
    decoder_version: Identifier
    analysis_profile_id: Identifier
    analysis: Annotated[AnalysisConfig, _recheck]
    inference_runtime: Annotated[InferenceRuntime, _recheck]
    class_names: tuple[Literal["sideways"], Literal["growth"], Literal["decline"]]
    time_grid: Annotated[ModelTimeGrid, _recheck]
    instruments: Annotated[tuple[_Instrument, ...], Field(min_length=1, max_length=2)]
    sequences: Annotated[tuple[PredictionSequence, ...], Field(min_length=1, max_length=2)]

    def matches_inference_policy(self) -> bool:
        return self.inference_runtime.policy_sha256 == self.model.inference_policy_sha256

    @model_validator(mode="after")
    def consistent_prediction(self) -> AnalysisResult:
        if self.statistics_version is None and "statistics_version" in self.model_fields_set:
            raise ValueError("statistics_version cannot be null")
        if self.decoder_version != self.analysis.decoder_version:
            raise ValueError("the saved decoder differs from the analysis profile")
        instrument_ids = tuple(item.instrument_id for item in self.instruments)
        if len(set(instrument_ids)) != len(instrument_ids):
            raise ValueError("analysis instrument identifiers must be unique")
        if instrument_ids != tuple(item.instrument_id for item in self.sequences) or any(
            len(item.probabilities) != self.time_grid.step_count for item in self.sequences
        ):
            raise ValueError("results must preserve the complete input instrument/time grid")
        return self
