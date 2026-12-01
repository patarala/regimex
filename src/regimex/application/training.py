"""Train a candidate through a registered backend and verify its saved restoration.

This worker-side operation does not publish a deployment or grant final-reference
access. Public authorization, durable operation commits and process resource
limits belong to the persistent service boundary.
"""

import math
import time
from dataclasses import dataclass, field
from itertools import accumulate, pairwise
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import AfterValidator, Field, JsonValue

from regimex.contracts import Identifier, StrictModel
from regimex.data_catalog import (
    LabeledSnapshot,
    NoValidationDirections,
    RawTrainingData,
    TrainingCatalog,
    analysis_profile_hash,
    content_hash,
)
from regimex.directions import DIRECTION_NAMES, AnalysisConfig, DirectionInterval, DirectionSpan
from regimex.evaluation import (
    dense_labels,
    probabilities_valid,
    report,
    segment_checkpoint_scores,
    segment_macro_f1,
    validate_interval_grid,
)
from regimex.features import DoubleArray, IntArray
from regimex.model_bundles import CheckpointScores, TrainingEvidence, verify_model_bundle
from regimex.model_contracts import (
    BundleProvenance,
    HistoryCallback,
    LoadedPredictor,
    ModelBackend,
    ObservationInputs,
    TrainingInputs,
)
from regimex.model_registry import (
    ArchitectureId,
    ArchitectureRegistry,
    InferenceRuntime,
    RegistryError,
    TrainingPolicySpec,
    TrainingRuntime,
    canonical_architecture_id,
)
from regimex.operations import Sha256
from regimex.prediction_inputs import PredictionSequenceInfo
from regimex.resource_limits import ResourceBudgetExceeded
from regimex.segmentation import DECODER_VERSION, DecoderGrid
from regimex.storage import output_directory
from regimex.training_statistics import TrainingFitStatistics
from regimex.validation_examples import missed_interval_examples


class TrainingRequest(StrictModel):
    run_id: Identifier
    model_version_id: Identifier
    architecture_id: Annotated[ArchitectureId, AfterValidator(canonical_architecture_id)]
    parameters: dict[str, JsonValue]
    policy: TrainingPolicySpec
    training_runtime: TrainingRuntime
    verification_runtime: InferenceRuntime
    analysis_profile_id: Identifier
    build_id: Identifier


class CandidateTrainingResult(StrictModel):
    model_version_id: Identifier
    architecture_id: ArchitectureId
    manifest_sha256: Sha256
    dataset_sha256: Sha256
    validation_reference_sha256: Sha256
    validation_segment_macro_f1: Annotated[float, Field(ge=0, le=1)]
    quality_status: Literal["validation_only"] = "validation_only"
    training_runtime: TrainingRuntime
    verification_runtime: InferenceRuntime
    fit_statistics: TrainingFitStatistics


def observation_inputs(snapshots: tuple[LabeledSnapshot, ...]) -> ObservationInputs:
    """Keep original observations, timing and units; backends construct their features."""
    # The namespace and revision align evaluation instruments without exposing seed metadata.
    return ObservationInputs.from_exports(
        (content_hash([item.source_namespace, item.snapshot_id]), item.export) for item in snapshots
    )


def _references(
    snapshots: tuple[LabeledSnapshot, ...],
) -> tuple[tuple[DirectionInterval, ...], ...]:
    return tuple(
        tuple(
            interval
            for interval in item.annotations.intervals
            if interval.instrument_id == instrument.instrument_id
        )
        for item in snapshots
        for instrument in item.export.instruments
    )


@dataclass(frozen=True, slots=True)
class _EvaluationData:
    info: tuple[PredictionSequenceInfo, ...]
    labels: IntArray
    offsets: IntArray
    references: tuple[tuple[DirectionInterval, ...], ...]


@dataclass(frozen=True, slots=True)
class SharedSelectionEvaluator:
    """Use the same availability, decoder and segment metric for every architecture."""

    inputs: ObservationInputs
    references: tuple[tuple[DirectionInterval, ...], ...]
    analysis: AnalysisConfig
    reference_kind: Literal["automatic", "human"]
    _grids: tuple[DecoderGrid, ...] = field(init=False, repr=False, compare=False)
    _offsets: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.reference_kind not in {"automatic", "human"}:
            raise ValueError("unknown reference kind")
        for info, intervals in zip(self.inputs.info, self.references, strict=True):
            validate_interval_grid(intervals, info.instrument_id, info.step_count)
        object.__setattr__(
            self,
            "_grids",
            tuple(DecoderGrid(rows, self.analysis) for rows in self.inputs.observations),
        )
        object.__setattr__(
            self, "_offsets", tuple(accumulate((i.step_count for i in self.inputs.info), initial=0))
        )

    def _decode(
        self, probabilities: DoubleArray, *, with_statistics: bool = True
    ) -> tuple[IntArray, tuple[tuple[DirectionSpan, ...], ...]]:
        if not isinstance(probabilities, np.ndarray) or probabilities.dtype != np.float64:
            raise ValueError("backend probabilities must be a float64 array")
        probabilities_valid(probabilities, self._offsets[-1])
        decode_sequence = (
            DecoderGrid.intervals_from_validated
            if with_statistics
            else DecoderGrid.spans_from_validated
        )
        predicted = tuple(
            decode_sequence(grid, probabilities[start:stop])
            for grid, (start, stop) in zip(self._grids, pairwise(self._offsets), strict=True)
        )
        return np.asarray(self._offsets, dtype=np.int64), predicted

    def evaluate(
        self,
        probabilities: DoubleArray,
        *,
        bootstrap_repetitions: int = 0,
        include_validation_diagnostics: bool = False,
    ) -> dict[str, JsonValue]:
        offsets, predicted = self._decode(probabilities, with_statistics=False)
        labels = np.concatenate(
            [
                dense_labels(intervals, item.step_count)
                for intervals, item in zip(self.references, self.inputs.info, strict=True)
            ]
        )
        metrics = report(
            _EvaluationData(self.inputs.info, labels, offsets, self.references),
            predicted,
            reference_kind=self.reference_kind,
            bootstrap_repetitions=bootstrap_repetitions,
            keep_segment_draws=include_validation_diagnostics,
        )
        if include_validation_diagnostics:
            metrics["validation_examples"] = missed_interval_examples(
                self.inputs, self.references, predicted, min_duration=self.analysis.min_duration
            )
        return metrics

    def _checkpoint_spans(
        self, probabilities: DoubleArray
    ) -> tuple[tuple[DirectionSpan, ...], ...]:
        _, predicted = self._decode(probabilities, with_statistics=False)
        for info, intervals in zip(self.inputs.info, predicted, strict=True):
            validate_interval_grid(intervals, info.instrument_id, info.step_count)
        return predicted

    def checkpoint_scores(self, probabilities: DoubleArray) -> CheckpointScores:
        return segment_checkpoint_scores(self.references, self._checkpoint_spans(probabilities))

    def __call__(self, probabilities: DoubleArray) -> float:
        return segment_macro_f1(self.references, self._checkpoint_spans(probabilities))


def _validate_predictor(
    predictor: LoadedPredictor,
    request: TrainingRequest,
    implementation_version: str,
    analysis: AnalysisConfig,
) -> None:
    if (
        predictor.architecture_id != request.architecture_id
        or predictor.implementation_version != implementation_version
        or predictor.class_names != DIRECTION_NAMES
        or predictor.analysis != analysis
    ):
        raise ValueError("backend predictor identity, class order or analysis profile differs")


def train_candidate(
    data: RawTrainingData | TrainingCatalog,
    request: TrainingRequest,
    output: Path,
    *,
    registry: ArchitectureRegistry,
    worker_id: str,
    on_history: HistoryCallback | None = None,
) -> CandidateTrainingResult:
    """Create a verified candidate using train/validation, without opening final data.

    The caller establishes the benchmark reservation/selection boundary before
    scheduling scientific searches. Unit behavior fixtures are not final data.
    """
    # The loader validates and owns its snapshot. Standalone values can come from
    # model_copy() or model_construct(), which bypass Pydantic's validators.
    if isinstance(data, TrainingCatalog):
        data = data.load()
    else:
        data = RawTrainingData.model_validate_json(data.model_dump_json())
    request = TrainingRequest.model_validate_json(request.model_dump_json())
    if data.semantics.decoder_version != DECODER_VERSION:
        raise ValueError("training references require an unsupported shared decoder")
    descriptor = registry.get(request.architecture_id)
    parameters = descriptor.validate_parameters(request.parameters)
    descriptor.validate_training_policy(request.policy)
    for item in (*data.train, *data.validation):
        descriptor.validate_observation_fields(item.export.capabilities.observation_fields())
    validation_references = _references(data.validation)
    if not any(
        interval.direction is not None
        for reference in validation_references
        for interval in reference
    ):
        raise NoValidationDirections()
    factory = registry.load_backend_factory_on_worker(
        request.architecture_id,
        request.training_runtime,
        worker_id=worker_id,
    )
    backend = factory()
    if not isinstance(backend, ModelBackend):
        raise RegistryError("installed factory did not return the model backend contract")
    if (backend.architecture_id, backend.implementation_version) != (
        descriptor.architecture_id,
        descriptor.implementation_version,
    ):
        raise RegistryError("backend identity differs from its installed descriptor")
    training = observation_inputs(data.train)
    validation = observation_inputs(data.validation)
    targets = np.concatenate(
        [
            dense_labels(intervals, item.step_count)
            for intervals, item in zip(_references(data.train), training.info, strict=True)
        ]
    )
    evaluator = SharedSelectionEvaluator(
        validation,
        validation_references,
        data.analysis_profile,
        data.validation_references.kind,
    )
    groups = data.training_groups
    if request.architecture_id == "routed-experts" and groups is None:
        raise ValueError("Routed expert calibration requires catalogued training groups.")
    training_inputs = TrainingInputs(
        training,
        targets,
        on_history=on_history,
        group_ids=tuple(
            group
            for snapshot, group in zip(data.train, groups, strict=True)
            for _ in snapshot.export.instruments
        )
        if groups is not None
        else None,
    )
    fit_started = time.perf_counter()
    fitted = backend.fit(
        training_inputs,
        validation,
        parameters=parameters,
        policy=request.policy,
        analysis=data.analysis_profile,
        runtime=request.training_runtime,
        evaluator=evaluator,
    )
    fit_seconds = time.perf_counter() - fit_started
    _validate_predictor(
        fitted.predictor, request, descriptor.implementation_version, data.analysis_profile
    )
    before = fitted.predictor.predict(validation, runtime=request.verification_runtime)
    verified_score = evaluator(before)
    # A backend may reuse its output buffer during serialization or restored
    # prediction. Retain independent evidence of the fitted model's probabilities.
    before = before.copy()
    if not math.isclose(verified_score, fitted.validation_score, rel_tol=0, abs_tol=1e-12):
        raise ValueError("backend selection score differs from the shared validation evaluator")
    evidence = TrainingEvidence(
        run_id=request.run_id,
        dataset_sha256=data.dataset_sha256,
        split_manifest_sha256=data.split_manifest_sha256,
        labels=data.labels,
        validation_references=data.validation_references,
        seeds=request.policy.seeds,
        selected_seed=fitted.selected_seed,
        repeat_outcomes=fitted.repeat_outcomes,
        selection_metric="decoded_segment_macro_f1/iou-0.50",
        validation_segment_macro_f1=verified_score,
    )
    provenance = BundleProvenance(
        model_version_id=request.model_version_id,
        analysis_profile=request.analysis_profile_id,
        analysis_profile_sha256=analysis_profile_hash(data.analysis_profile),
        training=evidence,
        build_id=request.build_id,
        environment_sha256=content_hash(fitted.environment),
    )
    with output_directory(output) as root:
        manifest_sha256 = backend.write_bundle(
            fitted,
            root,
            provenance=provenance,
            analysis=data.analysis_profile,
        )
        bundle = verify_model_bundle(
            root,
            manifest_sha256=manifest_sha256,
            architecture_id=descriptor.architecture_id,
            implementation_version=descriptor.implementation_version,
        )
        bundle_bytes = (root / "manifest.json").stat().st_size + sum(
            member.size_bytes for member in bundle.members
        )
        if bundle_bytes > request.verification_runtime.model_cache_budget_bytes:
            raise ResourceBudgetExceeded("Model bundle exceeds the inference cache budget.")
        if (
            bundle.training != evidence
            or bundle.architecture_id != descriptor.architecture_id
            or bundle.model_version_id != request.model_version_id
            or bundle.analysis_profile != provenance.analysis_profile
            or bundle.analysis_profile_sha256 != provenance.analysis_profile_sha256
            or bundle.decoder_version != data.semantics.decoder_version
            or bundle.build_id != provenance.build_id
            or bundle.environment_sha256 != provenance.environment_sha256
        ):
            raise ValueError("written bundle changed the verified training identity or evidence")
        restored = backend.load_bundle(
            root,
            manifest_sha256=manifest_sha256,
            runtime=request.verification_runtime,
        )
        _validate_predictor(
            restored, request, descriptor.implementation_version, data.analysis_profile
        )
        after = restored.predict(validation, runtime=request.verification_runtime)
        evaluator(after)
        if not np.array_equal(before, after):
            raise ValueError("predictions changed after candidate bundle restoration")
    return CandidateTrainingResult(
        model_version_id=request.model_version_id,
        architecture_id=request.architecture_id,
        manifest_sha256=manifest_sha256,
        dataset_sha256=data.dataset_sha256,
        validation_reference_sha256=data.validation_references.content_sha256,
        validation_segment_macro_f1=verified_score,
        training_runtime=request.training_runtime,
        verification_runtime=request.verification_runtime,
        fit_statistics=TrainingFitStatistics(
            fit_seconds=fit_seconds,
            train_rows=training.row_count,
            validation_rows=validation.row_count,
        ),
    )
