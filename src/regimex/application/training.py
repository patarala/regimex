"""Train a candidate through a registered backend and verify its saved restoration.

This worker-side operation does not publish a deployment or grant final-reference
access. Public authorization, durable operation commits and process resource
limits belong to the persistent service boundary.
"""

import time
from dataclasses import dataclass, field
from functools import cached_property
from itertools import accumulate, pairwise
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import AfterValidator, Field, JsonValue

from regimex.contracts import Identifier, StrictModel
from regimex.data_catalog import (
    LabeledSnapshot,
    RawTrainingData,
    TrainingCatalog,
    analysis_profile_hash,
    content_hash,
)
from regimex.directions import (
    DIRECTION_NAMES,
    TRAINING_PROFILES,
    AnalysisConfig,
    DirectionInterval,
    DirectionSpan,
    is_mixed_direction_policy,
)
from regimex.evaluation import (
    MixedIntervalEvaluator,
    dense_labels,
    report,
    segment_checkpoint_scores,
    segment_macro_f1,
    validate_interval_grid,
)
from regimex.exports import SnapshotValidation
from regimex.features import DoubleArray, IntArray
from regimex.market_identity import DRIFT_SOURCE_ID
from regimex.mixed_scores import MixedIntervalScores, MixedSelectionProtocol, ReferenceSource
from regimex.model_bundles import CheckpointScores, TrainingEvidence, verify_model_bundle
from regimex.model_contracts import (
    BundleProvenance,
    FitResult,
    HistoryCallback,
    LoadedPredictor,
    ModelBackend,
    ObservationInputs,
    TrainingInputs,
)
from regimex.model_errors import NoValidationDirections
from regimex.model_registry import (
    ArchitectureDescriptor,
    ArchitectureId,
    ArchitectureRegistry,
    InferenceRuntime,
    RegistryError,
    SegmentMoEParameters,
    TrainingPolicySpec,
    TrainingRuntime,
    canonical_architecture_id,
)
from regimex.operations import Sha256
from regimex.prediction_inputs import PredictionSequenceInfo
from regimex.probabilities import probabilities_valid
from regimex.reference_stability import stability_weights
from regimex.resource_limits import ResourceBudgetExceeded
from regimex.score_contracts import scores_agree
from regimex.segmentation import DecoderGrid
from regimex.storage import output_directory
from regimex.training_recovery import TrainingRecovery
from regimex.training_statistics import TrainingFitStatistics
from regimex.validation_examples import missed_interval_examples
from regimex.validation_review import validation_review


class TrainingRequest(StrictModel):
    run_id: Identifier
    model_version_id: Identifier
    architecture_id: Annotated[ArchitectureId, AfterValidator(canonical_architecture_id)]
    parameters: dict[str, JsonValue]
    policy: TrainingPolicySpec
    training_runtime: TrainingRuntime
    verification_runtime: InferenceRuntime
    selection_protocol: MixedSelectionProtocol | None = Field(
        default=None, exclude_if=lambda p: p is None
    )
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


def observation_inputs(
    snapshots: tuple[LabeledSnapshot, ...], *, validation: SnapshotValidation | None = None
) -> ObservationInputs:
    """Keep original observations, timing and units; backends construct their features."""
    return ObservationInputs.from_exports(
        ((item.experiment_id, item.export) for item in snapshots), validation=validation
    )


def mixed_interval_evaluator(
    snapshots: tuple[LabeledSnapshot, ...], inputs: ObservationInputs
) -> MixedIntervalEvaluator:
    sources: list[ReferenceSource] = []
    expected = []
    for sample in snapshots:
        export = sample.export
        source = export.source.source_id
        if source not in ("regimex-exchange", DRIFT_SOURCE_ID):
            raise ValueError(
                "Mixed scoring requires native exchange or controlled-drift experiments."
            )
        experiment_id = sample.experiment_id
        for instrument in export.instruments:
            expected.append((experiment_id, instrument.instrument_id, export.time_grid.step_count))
            sources.append("known_direction" if source == DRIFT_SOURCE_ID else "simulator")
    if expected != [(i.experiment_id, i.instrument_id, i.step_count) for i in inputs.info]:
        raise ValueError("Mixed source assignments must align with the evaluation sequences")
    return MixedIntervalEvaluator(tuple(sources), tuple(info.experiment_id for info in inputs.info))


def reference_intervals(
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
    mixed: MixedIntervalEvaluator | None = None
    _grids: tuple[DecoderGrid, ...] = field(init=False, repr=False, compare=False)
    _offsets: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.reference_kind not in {"automatic", "human"}:
            raise ValueError("unknown reference kind")
        if self.mixed is not None and self.mixed.group_ids != tuple(
            info.experiment_id for info in self.inputs.info
        ):
            raise ValueError("Mixed source assignments must align with the evaluation sequences")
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

    def validate_probabilities(self, probabilities: DoubleArray) -> None:
        if not isinstance(probabilities, np.ndarray) or probabilities.dtype != np.float64:
            raise ValueError("backend probabilities must be a float64 array")
        probabilities_valid(probabilities, self._offsets[-1])

    def _decode(
        self, probabilities: DoubleArray, *, with_statistics: bool = True
    ) -> tuple[IntArray, tuple[tuple[DirectionSpan, ...], ...]]:
        self.validate_probabilities(probabilities)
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
        review_samples: tuple[LabeledSnapshot, ...] | None = None,
        equal_source_primary: bool = True,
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
            mixed=self.mixed,
            equal_source_primary=equal_source_primary,
        )
        if include_validation_diagnostics:
            examples = missed_interval_examples(
                self.inputs, self.references, predicted, min_duration=self.analysis.min_duration
            )
            if review_samples is not None:
                examples["review"] = validation_review(
                    self.inputs, self.references, predicted, review_samples, labels, probabilities
                )
            metrics["validation_examples"] = examples
        return metrics

    def checkpoint_scores(self, probabilities: DoubleArray) -> CheckpointScores:
        _, spans = self._decode(probabilities, with_statistics=False)
        if self.mixed is None:
            return segment_checkpoint_scores(self.references, spans)
        summary, agreement = self.mixed.measure(self.references, spans, with_agreement=True)
        return CheckpointScores(
            validation_segment_macro_f1=self._selection_score(summary),
            validation_interval_agreement=agreement,
        )

    @staticmethod
    def _selection_score(summary: MixedIntervalScores) -> float:
        if summary.equal_source_macro_f1 is None:
            raise ValueError("Mixed checkpoint selection requires both reference sources.")
        return summary.equal_source_macro_f1

    def selection(self, probabilities: DoubleArray) -> tuple[float, MixedIntervalScores | None]:
        _, spans = self._decode(probabilities, with_statistics=False)
        if self.mixed is None:
            return segment_macro_f1(self.references, spans), None
        summary, _ = self.mixed.measure(self.references, spans)
        return self._selection_score(summary), summary

    def __call__(self, probabilities: DoubleArray) -> float:
        return self.selection(probabilities)[0]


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


class TrainingSession:
    """One verified split and scoring rule for a sequence of independent fits.

    Backends receive the same immutable observations. Each fit gets fresh
    target arrays, its own optimizer, preprocessing and progress sink.
    """

    def __init__(
        self,
        data: RawTrainingData | TrainingCatalog,
        *,
        registry: ArchitectureRegistry,
        selection_protocol: MixedSelectionProtocol | None = None,
    ) -> None:
        # The loader validates and owns its snapshot. Standalone values can come from
        # model_copy() or model_construct(), which bypass Pydantic's validators.
        if isinstance(data, TrainingCatalog):
            data, checks = data.load_checked()
        else:
            checks = SnapshotValidation()
            data = checks.check_copy(RawTrainingData, data)
        if data.semantics.decoder_version != data.analysis_profile.decoder_version:
            raise ValueError("training references require an unsupported shared decoder")
        validation_references = reference_intervals(data.validation)
        if not any(
            interval.direction is not None
            for reference in validation_references
            for interval in reference
        ):
            raise NoValidationDirections()
        training = observation_inputs(data.train, validation=checks)
        validation = observation_inputs(data.validation, validation=checks)
        targets = np.concatenate(
            [
                dense_labels(intervals, item.step_count)
                for intervals, item in zip(
                    reference_intervals(data.train), training.info, strict=True
                )
            ]
        )
        mixed = None
        if selection_protocol:
            if not is_mixed_direction_policy(data.validation_references.policy):
                raise ValueError("Mixed checkpoint selection requires mixed validation references.")
            mixed = mixed_interval_evaluator(data.validation, validation)
            labeled_sources = {
                source
                for source, spans in zip(mixed.sources, validation_references, strict=True)
                if any(span.direction is not None for span in spans)
            }
            if len(labeled_sources) != 2:
                raise ValueError(
                    "Mixed checkpoint selection requires labeled intervals "
                    "from both reference sources."
                )
        evaluator = SharedSelectionEvaluator(
            validation,
            validation_references,
            data.analysis_profile,
            data.validation_references.kind,
            mixed,
        )
        groups = data.training_groups
        self._data = data
        self._registry = registry
        self._protocol = selection_protocol
        self._training = training
        self._targets = targets
        self._evaluator = evaluator
        self._group_ids = (
            tuple(
                group
                for snapshot, group in zip(data.train, groups, strict=True)
                for _ in snapshot.export.instruments
            )
            if groups is not None
            else None
        )

    @cached_property
    def _stability_weights(self) -> DoubleArray:
        return stability_weights(self._data.train)

    def fit(
        self,
        request: TrainingRequest,
        output: Path,
        *,
        worker_id: str,
        on_history: HistoryCallback | None = None,
        recovery: TrainingRecovery | None = None,
    ) -> CandidateTrainingResult:
        request = TrainingRequest.checked_copy(request)
        if request.selection_protocol != self._protocol:
            raise ValueError("All fits in a session must use its selection protocol.")
        registry, data = self._registry, self._data
        profile = TRAINING_PROFILES.get(request.analysis_profile_id)
        if profile is not None and profile != data.analysis_profile:
            raise ValueError("The requested analysis profile differs from the training labels.")
        training, targets = self._training, self._targets
        evaluator, validation = self._evaluator, self._evaluator.inputs
        descriptor = registry.get(request.architecture_id)
        parameters = descriptor.validate_parameters(request.parameters)
        descriptor.validate_training_policy(request.policy)
        for item in (*data.train, *data.validation):
            descriptor.validate_observation_fields(item.export.capabilities.observation_fields())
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
        if request.architecture_id == "routed-experts" and self._group_ids is None:
            raise ValueError("Routed expert calibration requires catalogued training groups.")
        fit_started = time.perf_counter()
        training_inputs = TrainingInputs(
            training,
            targets,
            on_history=on_history,
            recovery=recovery,
            label_weights=(
                self._stability_weights
                if isinstance(parameters, SegmentMoEParameters)
                and parameters.label_weighting == "stability"
                else None
            ),
            group_ids=self._group_ids,
        )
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
        manifest_sha256, verified_score, predict_seconds = self._save_and_verify(
            output, request, descriptor, backend, fitted
        )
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
                restored_steps=recovery.restored_steps if recovery else 0,
                fit_seconds=fit_seconds,
                verification_predict_seconds=predict_seconds,
                train_rows=training.row_count,
                validation_rows=validation.row_count,
            ),
        )

    def _save_and_verify(
        self,
        output: Path,
        request: TrainingRequest,
        descriptor: ArchitectureDescriptor,
        backend: ModelBackend,
        fitted: FitResult,
    ) -> tuple[str, float, float]:
        data, evaluator = self._data, self._evaluator
        validation = evaluator.inputs
        _validate_predictor(
            fitted.predictor, request, descriptor.implementation_version, data.analysis_profile
        )
        before = fitted.predictor.predict(validation, runtime=request.verification_runtime)
        verified_score, mixed_validation = evaluator.selection(before)
        # A backend may reuse its output buffer during serialization or restored
        # prediction. Retain independent evidence of the fitted model's probabilities.
        before = before.copy()
        if not scores_agree(verified_score, fitted.validation_score):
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
            mixed_validation=mixed_validation,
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
                raise ValueError(
                    "written bundle changed the verified training identity or evidence"
                )
            restored = backend.load_bundle(
                root,
                manifest_sha256=manifest_sha256,
                runtime=request.verification_runtime,
            )
            _validate_predictor(
                restored, request, descriptor.implementation_version, data.analysis_profile
            )
            predict_started = time.perf_counter()
            after = restored.predict(validation, runtime=request.verification_runtime)
            predict_seconds = time.perf_counter() - predict_started
            # The evaluator already decoded the independent snapshot above. Validate
            # the restored array contract, then require identical inputs to that decoder.
            evaluator.validate_probabilities(after)
            if not np.array_equal(before, after):
                raise ValueError("predictions changed after candidate bundle restoration")
        return manifest_sha256, verified_score, predict_seconds


def train_candidate(
    data: RawTrainingData | TrainingCatalog,
    request: TrainingRequest,
    output: Path,
    *,
    registry: ArchitectureRegistry,
    worker_id: str,
    on_history: HistoryCallback | None = None,
    recovery: TrainingRecovery | None = None,
) -> CandidateTrainingResult:
    """Create a verified candidate using train/validation, without opening final data.

    The caller establishes the benchmark reservation/selection boundary before
    scheduling scientific searches. Unit behavior fixtures are not final data.
    """
    session = TrainingSession(
        data, registry=registry, selection_protocol=request.selection_protocol
    )
    return session.fit(
        request, output, worker_id=worker_id, on_history=on_history, recovery=recovery
    )
