"""Bind a locally fitted candidate to the request and its original selection data."""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, ConfigDict, Field, JsonValue

from regimex import __version__
from regimex.admin_contracts import TrainingSpec
from regimex.canonical_json import content_hash
from regimex.contracts import Identifier, StrictModel
from regimex.data_catalog import DatasetManifest, ReferenceSet
from regimex.directions import AnalysisConfig
from regimex.mixed_scores import MixedSelectionProtocol
from regimex.model_bundles import ModelBundle, read_bundle_json, verify_model_bundle
from regimex.model_registry import (
    ArchitectureDescriptor,
    ArchitectureId,
    InferenceRuntime,
    TrainingPolicySpec,
    TrainingRuntime,
    canonical_architecture_id,
)
from regimex.operations import Sha256
from regimex.training_statistics import TrainingFitStatistics, WarmInferenceTiming


class _FittedSettings(StrictModel):
    """Fields shared by built-in fits. Each backend validates its own codec on load."""

    model_config = ConfigDict(extra="ignore")
    parameters: dict[str, JsonValue]
    training_policy: TrainingPolicySpec
    training_runtime: TrainingRuntime
    analysis: AnalysisConfig
    environment: dict[str, JsonValue]


class TrainingRequest(StrictModel):
    run_id: Identifier
    model_version_id: Identifier
    architecture_id: Annotated[ArchitectureId, AfterValidator(canonical_architecture_id)]
    parameters: dict[str, JsonValue]
    policy: TrainingPolicySpec
    training_runtime: TrainingRuntime
    verification_runtime: InferenceRuntime
    measure_warm_inference: bool = Field(default=False, exclude_if=lambda value: value is False)
    selection_protocol: MixedSelectionProtocol | None = Field(
        default=None, exclude_if=lambda p: p is None
    )
    analysis_profile_id: Identifier
    build_id: Identifier

    def verify_fitted_bundle(
        self, root: Path, *, manifest_sha256: str, descriptor: ArchitectureDescriptor
    ) -> ModelBundle:
        bundle = verify_model_bundle(
            root,
            manifest_sha256=manifest_sha256,
            architecture_id=self.architecture_id,
            implementation_version=descriptor.implementation_version,
        )
        if descriptor.is_builtin:
            config = read_bundle_json(root / bundle.member_paths["configuration"], _FittedSettings)
            # Compare resolved parameters. Some codecs omit defaults in saved JSON.
            if not (
                descriptor.validate_parameters(config.parameters)
                == descriptor.validate_parameters(self.parameters)
                and config.training_policy == self.policy
                and config.training_runtime == self.training_runtime
                and bundle.matches_analysis(config.analysis)
                and content_hash(config.environment) == bundle.environment_sha256
            ):
                raise ValueError("Completed run differs from the requested training settings.")
        return bundle

    @classmethod
    def for_worker(cls, spec: TrainingSpec, run_id: str) -> Self:
        return cls(
            run_id=run_id,
            model_version_id=spec.model_version_id,
            architecture_id=spec.architecture_id,
            parameters=spec.parameters,
            policy=spec.policy,
            training_runtime=spec.training_runtime,
            verification_runtime=spec.inference_runtime,
            measure_warm_inference=spec.measure_warm_inference,
            selection_protocol=spec.selection_protocol,
            analysis_profile_id=spec.analysis_profile_id,
            # The worker may have been upgraded since the API accepted this run.
            build_id=__version__,
        )


@dataclass(frozen=True, slots=True)
class CandidateInputs:
    dataset_sha256: str
    split_manifest_sha256: str
    labels: ReferenceSet
    validation: ReferenceSet
    train_rows: int
    validation_rows: int
    first_validation_steps: int

    @classmethod
    def from_catalog(
        cls, dataset: DatasetManifest, labels: ReferenceSet, validation: ReferenceSet
    ) -> Self:
        rows = {"train": 0, "validation": 0}
        first_validation_steps = 0
        for member in dataset.members:
            if member.partition in rows:
                rows[member.partition] += member.step_count * len(member.instrument_ids)
            if member.partition == "validation" and not first_validation_steps:
                first_validation_steps = member.step_count
        return cls(
            dataset.content_sha256,
            dataset.split_manifest_sha256,
            labels,
            validation,
            rows["train"],
            rows["validation"],
            first_validation_steps,
        )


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

    def verify(
        self, request: TrainingRequest, bundle: ModelBundle, inputs: CandidateInputs
    ) -> None:
        """Check the verified bundle against independent records before reusing its score."""
        evidence = bundle.training
        if not (
            self.model_version_id == bundle.model_version_id == request.model_version_id
            and self.architecture_id == bundle.architecture_id == request.architecture_id
            and self.training_runtime == request.training_runtime
            and self.verification_runtime == request.verification_runtime
            and bundle.build_id == request.build_id
            and evidence.run_id == request.run_id
            and evidence.seeds == request.policy.seeds
        ):
            raise ValueError("Completed run differs from the training request.")
        # External fits can declare other sources and parent models. Both the
        # worker and offline runner train from a single registered split.
        if not (
            self.dataset_sha256 == evidence.dataset_sha256 == inputs.dataset_sha256
            and evidence.split_manifest_sha256 == inputs.split_manifest_sha256
            and evidence.validation_population_sha256 == inputs.dataset_sha256
            and evidence.labels == inputs.labels.identity()
            and evidence.validation_references == inputs.validation.identity()
            and self.validation_reference_sha256 == inputs.validation.content_sha256
            and not evidence.additional_training_sources
            and not evidence.parent_models
        ):
            raise ValueError("Completed run differs from the requested data or references.")
        mixed = evidence.mixed_validation
        if not (
            bundle.analysis_profile == request.analysis_profile_id
            and bundle.matches_analysis(inputs.validation.analysis_profile)
            and bundle.decoder_version == inputs.validation.semantics.decoder_version
            and (mixed.protocol if mixed else None) == request.selection_protocol
            and self.validation_segment_macro_f1 == evidence.validation_segment_macro_f1
        ):
            raise ValueError("Completed run has a different validation protocol or score.")
        if (
            self.fit_statistics.train_rows != inputs.train_rows
            or self.fit_statistics.validation_rows != inputs.validation_rows
        ):
            raise ValueError(
                "Candidate row counts differ from the training and validation partitions."
            )
        warm = self.fit_statistics.warm_inference
        if (
            (warm is not None) != request.measure_warm_inference
            or (warm is not None and self.fit_statistics.verification_predict_seconds is None)
            or (
                isinstance(warm, WarmInferenceTiming)
                and warm.sample_rows != inputs.first_validation_steps
            )
        ):
            raise ValueError("Warm inference result differs from the request or validation sample.")
