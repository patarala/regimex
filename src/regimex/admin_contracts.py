"""Lightweight administrative requests and persisted resource metadata."""

from typing import Annotated, ClassVar, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    AwareDatetime,
    ConfigDict,
    Field,
    JsonValue,
    RootModel,
    ValidationError,
    model_validator,
)

from regimex.contracts import MAX_STEPS, Identifier, Seed, StrictModel
from regimex.data_catalog import (
    DatasetManifest,
    Partition,
    ReferenceSet,
    SnapshotMember,
    SplitGroup,
    content_hash,
)
from regimex.direction_quality import DirectionQualityEvidence
from regimex.directions import (
    DEFAULT_ANALYSIS_PROFILE,
    PREVIOUS_DIRECTION_POLICY,
    AnalysisConfig,
    DirectionAnnotations,
    ReferencePolicy,
)
from regimex.exports import ExportV2
from regimex.external_evaluations import ExternalEvaluation
from regimex.external_latency import ExternalLatencyEvidence
from regimex.history_contracts import DisplayName
from regimex.infrastructure.object_store import ObjectInfo
from regimex.market_config import GENERATOR_VERSION, GeneratorVersion, MarketConfig
from regimex.market_identity import (
    DRIFT_VERSION,
    MIXED_RECIPE_VERSION,
    DriftVersion,
    MixedRecipeVersion,
)
from regimex.mixed_scores import (
    MIXED_SELECTION_PROTOCOL,
    MixedIntervalScores,
    MixedSelectionProtocol,
)
from regimex.model_bundles import (
    BundleMember,
    CheckpointMetrics,
    CheckpointScores,
    ModelBundle,
    RepeatOutcome,
    TrainingEvidence,
)
from regimex.model_registry import (
    SEGMENT_MOE_ID,
    ArchitectureId,
    FixedUpdatePolicy,
    InferenceRuntime,
    SingleFitPolicy,
    TrainingPolicySpec,
    TrainingRuntime,
    TreeCount,
    TreeDepth,
    canonical_architecture_id,
)
from regimex.operations import Operation, OperationFailure, Sha256
from regimex.service_contracts import RegistryIdentifier
from regimex.storage import json_bytes
from regimex.training_groups import MAX_TRAINING_GROUP_SIZE, TrainingGroupMember


class RequestFingerprint(StrictModel):
    """Preserve the resolved request digest and recognize earlier profile defaults."""

    sha256: Sha256
    previous_hashes: tuple[Sha256, ...]

    @classmethod
    def for_profile_request(cls, request: StrictModel) -> Self:
        expanded = request.model_dump(mode="json")
        current = content_hash(expanded)
        # Reconstruct exactly what earlier servers persisted for omitted fields.
        previous = []
        analysis = getattr(request, "analysis", None)
        for version in ("2.1", "2.0"):
            if "analysis_profile_id" not in request.model_fields_set:
                expanded["analysis_profile_id"] = f"direction-32/{version}"
            if isinstance(analysis, AnalysisConfig) and "version" not in analysis.model_fields_set:
                expanded["analysis"]["version"] = version
            digest = content_hash(expanded)
            if digest != current and digest not in previous:
                previous.append(digest)
        return cls(sha256=current, previous_hashes=tuple(previous))


type RequestDigest = Sha256 | RequestFingerprint


def catalog_import_id(
    resource: Literal["dataset", "reference"], *, owner_id: str, request_sha256: Sha256
) -> str:
    """Derive a stable identifier for retries by the same owner."""
    digest = content_hash({"owner_id": owner_id, "request": request_sha256})
    return f"{resource}-{digest[:40]}"


type GenerationPopulation = Literal["exchange", "exchange_and_drift"]


class RawGenerationPlan(StrictModel):
    """Raw market generation has no annotation or model configuration."""

    seed: Seed
    experiment_count: Annotated[int, Field(ge=3, le=1000)]
    step_count: Annotated[int, Field(ge=64, le=MAX_STEPS)]
    market: MarketConfig | None = None
    population: GenerationPopulation = Field(
        default="exchange", exclude_if=lambda value: value == "exchange"
    )


class SplitPolicy(StrictModel):
    seed: Seed = 1729
    train_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.7
    validation_fraction: Annotated[float, Field(gt=0, lt=1)] = 0.15

    @model_validator(mode="after")
    def leave_test_partition(self) -> Self:
        if self.train_fraction + self.validation_fraction >= 1:
            raise ValueError("train and validation fractions must leave a test partition")
        return self


class GenerationSpec(StrictModel):
    kind: Literal["generation"] = "generation"
    dataset_id: Identifier
    plan: RawGenerationPlan
    splits: SplitPolicy = Field(default_factory=SplitPolicy)
    generator_version: GeneratorVersion | None = Field(
        default=None, exclude_if=lambda version: version is None
    )

    drift_generator_version: DriftVersion | None = Field(
        default=None, exclude_if=lambda version: version is None
    )

    mixed_recipe_version: MixedRecipeVersion | None = Field(
        default=None, exclude_if=lambda version: version is None
    )

    @model_validator(mode="after")
    def drift_version_requires_mixed_population(self) -> Self:
        if (
            self.drift_generator_version is not None or self.mixed_recipe_version is not None
        ) and self.plan.population != "exchange_and_drift":
            raise ValueError("A controlled-drift generator version requires a mixed dataset.")
        return self

    def pin_versions(self) -> Self:
        """Resolve new submissions once. Replays always use the versions in the saved job."""
        versions: dict[str, str] = {
            "generator_version": self.generator_version or GENERATOR_VERSION
        }
        if self.plan.population == "exchange_and_drift":
            versions.update(
                drift_generator_version=DRIFT_VERSION,
                mixed_recipe_version=MIXED_RECIPE_VERSION,
            )
        return self.model_copy(update=versions)

    @property
    def saved_generator_version(self) -> GeneratorVersion:
        # Queued jobs written before version pinning used generator 4.0.
        return self.generator_version or "4.0"


class CatalogBinding(StrictModel):
    """Stable source/group declarations admitted by an administrator or generator."""

    snapshot_id: UUID
    source_namespace: Identifier
    split_group: SplitGroup

    def member_for_validated_export(self, export: ExportV2, partition: Partition) -> SnapshotMember:
        return SnapshotMember.from_validated_export(
            export,
            source_namespace=self.source_namespace,
            split_group=self.split_group,
            partition=partition,
        )


class DatasetSelection(StrictModel):
    snapshot_id: UUID
    partition: Partition
    split_group: SplitGroup | None = Field(default=None, exclude_if=lambda group: group is None)


def distinct_snapshot_selections(
    members: tuple[DatasetSelection, ...],
) -> tuple[DatasetSelection, ...]:
    if len({member.snapshot_id for member in members}) != len(members):
        raise ValueError("dataset snapshot selections must be unique")
    return members


class DatasetSpec(StrictModel):
    dataset_id: Identifier
    members: Annotated[
        tuple[DatasetSelection, ...],
        Field(min_length=3, max_length=10000),
        AfterValidator(distinct_snapshot_selections),
    ]


class DatasetRecord(StrictModel):
    dataset_id: Identifier
    owner_id: Identifier
    manifest: DatasetManifest
    snapshot_ids: Annotated[tuple[UUID, ...], Field(min_length=3, max_length=10000)]
    created_at: AwareDatetime
    generation: GenerationSpec | None = None
    generation_provenance: ObjectInfo | None = None

    @model_validator(mode="after")
    def ordered_members(self) -> Self:
        if self.dataset_id != self.manifest.dataset_id or len(self.snapshot_ids) != len(
            self.manifest.members
        ):
            raise ValueError(
                "dataset identity and ordered stored snapshots must match its manifest"
            )
        if len(set(self.snapshot_ids)) != len(self.snapshot_ids):
            raise ValueError("dataset stored snapshots must be unique")
        if (self.generation is None) != (self.generation_provenance is None) or (
            self.generation is not None and self.generation.dataset_id != self.dataset_id
        ):
            raise ValueError("generated datasets require matching generation and provenance")
        return self


class AnnotationObject(StrictModel):
    source_namespace: Identifier
    snapshot_id: Identifier
    object: ObjectInfo


class ReferenceSetRecord(StrictModel):
    dataset_id: Identifier
    owner_id: Identifier
    references: ReferenceSet
    annotations: Annotated[tuple[AnnotationObject, ...], Field(min_length=1, max_length=10000)]
    created_at: AwareDatetime

    @model_validator(mode="after")
    def complete_annotation_objects(self) -> Self:
        expected = tuple(
            (member.source_namespace, member.snapshot_id, member.annotations_sha256)
            for member in self.references.members
        )
        actual = tuple(
            (member.source_namespace, member.snapshot_id, member.object.sha256)
            for member in self.annotations
        )
        if actual != expected:
            raise ValueError(
                "annotation objects must match ordered reference membership and hashes"
            )
        return self


class ReferenceGenerationSpec(StrictModel):
    kind: Literal["reference"] = "reference"
    dataset_id: Identifier
    reference_set_id: Identifier
    partition: Partition
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    analysis_profile_id: Identifier = DEFAULT_ANALYSIS_PROFILE
    policy: ReferencePolicy | None = Field(default=None, exclude_if=lambda value: value is None)

    @property
    def saved_policy(self) -> ReferencePolicy:
        return self.policy or PREVIOUS_DIRECTION_POLICY


class HumanAnnotation(StrictModel):
    snapshot_id: UUID
    annotation: DirectionAnnotations


def _unique_annotations(items: tuple[HumanAnnotation, ...]) -> tuple[HumanAnnotation, ...]:
    if len({item.snapshot_id for item in items}) != len(items):
        raise ValueError("human annotation snapshots must be unique")
    return items


HumanAnnotations = Annotated[
    tuple[HumanAnnotation, ...],
    Field(min_length=1, max_length=1000),
    AfterValidator(_unique_annotations),
]


class HumanReferenceImportBase(StrictModel):
    dataset_id: Identifier
    reference_set_id: Identifier
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    analysis_profile_id: Identifier = DEFAULT_ANALYSIS_PROFILE
    reviewer: Identifier
    blind_review: bool
    independent: bool
    annotations: HumanAnnotations


class ReferenceImportSpec(HumanReferenceImportBase):
    partition: Literal["train", "validation"]


class FinalReferenceImportSpec(HumanReferenceImportBase):
    partition: Literal["test"] = "test"


def _immutable_model_version(value: str) -> str:
    if value == "active":
        raise ValueError("Use an immutable model version ID.")
    return value


ImmutableModelVersion = Annotated[
    RegistryIdentifier,
    AfterValidator(_immutable_model_version),
    Field(json_schema_extra={"not": {"const": "active"}}),
]


class TrainingSpec(StrictModel):
    kind: Literal["training"] = "training"
    dataset_id: Identifier
    labels_reference_set_id: Identifier
    validation_reference_set_id: Identifier
    model_version_id: ImmutableModelVersion
    architecture_id: ArchitectureId
    parameters: dict[str, JsonValue]
    policy: TrainingPolicySpec
    training_runtime: TrainingRuntime
    inference_runtime: InferenceRuntime
    measure_warm_inference: bool = Field(default=False, exclude_if=lambda value: value is False)
    analysis_profile_id: Identifier
    build_id: Identifier
    benchmark_selection_id: Identifier | None = None
    group: TrainingGroupMember | None = Field(default=None, exclude_if=lambda group: group is None)
    selection_protocol: MixedSelectionProtocol | None = Field(
        default=None, exclude_if=lambda p: p is None
    )

    def selection_inputs(self) -> tuple[str | None, ...]:
        return (
            self.dataset_id,
            self.labels_reference_set_id,
            self.validation_reference_set_id,
            self.analysis_profile_id,
            self.benchmark_selection_id,
            self.selection_protocol,
        )


class PlannedTrainingRun(StrictModel):
    spec: TrainingSpec
    display_name: DisplayName | None


class TrainingGroupPlan(StrictModel):
    group_id: UUID
    runs: tuple[PlannedTrainingRun, ...] = Field(min_length=2, max_length=MAX_TRAINING_GROUP_SIZE)

    @model_validator(mode="after")
    def common_selection(self) -> Self:
        if len({run.spec.selection_inputs() for run in self.runs}) != 1:
            raise ValueError(
                "Use the same dataset, references, analysis profile and benchmark for every run."
            )
        if len({run.spec.model_version_id for run in self.runs}) != len(self.runs):
            raise ValueError("Each training run needs its own model version.")
        if any(run.spec.group is not None for run in self.runs):
            raise ValueError("Group membership is assigned when training is queued.")
        return self

    def request_hash(self) -> str:
        # A retry may cross a deploy and generates new candidate IDs. The receipt
        # binds the original names and ordered settings, including exact JSON numbers.
        return content_hash(
            self.model_dump(
                mode="json",
                exclude={
                    "runs": {
                        "__all__": {"spec": {"model_version_id", "build_id", "selection_protocol"}}
                    }
                },
            )
        )


class EvaluationSpec(StrictModel):
    mixed_protocol: MixedSelectionProtocol | None = Field(
        default=None, exclude_if=lambda p: p is None
    )
    imported_selection_protocol: MixedSelectionProtocol | None = Field(
        default=None, exclude_if=lambda p: p is None
    )
    kind: Literal["evaluation"] = "evaluation"
    model_version_id: ImmutableModelVersion
    dataset_id: Identifier
    reference_set_id: Identifier
    partition: Literal["validation", "test"] = "validation"
    benchmark_id: Identifier | None = None

    @model_validator(mode="after")
    def benchmark_matches_partition(self) -> Self:
        if (self.partition == "test") != (self.benchmark_id is not None):
            raise ValueError("test evaluation requires an explicit benchmark; validation has none")
        return self


class ImportedTrainingSpec(StrictModel):
    """Recorded bundle provenance for a completed fit outside the service queue."""

    kind: Literal["training"] = "training"
    origin: Literal["external"]
    model_version_id: Identifier
    architecture_id: ArchitectureId
    implementation_version: Identifier
    build_id: Identifier
    analysis_profile_id: Identifier
    evidence: TrainingEvidence
    weights: BundleMember
    configuration: dict[str, JsonValue] | None
    inference_runtime: InferenceRuntime

    @property
    def recorded_policy(self) -> TrainingPolicySpec | None:
        settings = (self.configuration or {}).get("training_policy")
        if not isinstance(settings, dict):
            return None
        try:
            policy = RootModel[TrainingPolicySpec].model_validate_json(json_bytes(settings)).root
        except ValidationError:
            return None
        return policy if policy.seeds == self.evidence.seeds else None


class PublicationRequest(StrictModel):
    """Activate a model using its workspace validation or its verified import receipt."""

    model_config = ConfigDict(
        json_schema_extra={
            "oneOf": [
                {"required": [source], "properties": {source: {"type": "string"}}}
                for source in ("evaluation_run_id", "imported_training_run_id")
            ]
        }
    )
    evaluation_run_id: UUID | None = Field(default=None, exclude_if=lambda value: value is None)
    imported_training_run_id: UUID | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    expected_previous: RegistryIdentifier | None = None

    @model_validator(mode="after")
    def single_source(self) -> Self:
        if (self.evaluation_run_id is None) == (self.imported_training_run_id is None):
            raise ValueError("Choose one validation evaluation or one verified imported run.")
        return self


class PublicationSpec(PublicationRequest):
    kind: Literal["publication"] = "publication"
    model_version_id: ImmutableModelVersion
    approved_metrics_sha256: Sha256 | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def approval_source(self) -> Self:
        if self.approved_metrics_sha256 is not None and self.evaluation_run_id is None:
            raise ValueError("A metrics approval requires a validation evaluation.")
        return self


AdminSpec = Annotated[
    GenerationSpec | ReferenceGenerationSpec | TrainingSpec | EvaluationSpec | PublicationSpec,
    Field(discriminator="kind"),
]
AdminKind = Literal["generation", "reference", "training", "evaluation", "publication"]
TrainingArchiveFilter = Literal["active", "archived", "all"]
MAX_ARCHIVE_SELECTION = 100
_ADMIN_SPEC = RootModel[AdminSpec]


def checked_admin_spec(spec: AdminSpec) -> AdminSpec:
    """Revalidate the discriminated request before hashing or queuing it."""
    return _ADMIN_SPEC.model_validate(spec.model_dump()).root


def admin_request_hash(spec: AdminSpec, display_name: str | None) -> str:
    request = spec.model_dump(mode="json")
    if display_name is not None:
        request["display_name"] = display_name
    return content_hash(request)


class TrainingRunName(StrictModel):
    run_id: UUID
    display_name: DisplayName | None
    revision: Annotated[int, Field(ge=0)]


class AdminRunRecord(StrictModel):
    run_id: UUID
    operation: Operation
    spec: AdminSpec | ImportedTrainingSpec
    output: dict[str, JsonValue] | None = None
    display_name: DisplayName | None = None
    name_revision: Annotated[int, Field(ge=0)] = 0
    weights_deletion_id: UUID | None = None
    archived_at: AwareDatetime | None = None
    external_evaluations: tuple[ExternalEvaluation, ...] = ()
    external_latency: ExternalLatencyEvidence | None = None

    @model_validator(mode="after")
    def same_operation(self) -> Self:
        if self.run_id != self.operation.operation_id or self.operation.kind != self.spec.kind:
            raise ValueError("administrative run identity and kind must match its operation")
        if (self.operation.state == "succeeded") != (self.output is not None):
            raise ValueError("only a successful administrative run has committed output")
        if isinstance(self.spec, ImportedTrainingSpec) != (self.operation.stage == "imported"):
            raise ValueError("imported training provenance requires a completed import")
        return self


def legacy_repeat_outcomes(
    spec: TrainingSpec | ImportedTrainingSpec, history: JsonValue
) -> tuple[RepeatOutcome, ...]:
    """Recover stopping reasons for verified histories written before backends recorded them."""
    if canonical_architecture_id(spec.architecture_id) not in ("tcn", SEGMENT_MOE_ID):
        return ()
    if not isinstance(history, dict):
        return ()
    policy = spec.recorded_policy if isinstance(spec, ImportedTrainingSpec) else spec.policy
    if policy is None or isinstance(policy, SingleFitPolicy):
        return ()
    unit = "update" if isinstance(policy, FixedUpdatePolicy) else "epoch"
    budget = policy.updates if isinstance(policy, FixedUpdatePolicy) else policy.epochs
    rows = history.get(unit + "s")
    if not isinstance(rows, list):
        return ()
    # The native codec verifies every seed's complete history before publication.
    # An epoch repeat that finishes below its budget can only have exhausted patience.
    last_step: dict[int, int] = {}
    for row in rows:
        if not isinstance(row, dict):
            return ()
        seed, step = row.get("seed"), row.get(unit)
        if (
            type(seed) is not int
            or type(step) is not int
            or not last_step.get(seed, 0) < step <= budget
        ):
            return ()
        last_step[seed] = step
    if tuple(last_step) != policy.seeds:
        return ()
    if isinstance(policy, FixedUpdatePolicy):
        if any(step != budget for step in last_step.values()):
            return ()
        return tuple(
            RepeatOutcome(seed=seed, step=step, reason="update_limit")
            for seed, step in last_step.items()
        )
    return tuple(
        RepeatOutcome(
            seed=seed,
            step=step,
            reason="epoch_limit" if step == policy.epochs else "early_stopping",
        )
        for seed, step in last_step.items()
    )


class ForestValidationPoint(StrictModel):
    trees: TreeCount
    validation_segment_macro_f1: Annotated[float, Field(ge=0, le=1)]


class ForestValidationCurve(StrictModel):
    """Validation measurements reconstructed from the first trees of a saved forest."""

    bundle_sha256: Sha256
    dataset_sha256: Sha256
    validation_reference_sha256: Sha256
    metric: Literal["decoded_segment_macro_f1/iou-0.50"]
    points: Annotated[tuple[ForestValidationPoint, ...], Field(min_length=2, max_length=128)]

    @model_validator(mode="after")
    def increasing_tree_counts(self) -> Self:
        counts = [point.trees for point in self.points]
        if counts != sorted(set(counts)):
            raise ValueError("Forest measurements require increasing tree counts")
        return self

    def matches_original_fit(
        self, spec: ImportedTrainingSpec, bundle_sha256: str, history: JsonValue
    ) -> bool:
        fits = history.get("fits") if isinstance(history, dict) else None
        if not isinstance(fits, list) or len(fits) != 1 or not isinstance(fits[0], dict):
            return False
        evidence = spec.evidence
        last = self.points[-1]
        return (
            spec.architecture_id == "adaptive"
            and (spec.configuration or {}).get("codec_version") == "adaptive-forest/1.0"
            and self.bundle_sha256 == bundle_sha256
            and self.dataset_sha256 == evidence.validation_population_sha256
            and self.validation_reference_sha256 == evidence.validation_references.content_sha256
            and fits[0].get("trees") == last.trees
            and fits[0].get("seed") == evidence.selected_seed
            and fits[0].get("validation_segment_macro_f1") == last.validation_segment_macro_f1
            and last.validation_segment_macro_f1 == evidence.validation_segment_macro_f1
        )


class TrainingVersions(StrictModel):
    """Keep the original fit identifiable after its weights are discarded."""

    build_id: Identifier
    implementation_version: Identifier
    feature_version: Identifier
    preprocessing_version: Identifier
    decoder_version: Identifier
    training_label_policy: Identifier
    validation_label_policy: Identifier

    @classmethod
    def from_bundle(cls, manifest: ModelBundle) -> Self:
        return cls(
            build_id=manifest.build_id,
            implementation_version=manifest.implementation_version,
            feature_version=manifest.feature_version,
            preprocessing_version=manifest.preprocessing_version,
            decoder_version=manifest.decoder_version,
            training_label_policy=manifest.training.labels.policy,
            validation_label_policy=manifest.training.validation_references.policy,
        )


class TrainingMetrics(StrictModel):
    mixed_validation: MixedIntervalScores | None = Field(
        default=None, exclude_if=lambda s: s is None
    )
    model_version_id: Identifier
    selected_seed: Seed
    validation_segment_macro_f1: Annotated[float, Field(ge=0, le=1)]
    history: JsonValue
    history_note: str | None = None
    repeat_outcomes: tuple[RepeatOutcome, ...] = ()
    direction_quality: DirectionQualityEvidence | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    forest_validation_curve: ForestValidationCurve | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def selection_protocol(self) -> MixedSelectionProtocol | None:
        if self.mixed_validation is not None:
            return self.mixed_validation.protocol
        if self.direction_quality and self.direction_quality.validation_aggregation:
            return MIXED_SELECTION_PROTOCOL
        return None


MAX_PROGRESS_BATCH = 512
# The largest epoch schedule has 64 seeds with 1,000 epochs each.
MAX_PROGRESS_POINTS = 64_000
type HistorySeries = Literal["candidates", "epochs", "updates", "fits"]


class CandidateProgress(CheckpointScores):
    series: ClassVar[HistorySeries] = "candidates"
    regularization: Annotated[float, Field(gt=0)]


class ForestFitProgress(CheckpointScores):
    series: ClassVar[HistorySeries] = "fits"
    seed: Seed
    trees: TreeCount
    max_depth: TreeDepth


class TemporalProgress(CheckpointMetrics):
    seed: Seed
    best_step: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    training_loss: Annotated[float, Field(ge=0)]
    validation_segment_macro_f1: float | None = Field(
        default=None, ge=0, le=1, exclude_if=lambda value: value is None
    )


class EpochProgress(TemporalProgress):
    series: ClassVar[HistorySeries] = "epochs"
    epoch: Annotated[int, Field(ge=1, le=1000)]
    stop_reason: Literal["early_stopping", "epoch_limit"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class UpdateProgress(TemporalProgress):
    series: ClassVar[HistorySeries] = "updates"
    update: Annotated[int, Field(ge=1, le=32_000)]
    stop_reason: Literal["update_limit"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


type ProgressPoint = CandidateProgress | EpochProgress | UpdateProgress | ForestFitProgress


_PROGRESS_POINT = RootModel[ProgressPoint]
_CHART_FIELDS = {
    "epoch",
    "update",
    "regularization",
    "trees",
    "max_depth",
    "seed",
    "training_loss",
    "stop_reason",
    "best_step",
    "validation_segment_macro_f1",
    "validation_interval_agreement",
}


def progress_measurement(row: dict[str, JsonValue]) -> dict[str, JsonValue]:
    point = _PROGRESS_POINT.model_validate({k: v for k, v in row.items() if k in _CHART_FIELDS})
    return point.root.model_dump(mode="json")


class TrainingProgress(StrictModel):
    attempt: Annotated[int, Field(ge=0)]
    cursor: Annotated[int, Field(ge=0, le=MAX_PROGRESS_POINTS)]
    has_more: bool
    history: dict[HistorySeries, list[ProgressPoint]]


class TrainingAttempt(StrictModel):
    attempt: Annotated[int, Field(gt=0)]
    outcome: Literal["failed", "cancelled", "retry"]
    ended_at: AwareDatetime
    failure: OperationFailure | None
    recorded_points: Annotated[int, Field(ge=0, le=MAX_PROGRESS_POINTS)]
    history: dict[HistorySeries, list[ProgressPoint]]

    @model_validator(mode="after")
    def recorded_history(self) -> Self:
        if sum(map(len, self.history.values())) > self.recorded_points:
            raise ValueError("The retained history exceeds the number of recorded measurements.")
        if any(
            point.series != series for series, points in self.history.items() for point in points
        ):
            raise ValueError("A retained training measurement belongs to a different series.")
        return self


def public_evaluation_metrics(report: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Keep missed intervals and their price windows in the owner's report."""
    return {key: value for key, value in report.items() if key != "validation_examples"}


class EvaluationRecord(StrictModel):
    run_id: UUID
    owner_id: Identifier
    model_version_id: Identifier
    bundle_sha256: Sha256
    inference_policy_sha256: Sha256
    dataset_id: Identifier
    dataset_sha256: Sha256
    reference_set_id: Identifier
    reference_sha256: Sha256
    partition: Literal["validation", "test"]
    report: ObjectInfo
    metrics: dict[str, JsonValue]
    quality_status: Literal["validation_only"] = "validation_only"
    created_at: AwareDatetime
