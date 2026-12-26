"""Administrative HTTP workflows over explicit application operations."""

import hashlib
import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Annotated, Literal, Protocol, Self
from urllib.parse import urlencode
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from pydantic import (
    AfterValidator,
    AwareDatetime,
    ConfigDict,
    Field,
    JsonValue,
    RootModel,
    ValidationError,
    field_validator,
)

from regimex import __version__
from regimex.admin_contracts import (
    MAX_ARCHIVE_SELECTION,
    MAX_PROGRESS_POINTS,
    AdminKind,
    AdminRunRecord,
    DatasetRecord,
    DatasetSelection,
    DatasetSpec,
    EvaluationRecord,
    EvaluationSpec,
    FinalReferenceImportSpec,
    GenerationSpec,
    HumanAnnotations,
    ImmutableModelVersion,
    ImportedTrainingSpec,
    PlannedTrainingRun,
    PublicationRequest,
    PublicationSpec,
    RawGenerationPlan,
    ReferenceGenerationSpec,
    ReferenceImportSpec,
    ReferenceSetRecord,
    RequestDigest,
    RequestFingerprint,
    SplitPolicy,
    TrainingArchiveFilter,
    TrainingAttempt,
    TrainingMetrics,
    TrainingProgress,
    TrainingRunName,
    TrainingSpec,
    distinct_snapshot_selections,
)
from regimex.api_operations import OperationView, submission_source
from regimex.api_pagination import Limit, Offset, Search
from regimex.application.training_estimates import TrainingEstimates
from regimex.application.training_metrics import RepeatSummary, repeat_summary
from regimex.contracts import Identifier, StrictModel
from regimex.data_catalog import (
    CURRENT_TRAINING_SEMANTICS,
    DatasetManifest,
    ReferenceSet,
    content_hash,
    training_profile_id,
)
from regimex.deletion_contracts import DeletionPreview
from regimex.directions import (
    DEFAULT_ANALYSIS_PROFILE,
    TRAINING_PROFILES,
    AnalysisConfig,
    DirectionAnnotations,
)
from regimex.external_evaluations import ExternalEvaluation
from regimex.external_latency import ExternalLatencyEvidence
from regimex.history_contracts import DisplayName, DisplayNameUpdate
from regimex.http_json import json_body, json_body_schema
from regimex.json_input import check_json
from regimex.mixed_scores import MixedSelectionProtocol
from regimex.model_registry import (
    LEGACY_SEGMENT_MOE_ID,
    SEGMENT_MOE_ID,
    FixedUpdatePolicy,
    InferenceRuntime,
    SingleFitPolicy,
    TrainingArchitectureId,
    TrainingPolicy,
    TrainingPolicySpec,
    TrainingRuntime,
    canonical_architecture_id,
    configured_parameter_count,
    resolve_training_policy,
)
from regimex.operations import LaunchSource
from regimex.paired_scores import PairedValidationScore
from regimex.preparation import (
    PreparationPage,
    PreparationRequest,
    PreparationRetry,
    PreparationView,
)
from regimex.service_contracts import NotFound, Principal, RegistryIdentifier
from regimex.storage import json_bytes
from regimex.training_groups import MAX_TRAINING_GROUP_SIZE
from regimex.training_statistics import TrainingRunStatistics


class FinalEvaluationService(Protocol):
    def get_final_reference_metadata(
        self, principal: Principal, reference_set_id: str
    ) -> ReferenceSetRecord: ...

    def import_final_references(
        self,
        principal: Principal,
        spec: FinalReferenceImportSpec,
        *,
        idempotency_key: str | None = None,
        request_sha256: RequestDigest | None = None,
    ) -> ReferenceSetRecord: ...

    def submit_final_evaluation(
        self,
        principal: Principal,
        benchmark_id: str,
        model_version_id: str,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
    ) -> AdminRunRecord: ...


class AdminAPIService(FinalEvaluationService, Protocol):
    def compare_training_validation(
        self, principal: Principal, first_id: UUID, second_id: UUID
    ) -> PairedValidationScore: ...

    def start_preparation(
        self,
        principal: Principal,
        preparation_id: UUID,
        request: PreparationRequest,
        launch_source: LaunchSource,
    ) -> PreparationView: ...
    def get_preparation(self, principal: Principal, preparation_id: UUID) -> PreparationView: ...
    def list_preparations(
        self, principal: Principal, limit: int, offset: int
    ) -> PreparationPage: ...
    def retry_preparation(
        self, principal: Principal, preparation_id: UUID, operation_id: UUID
    ) -> PreparationView: ...

    @property
    def max_generation_experiments(self) -> int: ...

    def set_training_archive(
        self, principal: Principal, run_ids: tuple[UUID, ...], *, archived: bool
    ) -> None: ...

    def rename_training_run(
        self, principal: Principal, run_id: UUID, update: DisplayNameUpdate
    ) -> TrainingRunName: ...

    def preview_weight_deletion(self, principal: Principal, run_id: UUID) -> DeletionPreview: ...

    def training_actions(
        self, principal: Principal, run_id: UUID, *, include_final: bool, limit: int, offset: int
    ) -> tuple[AdminRunRecord, ...]: ...

    def training_metrics(self, principal: Principal, run_id: UUID) -> TrainingMetrics: ...

    def training_attempts(
        self, principal: Principal, run_id: UUID
    ) -> tuple[TrainingAttempt, ...]: ...

    def training_progress(
        self, principal: Principal, run_id: UUID, *, attempt: int | None, after: int
    ) -> TrainingProgress: ...

    def submit_generation(
        self,
        principal: Principal,
        spec: GenerationSpec,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: str | None = None,
    ) -> AdminRunRecord: ...

    def create_dataset(
        self,
        principal: Principal,
        spec: DatasetSpec,
        *,
        idempotency_key: str | None = None,
        request_sha256: str | None = None,
    ) -> DatasetRecord: ...

    def generate_references(
        self,
        principal: Principal,
        spec: ReferenceGenerationSpec,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: RequestDigest | None = None,
    ) -> AdminRunRecord: ...

    def import_references(
        self,
        principal: Principal,
        spec: ReferenceImportSpec,
        *,
        idempotency_key: str | None = None,
        request_sha256: RequestDigest | None = None,
    ) -> ReferenceSetRecord: ...

    def submit_training(
        self,
        principal: Principal,
        spec: TrainingSpec,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: RequestDigest | None = None,
        display_name: str | None = None,
    ) -> AdminRunRecord: ...

    @property
    def max_training_group_size(self) -> int: ...

    @property
    def warm_inference_architectures(self) -> tuple[str, ...]: ...

    def estimate_training(
        self, principal: Principal, requests: tuple[TrainingSpec, ...]
    ) -> TrainingEstimates: ...

    def get_training_group(
        self, principal: Principal, group_id: UUID
    ) -> tuple[AdminRunRecord, ...]: ...

    def submit_training_group(
        self,
        principal: Principal,
        group_id: UUID,
        runs: tuple[PlannedTrainingRun, ...],
        *,
        launch_source: LaunchSource | None = None,
    ) -> tuple[AdminRunRecord, ...]: ...

    def submit_evaluation(
        self,
        principal: Principal,
        spec: EvaluationSpec,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: str | None = None,
    ) -> AdminRunRecord: ...

    def submit_publication(
        self,
        principal: Principal,
        spec: PublicationSpec,
        *,
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        request_sha256: str | None = None,
    ) -> AdminRunRecord: ...

    def get_run(self, principal: Principal, run_id: UUID) -> AdminRunRecord: ...

    def list_runs(
        self,
        principal: Principal,
        *,
        kind: AdminKind | None = None,
        archive: TrainingArchiveFilter = "all",
        q: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[AdminRunRecord, ...]: ...

    def get_dataset(self, principal: Principal, dataset_id: str) -> DatasetRecord: ...

    def iter_datasets(
        self,
        principal: Principal,
        *,
        development_only: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> Iterator[DatasetRecord]: ...

    def get_reference_set(
        self, principal: Principal, reference_set_id: str
    ) -> ReferenceSetRecord: ...

    def iter_reference_sets(
        self,
        principal: Principal,
        *,
        dataset_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Iterator[ReferenceSetRecord]: ...

    def get_reference_annotations(
        self,
        principal: Principal,
        reference_set_id: str,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[DirectionAnnotations, ...]: ...

    def get_evaluation(self, principal: Principal, run_id: UUID) -> EvaluationRecord: ...

    def read_evaluation_report(
        self,
        principal: Principal,
        run_id: UUID,
    ) -> dict[str, JsonValue]: ...

    def get_metrics(
        self,
        principal: Principal,
        model_version_id: str = "active",
    ) -> dict[str, JsonValue]: ...


class GeneratedDatasetRequest(StrictModel):
    mode: Literal["generate"]
    plan: RawGenerationPlan
    splits: SplitPolicy = Field(default_factory=SplitPolicy)


class SnapshotDatasetRequest(StrictModel):
    mode: Literal["snapshots"]
    members: Annotated[
        tuple[DatasetSelection, ...],
        Field(min_length=3, max_length=1000),
        AfterValidator(distinct_snapshot_selections),
    ]


class DatasetRequest(
    RootModel[
        Annotated[GeneratedDatasetRequest | SnapshotDatasetRequest, Field(discriminator="mode")]
    ]
):
    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False)


class ReferenceProfileRequest(StrictModel):
    analysis_profile_id: Identifier = DEFAULT_ANALYSIS_PROFILE
    # Keep explicit settings intact for idempotent retries of historical requests.
    analysis: AnalysisConfig = Field(
        default_factory=lambda fields: TRAINING_PROFILES.get(
            fields["analysis_profile_id"], TRAINING_PROFILES[DEFAULT_ANALYSIS_PROFILE]
        )
    )


class AutomaticReferenceRequest(ReferenceProfileRequest):
    mode: Literal["automatic"]
    dataset_id: RegistryIdentifier
    partition: Literal["train", "validation", "test"]


class HumanReferenceRequest(ReferenceProfileRequest):
    mode: Literal["human_import"]
    dataset_id: RegistryIdentifier
    partition: Literal["train", "validation"]
    reviewer: Identifier
    blind_review: bool
    independent: bool
    annotations: HumanAnnotations


class ReferenceRequest(
    RootModel[
        Annotated[AutomaticReferenceRequest | HumanReferenceRequest, Field(discriminator="mode")]
    ]
):
    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False)


class TrainingRunRequest(StrictModel):
    # Omitted and null names retain the request digest used by existing receipts.
    display_name: DisplayName | None = Field(default=None, exclude_if=lambda value: value is None)
    dataset_id: RegistryIdentifier
    labels_reference_set_id: RegistryIdentifier
    validation_reference_set_id: RegistryIdentifier
    architecture_id: TrainingArchitectureId
    parameters: dict[str, JsonValue]
    policy: TrainingPolicySpec
    training_runtime: TrainingRuntime = Field(default_factory=TrainingRuntime)
    inference_runtime: InferenceRuntime = Field(default_factory=InferenceRuntime)
    measure_warm_inference: bool = Field(default=False, exclude_if=lambda value: value is False)
    analysis_profile_id: Identifier = DEFAULT_ANALYSIS_PROFILE
    benchmark_selection_id: RegistryIdentifier

    def resolve(self) -> tuple[Self, RequestFingerprint]:
        policy = resolve_training_policy(self.architecture_id, self.policy)
        resolved = self.model_copy(update={"policy": policy})
        fingerprint = RequestFingerprint.for_profile_request(resolved)
        if self.architecture_id == SEGMENT_MOE_ID:
            previous = resolved.model_copy(update={"architecture_id": LEGACY_SEGMENT_MOE_ID})
        elif policy is not self.policy:
            # Earlier receipts expanded an omitted baseline seed list to three seeds.
            previous = self
        else:
            return resolved, fingerprint
        original = RequestFingerprint.for_profile_request(previous)
        return resolved, RequestFingerprint(
            sha256=fingerprint.sha256,
            previous_hashes=(
                *fingerprint.previous_hashes,
                original.sha256,
                *original.previous_hashes,
            ),
        )

    def new_candidate(self) -> TrainingSpec:
        return TrainingSpec(
            **self.model_dump(exclude={"display_name"}),
            model_version_id=f"model-{uuid4().hex}",
            build_id=__version__,
        )


class TrainingEstimateRequest(StrictModel):
    runs: tuple[TrainingRunRequest, ...] = Field(min_length=1, max_length=MAX_TRAINING_GROUP_SIZE)


class TrainingGroupRequest(StrictModel):
    runs: tuple[TrainingRunRequest, ...] = Field(min_length=2, max_length=MAX_TRAINING_GROUP_SIZE)


class _TrainingRequestDiagnostics(TrainingRunRequest):
    @field_validator("policy", mode="plain")
    @classmethod
    def validate_budget(cls, value: object) -> TrainingPolicySpec:
        fields = value if isinstance(value, dict) else {}
        budget = fields.get("budget")
        if "budget" in fields and budget not in ("fit", "updates"):
            raise ValueError("budget must be 'fit' or 'updates', or omitted for epoch training")
        model: type[TrainingPolicySpec]
        if budget == "fit" or (budget is None and fields.get("optimizer") == "extra_trees"):
            model = SingleFitPolicy
        elif budget == "updates" or "updates" in fields or "validation_updates" in fields:
            model = FixedUpdatePolicy
        else:
            model = TrainingPolicy
        return model.model_validate_json(json.dumps(value))


def _validate_training_request(body: bytes) -> TrainingRunRequest:
    # Keep the original JSON for strict UUID/tuple validation and numeric identity.
    # In particular, two different policies cannot occupy the same request field.
    try:
        check_json(body)
    except ValueError as error:
        raise RequestValidationError(
            [
                {
                    "loc": ("body",),
                    "type": "json_invalid",
                    "msg": "Invalid or ambiguous training JSON.",
                }
            ]
        ) from error
    try:
        return TrainingRunRequest.model_validate_json(body)
    except ValidationError as error:
        # Keep the original union and digests for every accepted request. On failure,
        # validate the indicated budget alone so field paths match the submitted JSON.
        if any(item["loc"][:1] == ("policy",) for item in error.errors(include_input=False)):
            _TrainingRequestDiagnostics.model_validate_json(body)
        raise


class EvaluationRequest(StrictModel):
    model_version_id: ImmutableModelVersion
    dataset_id: RegistryIdentifier
    reference_set_id: RegistryIdentifier
    partition: Literal["validation"] = "validation"


class ImportedTrainingView(ImportedTrainingSpec):
    external_evaluations: tuple[ExternalEvaluation, ...]
    external_latency: ExternalLatencyEvidence | None


class AdminRunView(StrictModel):
    run_id: UUID
    job: OperationView
    output: dict[str, JsonValue] | None
    weights_deletion_id: UUID | None = None
    archived_at: AwareDatetime | None = None
    polling_url: str
    training: TrainingSpec | ImportedTrainingView | None = None
    final_benchmark_id: Identifier | None = Field(
        default=None, exclude_if=lambda item: item is None
    )
    external_evaluations: tuple[ExternalEvaluation, ...] = Field(
        default=(), exclude_if=lambda items: not items
    )
    external_latency: ExternalLatencyEvidence | None = Field(
        default=None, exclude_if=lambda item: item is None
    )
    trainable_parameters: int | None = None
    statistics: TrainingRunStatistics | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    display_name: DisplayName | None = None
    name_revision: Annotated[int, Field(ge=0)] = 0


class TrainingGroupView(StrictModel):
    group_id: UUID
    items: tuple[AdminRunView, ...]


class AdminRunPage(StrictModel):
    items: tuple[AdminRunView, ...]
    limit: int
    offset: int


class TrainingMetricsView(TrainingMetrics):
    repeat_summary: RepeatSummary | None = Field(default=None, exclude_if=lambda s: s is None)


class TrainingValidationScore(StrictModel):
    selection_protocol: MixedSelectionProtocol | None = Field(
        default=None, exclude_if=lambda p: p is None
    )
    model_version_id: Identifier
    validation_segment_macro_f1: Annotated[float, Field(ge=0, le=1)]
    repeat_summary: RepeatSummary | None = Field(default=None, exclude_if=lambda s: s is None)


class TrainingArchiveUpdate(StrictModel):
    run_ids: Annotated[tuple[UUID, ...], Field(min_length=1, max_length=MAX_ARCHIVE_SELECTION)]
    archived: bool

    @field_validator("run_ids")
    @classmethod
    def unique_runs(cls, run_ids: tuple[UUID, ...]) -> tuple[UUID, ...]:
        if len(set(run_ids)) != len(run_ids):
            raise ValueError("Each training run must be listed only once.")
        return run_ids


class DatasetView(StrictModel):
    dataset_id: str
    content_sha256: str
    split_manifest_sha256: str
    snapshot_count: int
    partitions: dict[str, int]
    created_at: AwareDatetime
    manifest_url: str


class DatasetPage(StrictModel):
    items: tuple[DatasetView, ...]
    limit: int
    offset: int
    max_generation_experiments: int


class ReferenceView(StrictModel):
    reference_set_id: str
    dataset_id: str
    content_sha256: str
    partition: Literal["train", "validation", "test"]
    kind: Literal["automatic", "human"]
    policy: str
    independent: bool
    blind_review: bool
    reviewer: str | None
    created_at: AwareDatetime
    annotations_sealed: bool
    current_training_profile: bool
    analysis_profile_id: Identifier | None
    manifest_url: str | None


class ReferencePage(StrictModel):
    items: tuple[ReferenceView, ...]
    limit: int
    offset: int


def admin_run_view(record: AdminRunRecord, *, include_final: bool = False) -> AdminRunView:
    allowed = {
        "dataset_id",
        "dataset_sha256",
        "reference_set_id",
        "reference_sha256",
        "model_version_id",
        "architecture_id",
        "bundle_sha256",
        "manifest_sha256",
        "quality_status",
        "validation_segment_macro_f1",
        "evaluation_run_id",
        "published_model_version_id",
    }
    training: TrainingSpec | ImportedTrainingView | None = None
    saved_count = (record.output or {}).get("trainable_parameters")
    count = None
    if isinstance(record.spec, ImportedTrainingSpec):
        training = ImportedTrainingView(
            **record.spec.model_dump(),
            external_evaluations=record.external_evaluations,
            external_latency=record.external_latency,
        )
        parameters = (training.configuration or {}).get("parameters")
        if isinstance(parameters, dict):
            count = configured_parameter_count(training.architecture_id, parameters)
    elif isinstance(record.spec, TrainingSpec):
        training = record.spec
        count = (
            saved_count
            if type(saved_count) is int
            else configured_parameter_count(training.architecture_id, training.parameters)
        )
    if training is not None:
        allowed.add("versions")
        training = training.model_copy(
            update={"architecture_id": canonical_architecture_id(training.architecture_id)}
        )
    output = (
        None
        if record.output is None
        else {name: value for name, value in record.output.items() if name in allowed}
    )
    if output is not None and isinstance(architecture := output.get("architecture_id"), str):
        output["architecture_id"] = canonical_architecture_id(architecture)
    return AdminRunView(
        run_id=record.run_id,
        job=OperationView.from_operation(record.operation),
        training=training,
        final_benchmark_id=record.spec.benchmark_id
        if include_final and isinstance(record.spec, EvaluationSpec)
        else None,
        external_evaluations=record.external_evaluations
        if isinstance(training, TrainingSpec)
        else (),
        external_latency=record.external_latency if isinstance(training, TrainingSpec) else None,
        trainable_parameters=count,
        statistics=TrainingRunStatistics.from_operation(
            record.operation, record.output, now=datetime.now(UTC)
        )
        if isinstance(training, TrainingSpec)
        else None,
        display_name=record.display_name,
        name_revision=record.name_revision,
        output=output,
        weights_deletion_id=record.weights_deletion_id,
        archived_at=record.archived_at,
        polling_url=f"/api/v1/admin-runs/{record.run_id}",
    )


def _catalog_manifest(
    resource: Literal["datasets", "reference-sets"], key: str, identity: str
) -> str:
    # ASGI decodes slashes before path matching. The query route also preserves dot segments.
    return f"/api/v1/catalog/{resource}/manifest?{urlencode({key: identity})}"


def _dataset(record: DatasetRecord) -> DatasetView:
    counts = dict.fromkeys(("train", "validation", "test"), 0)
    for member in record.manifest.members:
        counts[member.partition] += 1
    return DatasetView(
        dataset_id=record.dataset_id,
        content_sha256=record.manifest.content_sha256,
        split_manifest_sha256=record.manifest.split_manifest_sha256,
        snapshot_count=len(record.snapshot_ids),
        partitions=counts,
        created_at=record.created_at,
        manifest_url=_catalog_manifest("datasets", "dataset_id", record.dataset_id),
    )


def reference_view(record: ReferenceSetRecord) -> ReferenceView:
    references = record.references
    return ReferenceView(
        reference_set_id=references.reference_set_id,
        dataset_id=record.dataset_id,
        content_sha256=references.content_sha256,
        partition=references.partition,
        kind=references.kind,
        policy=references.policy,
        independent=references.independent,
        blind_review=references.blind_review,
        reviewer=references.reviewer,
        created_at=record.created_at,
        annotations_sealed=references.partition == "test",
        current_training_profile=references.semantics == CURRENT_TRAINING_SEMANTICS,
        analysis_profile_id=training_profile_id(references.semantics),
        manifest_url=_catalog_manifest(
            "reference-sets", "reference_set_id", references.reference_set_id
        )
        if references.partition != "test"
        else None,
    )


def install_admin_routes(
    app: FastAPI, service: AdminAPIService, *, authenticate: Callable[..., Principal]
) -> None:
    Identity = Annotated[Principal, Depends(authenticate)]
    Key = Annotated[Identifier, Header(alias="Idempotency-Key")]
    DatasetBody = Annotated[DatasetRequest, Depends(json_body(DatasetRequest))]
    ReferenceBody = Annotated[ReferenceRequest, Depends(json_body(ReferenceRequest))]
    TrainingBody = Annotated[
        TrainingRunRequest,
        Depends(json_body(TrainingRunRequest, validate=_validate_training_request)),
    ]
    GroupBody = Annotated[TrainingGroupRequest, Depends(json_body(TrainingGroupRequest))]
    EstimateBody = Annotated[TrainingEstimateRequest, Depends(json_body(TrainingEstimateRequest))]
    NameBody = Annotated[DisplayNameUpdate, Depends(json_body(DisplayNameUpdate))]
    ArchiveBody = Annotated[TrainingArchiveUpdate, Depends(json_body(TrainingArchiveUpdate))]
    EvaluationBody = Annotated[EvaluationRequest, Depends(json_body(EvaluationRequest))]
    PublicationBody = Annotated[PublicationRequest, Depends(json_body(PublicationRequest))]
    PreparationBody = Annotated[PreparationRequest, Depends(json_body(PreparationRequest))]
    RetryBody = Annotated[PreparationRetry, Depends(json_body(PreparationRetry))]
    app.state.request_models += (
        PreparationRequest,
        PreparationRetry,
        DatasetRequest,
        ReferenceRequest,
        TrainingRunRequest,
        TrainingGroupRequest,
        TrainingEstimateRequest,
        DisplayNameUpdate,
        TrainingArchiveUpdate,
        EvaluationRequest,
        PublicationRequest,
    )

    @app.put(
        "/api/v1/training-preparations/{preparation_id}",
        status_code=202,
        openapi_extra=json_body_schema(PreparationRequest),
    )
    def prepare_data(
        preparation_id: UUID, identity: Identity, intake: PreparationBody, http_request: Request
    ) -> PreparationView:
        return service.start_preparation(
            identity, preparation_id, intake, submission_source(http_request, identity)
        )

    @app.get("/api/v1/training-preparations/{preparation_id}")
    def preparation(preparation_id: UUID, identity: Identity) -> PreparationView:
        return service.get_preparation(identity, preparation_id)

    @app.get("/api/v1/training-preparations")
    def preparations(identity: Identity, limit: Limit = 25, offset: Offset = 0) -> PreparationPage:
        return service.list_preparations(identity, limit, offset)

    @app.post(
        "/api/v1/training-preparations/{preparation_id}/retry",
        openapi_extra=json_body_schema(PreparationRetry),
    )
    def retry_preparation(
        preparation_id: UUID, identity: Identity, retry: RetryBody
    ) -> PreparationView:
        return service.retry_preparation(identity, preparation_id, retry.operation_id)

    @app.post(
        "/api/v1/datasets",
        status_code=201,
        response_model=None,
        responses={
            201: {"model": DatasetView, "description": "Dataset created from snapshots"},
            202: {"model": AdminRunView, "description": "Dataset generation queued"},
        },
        openapi_extra=json_body_schema(DatasetRequest),
    )
    def create_dataset(
        identity: Identity,
        intake: DatasetBody,
        http_request: Request,
        response: Response,
        idempotency_key: Key,
    ) -> AdminRunView | DatasetView:
        request = intake.root
        digest = content_hash(request.model_dump(mode="json"))
        if isinstance(request, GeneratedDatasetRequest):
            record = service.submit_generation(
                identity,
                GenerationSpec(
                    dataset_id=f"dataset-{uuid4().hex}", plan=request.plan, splits=request.splits
                ),
                idempotency_key=idempotency_key,
                launch_source=submission_source(http_request, identity),
                request_sha256=digest,
            )
            response.status_code = 202
            response.headers["Location"] = f"/api/v1/admin-runs/{record.run_id}"
            return admin_run_view(record)
        dataset_id = (
            "dataset-"
            + hashlib.sha256(
                json_bytes({"owner_id": identity.owner_id, "request": digest})
            ).hexdigest()[:40]
        )
        dataset = service.create_dataset(
            identity,
            DatasetSpec(dataset_id=dataset_id, members=request.members),
            idempotency_key=idempotency_key,
            request_sha256=digest,
        )
        response.headers["Location"] = f"/api/v1/datasets/{dataset.dataset_id}"
        return _dataset(dataset)

    @app.get("/api/v1/datasets")
    def list_datasets(
        identity: Identity, limit: Limit = 100, offset: Offset = 0, development_only: bool = False
    ) -> DatasetPage:
        return DatasetPage(
            items=tuple(
                _dataset(item)
                for item in service.iter_datasets(
                    identity, development_only=development_only, limit=limit, offset=offset
                )
            ),
            limit=limit,
            offset=offset,
            max_generation_experiments=service.max_generation_experiments,
        )

    @app.get("/api/v1/catalog/datasets")
    @app.get("/api/v1/datasets/{dataset_id}")
    def get_dataset(dataset_id: RegistryIdentifier, identity: Identity) -> DatasetView:
        return _dataset(service.get_dataset(identity, dataset_id))

    @app.get("/api/v1/catalog/datasets/manifest")
    @app.get("/api/v1/datasets/{dataset_id}/manifest")
    def dataset_manifest(dataset_id: RegistryIdentifier, identity: Identity) -> DatasetManifest:
        return service.get_dataset(identity, dataset_id).manifest

    @app.post(
        "/api/v1/reference-sets",
        status_code=201,
        response_model=None,
        responses={
            201: {"model": ReferenceView, "description": "Human references imported"},
            202: {"model": AdminRunView, "description": "Automatic reference generation queued"},
        },
        openapi_extra=json_body_schema(ReferenceRequest),
    )
    def create_references(
        identity: Identity,
        intake: ReferenceBody,
        http_request: Request,
        response: Response,
        idempotency_key: Key,
    ) -> AdminRunView | ReferenceView:
        request = intake.root
        fingerprint = RequestFingerprint.for_profile_request(request)
        if isinstance(request, AutomaticReferenceRequest):
            record = service.generate_references(
                identity,
                ReferenceGenerationSpec(
                    dataset_id=request.dataset_id,
                    reference_set_id=f"reference-{uuid4().hex}",
                    partition=request.partition,
                    analysis=request.analysis,
                    analysis_profile_id=request.analysis_profile_id,
                ),
                idempotency_key=idempotency_key,
                launch_source=submission_source(http_request, identity),
                request_sha256=fingerprint,
            )
            response.status_code = 202
            response.headers["Location"] = f"/api/v1/admin-runs/{record.run_id}"
            return admin_run_view(record)
        reference_id = (
            "reference-"
            + hashlib.sha256(
                json_bytes({"owner_id": identity.owner_id, "request": fingerprint.sha256})
            ).hexdigest()[:40]
        )
        references = service.import_references(
            identity,
            ReferenceImportSpec(
                **request.model_dump(exclude={"mode"}), reference_set_id=reference_id
            ),
            idempotency_key=idempotency_key,
            request_sha256=fingerprint,
        )
        response.headers["Location"] = (
            f"/api/v1/reference-sets/{references.references.reference_set_id}"
        )
        return reference_view(references)

    @app.get("/api/v1/reference-sets")
    def list_references(
        identity: Identity,
        limit: Limit = 100,
        offset: Offset = 0,
        dataset_id: RegistryIdentifier | None = None,
    ) -> ReferencePage:
        return ReferencePage(
            items=tuple(
                reference_view(item)
                for item in service.iter_reference_sets(
                    identity, dataset_id=dataset_id, limit=limit, offset=offset
                )
            ),
            limit=limit,
            offset=offset,
        )

    @app.get("/api/v1/catalog/reference-sets")
    @app.get("/api/v1/reference-sets/{reference_set_id}")
    def get_references(reference_set_id: RegistryIdentifier, identity: Identity) -> ReferenceView:
        return reference_view(service.get_reference_set(identity, reference_set_id))

    @app.get("/api/v1/catalog/reference-sets/manifest")
    @app.get("/api/v1/reference-sets/{reference_set_id}/manifest")
    def reference_manifest(
        reference_set_id: RegistryIdentifier, identity: Identity
    ) -> ReferenceSet:
        return service.get_reference_set(identity, reference_set_id).references

    @app.get("/api/v1/catalog/reference-sets/annotations")
    @app.get("/api/v1/reference-sets/{reference_set_id}/annotations")
    def reference_annotations(
        reference_set_id: RegistryIdentifier,
        identity: Identity,
        limit: Annotated[int | None, Query(ge=1, le=100)] = None,
        offset: Offset = 0,
    ) -> tuple[DirectionAnnotations, ...]:
        return service.get_reference_annotations(
            identity, reference_set_id, limit=limit, offset=offset
        )

    @app.post(
        "/api/v1/training-runs", status_code=202, openapi_extra=json_body_schema(TrainingRunRequest)
    )
    def train(
        identity: Identity,
        intake: TrainingBody,
        http_request: Request,
        response: Response,
        idempotency_key: Key,
    ) -> AdminRunView:
        resolved, fingerprint = intake.resolve()
        record = service.submit_training(
            identity,
            resolved.new_candidate(),
            idempotency_key=idempotency_key,
            request_sha256=fingerprint,
            display_name=intake.display_name,
            launch_source=submission_source(
                http_request, identity, command="regimex submit-training"
            ),
        )
        response.headers["Location"] = f"/api/v1/training-runs/{record.run_id}"
        return admin_run_view(record)

    @app.put(
        "/api/v1/training-groups/{group_id}",
        status_code=202,
        openapi_extra=json_body_schema(TrainingGroupRequest),
    )
    def submit_group(
        identity: Identity,
        group_id: UUID,
        intake: GroupBody,
        http_request: Request,
        response: Response,
    ) -> TrainingGroupView:
        runs = tuple(
            PlannedTrainingRun(spec=run.resolve()[0].new_candidate(), display_name=run.display_name)
            for run in intake.runs
        )
        records = service.submit_training_group(
            identity,
            group_id,
            runs,
            launch_source=submission_source(
                http_request, identity, command="regimex submit-training"
            ),
        )
        response.headers["Location"] = f"/api/v1/training-groups/{group_id}"
        return TrainingGroupView(group_id=group_id, items=tuple(map(admin_run_view, records)))

    @app.get("/api/v1/training-groups/{group_id}")
    def get_group(identity: Identity, group_id: UUID) -> TrainingGroupView:
        records = service.get_training_group(identity, group_id)
        return TrainingGroupView(group_id=group_id, items=tuple(map(admin_run_view, records)))

    @app.post("/api/v1/training-estimates", openapi_extra=json_body_schema(TrainingEstimateRequest))
    def estimate_training(identity: Identity, intake: EstimateBody) -> TrainingEstimates:
        requests = tuple(run.resolve()[0].new_candidate() for run in intake.runs)
        return service.estimate_training(identity, requests)

    @app.post(
        "/api/v1/evaluations", status_code=202, openapi_extra=json_body_schema(EvaluationRequest)
    )
    def evaluate(
        identity: Identity,
        intake: EvaluationBody,
        http_request: Request,
        response: Response,
        idempotency_key: Key,
    ) -> AdminRunView:
        record = service.submit_evaluation(
            identity,
            EvaluationSpec(**intake.model_dump()),
            idempotency_key=idempotency_key,
            launch_source=submission_source(http_request, identity),
        )
        response.headers["Location"] = f"/api/v1/evaluations/{record.run_id}"
        return admin_run_view(record)

    @app.post(
        "/api/v1/models/publish",
        status_code=202,
        openapi_extra=json_body_schema(PublicationRequest),
    )
    def publish(
        model_version_id: ImmutableModelVersion,
        identity: Identity,
        intake: PublicationBody,
        http_request: Request,
        response: Response,
        idempotency_key: Key,
    ) -> AdminRunView:
        spec = PublicationSpec(model_version_id=model_version_id, **intake.model_dump())
        record = service.submit_publication(
            identity,
            spec,
            idempotency_key=idempotency_key,
            launch_source=submission_source(http_request, identity),
        )
        response.headers["Location"] = f"/api/v1/admin-runs/{record.run_id}"
        return admin_run_view(record)

    @app.get("/api/v1/admin-runs/{run_id}")
    def get_run(run_id: UUID, identity: Identity) -> AdminRunView:
        return admin_run_view(service.get_run(identity, run_id))

    def checked_run(identity: Principal, run_id: UUID, kind: AdminKind) -> AdminRunView:
        record = service.get_run(identity, run_id)
        if record.operation.kind != kind:
            raise NotFound()
        return admin_run_view(record)

    @app.patch(
        "/api/v1/training-runs/archive",
        status_code=204,
        openapi_extra=json_body_schema(TrainingArchiveUpdate),
    )
    def set_training_archive(identity: Identity, edit: ArchiveBody) -> Response:
        service.set_training_archive(identity, edit.run_ids, archived=edit.archived)
        return Response(status_code=204)

    @app.get("/api/v1/training-runs/{run_id}")
    def get_training(run_id: UUID, identity: Identity) -> AdminRunView:
        return checked_run(identity, run_id, "training")

    @app.patch(
        "/api/v1/training-runs/{run_id}/name", openapi_extra=json_body_schema(DisplayNameUpdate)
    )
    def rename_training_run(run_id: UUID, identity: Identity, edit: NameBody) -> TrainingRunName:
        return service.rename_training_run(identity, run_id, edit)

    def completed_metrics(
        identity: Principal, run_id: UUID
    ) -> tuple[TrainingMetrics, RepeatSummary | None]:
        metrics = service.training_metrics(identity, run_id)
        summary = repeat_summary(metrics, read_run=lambda: service.get_run(identity, run_id))
        return metrics, summary

    @app.get("/api/v1/training-runs/{run_id}/metrics")
    def training_metrics(run_id: UUID, identity: Identity) -> TrainingMetricsView:
        metrics, summary = completed_metrics(identity, run_id)
        # Share the already verified history without copying thousands of records.
        return TrainingMetricsView.model_construct(**dict(metrics), repeat_summary=summary)

    @app.get("/api/v1/training-runs/{run_id}/validation-score")
    def training_validation_score(run_id: UUID, identity: Identity) -> TrainingValidationScore:
        metrics, summary = completed_metrics(identity, run_id)
        return TrainingValidationScore(
            selection_protocol=metrics.selection_protocol,
            model_version_id=metrics.model_version_id,
            validation_segment_macro_f1=metrics.validation_segment_macro_f1,
            repeat_summary=summary,
        )

    @app.get("/api/v1/training-runs/{run_id}/validation-comparison")
    def validation_comparison(
        run_id: UUID, other_run_id: UUID, identity: Identity
    ) -> PairedValidationScore:
        return service.compare_training_validation(identity, run_id, other_run_id)

    @app.post("/api/v1/training-runs/{run_id}/weights/deletion-preview")
    def preview_weight_deletion(run_id: UUID, identity: Identity) -> DeletionPreview:
        return service.preview_weight_deletion(identity, run_id)

    @app.get("/api/v1/training-runs/{run_id}/attempts")
    def training_attempts(run_id: UUID, identity: Identity) -> tuple[TrainingAttempt, ...]:
        return service.training_attempts(identity, run_id)

    @app.get("/api/v1/training-runs/{run_id}/progress")
    def training_progress(
        run_id: UUID,
        identity: Identity,
        attempt: Annotated[int | None, Query(ge=0, le=10)] = None,
        after: Annotated[int, Query(ge=0, le=MAX_PROGRESS_POINTS)] = 0,
    ) -> TrainingProgress:
        return service.training_progress(identity, run_id, attempt=attempt, after=after)

    @app.get("/api/v1/training-runs/{run_id}/actions")
    def training_actions(
        run_id: UUID,
        identity: Identity,
        include_final: bool = False,
        limit: Limit = 100,
        offset: Offset = 0,
    ) -> AdminRunPage:
        records = service.training_actions(
            identity, run_id, include_final=include_final, limit=limit, offset=offset
        )
        return AdminRunPage(
            items=tuple(admin_run_view(item, include_final=include_final) for item in records),
            limit=limit,
            offset=offset,
        )

    @app.get("/api/v1/evaluations/{run_id}")
    def get_evaluation(run_id: UUID, identity: Identity) -> AdminRunView:
        return checked_run(identity, run_id, "evaluation")

    @app.get("/api/v1/evaluations/{run_id}/result")
    def evaluation_report(run_id: UUID, identity: Identity) -> dict[str, JsonValue]:
        return service.read_evaluation_report(identity, run_id)

    @app.get("/api/v1/training-runs")
    def list_training(
        identity: Identity,
        archive: TrainingArchiveFilter = "all",
        q: Search = "",
        limit: Limit = 100,
        offset: Offset = 0,
    ) -> AdminRunPage:
        runs = service.list_runs(
            identity, kind="training", archive=archive, q=q, limit=limit, offset=offset
        )
        return AdminRunPage(
            items=tuple(admin_run_view(item) for item in runs),
            limit=limit,
            offset=offset,
        )

    @app.get("/api/v1/evaluations")
    def list_evaluations(
        identity: Identity, limit: Limit = 100, offset: Offset = 0
    ) -> AdminRunPage:
        return AdminRunPage(
            items=tuple(
                admin_run_view(item)
                for item in service.list_runs(
                    identity, kind="evaluation", limit=limit, offset=offset
                )
            ),
            limit=limit,
            offset=offset,
        )

    @app.get("/api/v1/metrics")
    def metrics(
        identity: Identity, model_version_id: RegistryIdentifier = "active"
    ) -> dict[str, JsonValue]:
        return service.get_metrics(identity, model_version_id)
