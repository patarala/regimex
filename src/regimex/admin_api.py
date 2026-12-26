"""Prepare training data, fit, evaluate and publish models."""

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Literal, Self
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from pydantic import Field, JsonValue, ValidationError, field_validator

from regimex import __version__
from regimex.admin_contracts import (
    MAX_ARCHIVE_SELECTION,
    MAX_PROGRESS_POINTS,
    AdminKind,
    EvaluationSpec,
    ImmutableModelVersion,
    PlannedTrainingRun,
    PublicationRequest,
    PublicationSpec,
    RequestFingerprint,
    TrainingArchiveFilter,
    TrainingAttempt,
    TrainingMetrics,
    TrainingProgress,
    TrainingRunName,
    TrainingSpec,
)
from regimex.api_operations import IdempotencyKey, submission_source
from regimex.api_pagination import Limit, Offset, Search
from regimex.api_runs import AdminRunView, admin_run_view
from regimex.application.training_estimates import TrainingEstimates
from regimex.application.training_metrics import RepeatSummary, repeat_summary
from regimex.contracts import Identifier, StrictModel
from regimex.deletion_contracts import DeletionPreview
from regimex.directions import DEFAULT_ANALYSIS_PROFILE
from regimex.history_contracts import DisplayName, DisplayNameUpdate
from regimex.http_json import JSONBody, json_body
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
    resolve_training_policy,
)
from regimex.paired_scores import PairedValidationScore
from regimex.preparation import (
    PreparationPage,
    PreparationRequest,
    PreparationRetry,
    PreparationView,
)
from regimex.service_contracts import NotFound, Principal, RegistryIdentifier
from regimex.training_groups import MAX_TRAINING_GROUP_SIZE

if TYPE_CHECKING:
    from regimex.application.admin_service import AdminService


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


def install_admin_routes(
    app: FastAPI, service: AdminService, *, authenticate: Callable[..., Principal]
) -> None:
    Identity = Annotated[Principal, Depends(authenticate)]
    TrainingBody = Annotated[
        TrainingRunRequest,
        Depends(JSONBody(TrainingRunRequest, _validate_training_request)),
    ]
    GroupBody = Annotated[TrainingGroupRequest, Depends(json_body(TrainingGroupRequest))]
    EstimateBody = Annotated[TrainingEstimateRequest, Depends(json_body(TrainingEstimateRequest))]
    NameBody = Annotated[DisplayNameUpdate, Depends(json_body(DisplayNameUpdate))]
    ArchiveBody = Annotated[TrainingArchiveUpdate, Depends(json_body(TrainingArchiveUpdate))]
    EvaluationBody = Annotated[EvaluationRequest, Depends(json_body(EvaluationRequest))]
    PublicationBody = Annotated[PublicationRequest, Depends(json_body(PublicationRequest))]
    PreparationBody = Annotated[PreparationRequest, Depends(json_body(PreparationRequest))]
    RetryBody = Annotated[PreparationRetry, Depends(json_body(PreparationRetry))]

    @app.put("/api/v1/training-preparations/{preparation_id}", status_code=202)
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

    @app.post("/api/v1/training-preparations/{preparation_id}/retry")
    def retry_preparation(
        preparation_id: UUID, identity: Identity, retry: RetryBody
    ) -> PreparationView:
        return service.retry_preparation(identity, preparation_id, retry.operation_id)

    @app.post("/api/v1/training-runs", status_code=202)
    def train(
        identity: Identity,
        intake: TrainingBody,
        http_request: Request,
        response: Response,
        idempotency_key: IdempotencyKey,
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

    @app.put("/api/v1/training-groups/{group_id}", status_code=202)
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

    @app.post("/api/v1/training-estimates")
    def estimate_training(identity: Identity, intake: EstimateBody) -> TrainingEstimates:
        requests = tuple(run.resolve()[0].new_candidate() for run in intake.runs)
        return service.estimate_training(identity, requests)

    @app.post("/api/v1/evaluations", status_code=202)
    def evaluate(
        identity: Identity,
        intake: EvaluationBody,
        http_request: Request,
        response: Response,
        idempotency_key: IdempotencyKey,
    ) -> AdminRunView:
        record = service.submit_evaluation(
            identity,
            EvaluationSpec(**intake.model_dump()),
            idempotency_key=idempotency_key,
            launch_source=submission_source(http_request, identity),
        )
        response.headers["Location"] = f"/api/v1/evaluations/{record.run_id}"
        return admin_run_view(record)

    @app.post("/api/v1/models/publish", status_code=202)
    def publish(
        model_version_id: ImmutableModelVersion,
        identity: Identity,
        intake: PublicationBody,
        http_request: Request,
        response: Response,
        idempotency_key: IdempotencyKey,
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

    @app.patch("/api/v1/training-runs/archive", status_code=204)
    def set_training_archive(identity: Identity, edit: ArchiveBody) -> Response:
        service.set_training_archive(identity, edit.run_ids, archived=edit.archived)
        return Response(status_code=204)

    @app.get("/api/v1/training-runs/{run_id}")
    def get_training(run_id: UUID, identity: Identity) -> AdminRunView:
        return checked_run(identity, run_id, "training")

    @app.patch("/api/v1/training-runs/{run_id}/name")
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
