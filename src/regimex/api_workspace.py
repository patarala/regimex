"""Public views for analysis pages, the workspace and delegated API routes."""

from typing import Literal
from uuid import UUID

from fastapi import Request, Response
from pydantic import AwareDatetime

from regimex.api_operations import OperationView
from regimex.contracts import Identifier, StrictModel
from regimex.deletion_api import DeletionPage
from regimex.history_contracts import (
    ExperimentMetadata,
    ExperimentSummary,
    WorkspaceLimits,
    WorkspaceSummary,
)
from regimex.model_registry import canonical_architecture_id
from regimex.operations import Sha256
from regimex.service_contracts import AnalysisSummary, ModelRecord, SnapshotRecord
from regimex.storage_contracts import StorageUsage


class SnapshotView(StrictModel):
    snapshot_id: UUID
    source_id: str
    run_id: str
    source_snapshot_id: str
    content_sha256: str
    created_at: AwareDatetime
    export_url: str


class AnalysisView(StrictModel):
    analysis_id: UUID
    snapshot_id: UUID
    snapshot_sha256: Sha256
    source_id: Identifier
    run_id: Identifier
    source_snapshot_id: Identifier
    instrument_ids: tuple[Identifier, ...] = ()
    step_count: int | None = None
    job: OperationView
    result_url: str
    result_available: bool
    report_url: str
    report_available: bool = False
    polling_url: str


class AnalysisIntakeView(StrictModel):
    snapshot: SnapshotView
    analysis: AnalysisView


class AnalysisPage(StrictModel):
    items: tuple[AnalysisView, ...]
    limit: int
    offset: int


class ExperimentView(ExperimentMetadata):
    latest_analysis: AnalysisView | None


class ExperimentPage(StrictModel):
    items: tuple[ExperimentView, ...]
    limit: int
    offset: int


class ModelView(StrictModel):
    model_version_id: str
    architecture_id: str
    bundle_sha256: str
    inference_policy_sha256: str
    quality_status: Literal["validation_only"]
    created_at: AwareDatetime


class ModelPage(StrictModel):
    items: tuple[ModelView, ...]
    limit: int
    offset: int
    active_model_version_id: str | None = None


class WorkspaceView(StrictModel):
    experiments: ExperimentPage
    models: ModelPage
    storage: StorageUsage
    deletions: DeletionPage


def snapshot_view(record: SnapshotRecord, *, prefix: str = "/api/v1") -> SnapshotView:
    return SnapshotView(
        snapshot_id=record.snapshot_id,
        source_id=record.source_id,
        run_id=record.run_id,
        source_snapshot_id=record.source_snapshot_id,
        content_sha256=record.content_sha256,
        created_at=record.created_at,
        export_url=f"{prefix}/snapshots/{record.snapshot_id}/export",
    )


def analysis_view(record: AnalysisSummary, *, prefix: str = "/api/v1") -> AnalysisView:
    return AnalysisView(
        analysis_id=record.analysis_id,
        snapshot_id=record.snapshot_id,
        snapshot_sha256=record.snapshot_sha256,
        source_id=record.source_id,
        run_id=record.run_id,
        source_snapshot_id=record.source_snapshot_id,
        instrument_ids=record.instrument_ids,
        step_count=record.step_count,
        job=OperationView.from_operation(record.operation, prefix=prefix),
        result_url=f"{prefix}/analyses/{record.analysis_id}/result",
        result_available=record.result_available,
        report_url=f"{prefix}/analyses/{record.analysis_id}/report",
        report_available=record.report_available,
        polling_url=f"{prefix}/analyses/{record.analysis_id}",
    )


def accepted_analysis(
    request: Request, response: Response, record: AnalysisSummary, *, prefix: str
) -> AnalysisView:
    view = analysis_view(record, prefix=prefix)
    request.state.operation_id = record.operation.operation_id
    response.headers["Location"] = view.polling_url
    return view


def experiment_view(item: ExperimentSummary, *, prefix: str) -> ExperimentView:
    return ExperimentView.model_validate(
        {
            **item.model_dump(exclude={"latest_analysis"}),
            "latest_analysis": (
                analysis_view(item.latest_analysis, prefix=prefix) if item.latest_analysis else None
            ),
        }
    )


def model_view(record: ModelRecord) -> ModelView:
    return ModelView(
        model_version_id=record.model_version_id,
        architecture_id=canonical_architecture_id(record.architecture_id),
        bundle_sha256=record.bundle_sha256,
        inference_policy_sha256=record.inference_policy_sha256,
        quality_status=record.quality_status,
        created_at=record.created_at,
    )


def workspace_view(
    summary: WorkspaceSummary, limits: WorkspaceLimits, *, prefix: str
) -> WorkspaceView:
    return WorkspaceView(
        experiments=ExperimentPage(
            items=tuple(experiment_view(item, prefix=prefix) for item in summary.experiments),
            limit=limits.experiments,
            offset=0,
        ),
        models=ModelPage(
            items=tuple(model_view(item) for item in summary.models),
            active_model_version_id=summary.active_model_version_id,
            limit=limits.models,
            offset=0,
        ),
        storage=summary.storage,
        deletions=DeletionPage(items=summary.deletions, limit=limits.deletions, offset=0),
    )
