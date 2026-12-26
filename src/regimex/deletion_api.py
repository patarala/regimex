"""Reviewed deletion of owned resources and resumable storage cleanup."""

from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING, Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Response

from regimex.api_pagination import Limit, Offset
from regimex.contracts import StrictModel
from regimex.deletion_contracts import DeletionPreview, DeletionReceipt
from regimex.http_json import json_body
from regimex.operations import Sha256
from regimex.service_contracts import Principal

if TYPE_CHECKING:
    from regimex.application.deletion import DeletionService


class DeletionConfirmation(StrictModel):
    sha256: Sha256
    archive_run: bool = False


class DeletionPage(StrictModel):
    items: tuple[DeletionReceipt, ...]
    limit: int
    offset: int


def install_deletion_routes(
    app: FastAPI, service: DeletionService, *, authenticate: Callable[..., Principal]
) -> None:
    Identity = Annotated[Principal, Depends(authenticate)]
    Confirmation = Annotated[DeletionConfirmation, Depends(json_body(DeletionConfirmation))]
    tags: list[str | Enum] = ["Resource deletion"]

    @app.post("/api/v1/analyses/{analysis_id}/deletion-preview", tags=tags)
    def preview_analysis(analysis_id: UUID, identity: Identity) -> DeletionPreview:
        return service.preview(identity, "analysis", analysis_id)

    @app.post("/api/v1/experiments/{snapshot_id}/deletion-preview", tags=tags)
    def preview_experiment(snapshot_id: UUID, identity: Identity) -> DeletionPreview:
        return service.preview(identity, "experiment", snapshot_id)

    @app.post(
        "/api/v1/deletions/{plan_id}",
        tags=tags,
        responses={202: {"model": DeletionReceipt, "description": "Cleanup pending"}},
    )
    def confirm_deletion(
        plan_id: UUID, identity: Identity, confirmation: Confirmation, response: Response
    ) -> DeletionReceipt:
        receipt = service.apply(
            identity,
            plan_id,
            expected_sha256=confirmation.sha256,
            archive_run=confirmation.archive_run,
        )
        response.status_code = 200 if receipt.state == "completed" else 202
        return receipt

    @app.get("/api/v1/deletions/{plan_id}", tags=tags)
    def deletion_receipt(plan_id: UUID, identity: Identity) -> DeletionReceipt:
        return service.receipt(identity, plan_id)

    @app.get("/api/v1/deletions", tags=tags)
    def pending_deletions(
        identity: Identity, limit: Limit = 50, offset: Offset = 0
    ) -> DeletionPage:
        return DeletionPage(
            items=service.list_pending(identity, limit=limit, offset=offset),
            limit=limit,
            offset=offset,
        )
