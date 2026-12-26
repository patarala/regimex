"""Shared HTTP representation and submission channel for asynchronous operations."""

from typing import Annotated, Literal, Self
from uuid import UUID

from fastapi import Header, Request
from pydantic import AwareDatetime

from regimex.contracts import Identifier, StrictModel
from regimex.operations import (
    LaunchSource,
    Operation,
    OperationFailure,
    OperationKind,
    OperationState,
    ResolvedModel,
)
from regimex.service_contracts import Principal

IdempotencyKey = Annotated[Identifier, Header(alias="Idempotency-Key")]


class OperationView(StrictModel):
    operation_id: UUID
    kind: OperationKind
    launch_source: LaunchSource | None = None
    resource_id: str
    state: OperationState
    stage: str
    attempt: int
    max_attempts: int
    model: ResolvedModel | None
    created_at: AwareDatetime
    updated_at: AwareDatetime
    heartbeat_at: AwareDatetime | None
    failure: OperationFailure | None
    polling_url: str

    @classmethod
    def from_operation(cls, operation: Operation, *, prefix: str = "/api/v1") -> Self:
        # Fencing tokens and request/idempotency material remain internal to workers.
        return cls(
            operation_id=operation.operation_id,
            kind=operation.kind,
            resource_id=operation.resource_id,
            state=operation.state,
            stage=operation.stage,
            attempt=operation.attempt,
            max_attempts=operation.max_attempts,
            model=operation.model,
            created_at=operation.created_at,
            updated_at=operation.updated_at,
            heartbeat_at=operation.heartbeat_at,
            failure=operation.failure,
            polling_url=f"{prefix}/jobs/{operation.operation_id}",
            launch_source=operation.launch_source,
        )


def submission_source(
    request: Request,
    identity: Principal,
    *,
    command: Literal["regimex analyze", "regimex submit-training"] | None = None,
) -> LaunchSource:
    """Label an authenticated submission. The optional client marker grants no permissions."""
    if identity.role == "integration":
        return LaunchSource(channel="integration")
    if "authorization" not in request.headers:
        return LaunchSource(channel="web")
    if command and request.headers.getlist("x-regimex-command") == [
        command.removeprefix("regimex ")
    ]:
        return LaunchSource(channel="cli", command=command)
    return LaunchSource(channel="api")
