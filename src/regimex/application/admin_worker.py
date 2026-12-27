"""Supervise one administrative attempt from claim through the fenced result commit."""

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from pydantic import JsonValue

from regimex.admin_contracts import AdminRunRecord, ImportedTrainingSpec, TrainingSpec
from regimex.application.admin_results import AdminResultCommitter
from regimex.application.admin_staging import materialize_inputs, plan_inputs
from regimex.application.attempt_supervision import AttemptSupervisor, infrastructure_failure
from regimex.application.model_storage import validate_registered_model
from regimex.application.training_checkpoint import CheckpointRelay
from regimex.application.training_progress import relay_training_progress
from regimex.computation_worker import (
    ChildLimits,
    ComputationFailure,
    resource_failure,
    supervise_child,
)
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.operations import Operation, OperationFailure, ResolvedModel
from regimex.resource_limits import require_thread_budget
from regimex.service_contracts import (
    CapacityExceeded,
    Conflict,
    Principal,
    ServiceError,
    StaleAttempt,
)
from regimex.training_recovery import MAX_CHECKPOINT_BYTES

if TYPE_CHECKING:
    from regimex.application.admin_service import AdminService


def run_admin(service: AdminService, operation_id: UUID) -> AdminRunRecord | None:
    jobs = service.analysis_service.repository
    operation = jobs.claim_operation(operation_id, queue="admin")
    if operation is None:
        return None
    token = operation.attempt_token
    assert token is not None
    try:
        with (
            AttemptSupervisor(
                partial(jobs.heartbeat_operation, operation_id, token),
                heartbeat_seconds=service.settings.heartbeat_seconds,
                time_budget_seconds=service.settings.admin_time_budget_seconds,
            ) as heartbeat,
            tempfile.TemporaryDirectory(
                prefix=f"admin-{operation_id}-", dir=service.analysis_service.work_root
            ) as temporary,
        ):
            return _execute(service, operation, Path(temporary), heartbeat)
    except StaleAttempt:
        pass
    except Exception as exc:
        with suppress(StaleAttempt):
            jobs.fail_operation(operation_id, token, _attempt_failure(exc))
    return service.repository.get_run_internal(operation_id)


def _execute(
    service: AdminService, operation: Operation, root: Path, heartbeat: AttemptSupervisor
) -> AdminRunRecord:
    run = service.repository.get_run_internal(operation.operation_id)
    spec = run.spec
    if isinstance(spec, ImportedTrainingSpec):
        raise Conflict("An imported training result cannot be executed by a worker.")
    principal = Principal(owner_id=operation.owner_id, role="admin", token_id=UUID(int=0))
    memory = service.settings.admin_memory_budget_bytes
    threads = 1
    initial_threads = None
    checkpoint_limit = 0
    if isinstance(spec, TrainingSpec):
        runtime = spec.training_runtime
        heartbeat.limit_time_budget(runtime.time_budget_seconds)
        descriptor = service.training_descriptor(spec)
        if descriptor.trains_by_epoch:
            checkpoint_limit = MAX_CHECKPOINT_BYTES
        memory = runtime.memory_budget_bytes
        initial_threads = runtime.threads
        threads = max(runtime.threads, spec.inference_runtime.threads)
        require_thread_budget(threads)

    inputs = plan_inputs(service, principal, spec, root, heartbeat.poll)
    if inputs.model is not None:
        if operation.model != ResolvedModel.from_record(inputs.model):
            raise ObjectIntegrityError("The administrative job's pinned model changed.")
        validate_registered_model(inputs.model)
        threads = inputs.model.inference_runtime.threads
    if not isinstance(spec, TrainingSpec):
        require_thread_budget(threads)

    payload: dict[str, JsonValue] = {
        "spec": spec.model_dump(mode="json"),
        "run_id": str(run.run_id),
        "owner_id": principal.owner_id,
        "inputs": inputs.context,
    }
    if isinstance(spec, TrainingSpec) and spec.measure_warm_inference:
        payload["training_deadline"] = heartbeat.deadline
    if checkpoint_limit:
        payload["recovery_bytes"] = checkpoint_limit

    remaining = materialize_inputs(service, inputs, payload, root, heartbeat.poll)
    heartbeat.check("administrative-computation")
    # Keep half of the remaining scratch space for results. The resume file,
    # live checkpoint and atomic replacement can all exist at the same time.
    if checkpoint_limit:
        checkpoint_limit = min(checkpoint_limit, remaining // 6)
        payload["recovery_bytes"] = checkpoint_limit

    with _progress(service, operation, root, checkpoint_limit, heartbeat):
        result = supervise_child(
            payload,
            root,
            limits=ChildLimits(
                heartbeat.remaining_seconds,
                memory,
                service.settings.admin_scratch_budget_bytes,
                threads,
                initial_threads=initial_threads,
            ),
            heartbeat=heartbeat.poll,
        )
        heartbeat.check("committing")
        return AdminResultCommitter(
            analysis_service=service.analysis_service,
            repository=service.repository,
            run=run,
            principal=principal,
            root=root,
            input_files=inputs.copies,
            heartbeat=heartbeat.poll,
        ).commit(result)


@contextmanager
def _progress(
    service: AdminService,
    operation: Operation,
    root: Path,
    checkpoint_limit: int,
    heartbeat: AttemptSupervisor,
) -> Iterator[None]:
    if operation.kind != "training":
        yield
        return
    run_id, token = operation.operation_id, operation.attempt_token
    assert token is not None
    checkpoint = None
    if checkpoint_limit:
        checkpoints = service.repository.checkpoints
        relay = CheckpointRelay(root, partial(checkpoints.save, run_id, token))
        if operation.attempt > 1:
            saved = checkpoints.load(run_id, token)
            if saved and len(saved) <= checkpoint_limit:
                relay.stage(saved)
            del saved
            heartbeat.poll()
        checkpoint = relay.flush

    with relay_training_progress(
        root,
        run_id,
        partial(service.repository.append_training_progress, run_id, token),
        checkpoint=checkpoint,
    ):
        yield


def _attempt_failure(error: Exception) -> OperationFailure:
    if isinstance(error, ComputationFailure):
        return error.failure
    if isinstance(error, CapacityExceeded):
        return OperationFailure(code="capacity_limit", message=error.message[:1024])
    if (failure := resource_failure(error)) is not None:
        return failure
    if isinstance(error, ObjectIntegrityError):
        return OperationFailure(
            code="incompatible_artifact",
            message="A stored object failed integrity verification.",
        )
    if isinstance(error, ServiceError):
        return OperationFailure(
            code="unsupported_configuration"
            if error.code in {"unsupported_configuration", "forbidden"}
            else "invalid_data",
            message=error.message[:1024],
        )
    if isinstance(error, ValueError):
        return OperationFailure(
            code="invalid_data", message="Administrative data or artifact validation failed."
        )
    return infrastructure_failure(
        error, "The administrative worker could not complete its attempt."
    )
