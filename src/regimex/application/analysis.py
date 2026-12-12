"""Scientific inference in a dedicated worker, without reference-label access."""

import hashlib
import logging
import os
import stat
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Self
from uuid import UUID

import psycopg
from pydantic import Field, JsonValue, model_validator

from regimex.application.attempt_supervision import AttemptSupervisor
from regimex.application.model_cache import CachedBundleIntegrityError, pinned_bundle
from regimex.application.service import AnalysisService
from regimex.computation_worker import (
    ChildLimits,
    ComputationFailure,
    resource_failure,
    supervise_child,
)
from regimex.contracts import MAX_INPUT_BYTES, StrictModel
from regimex.data_catalog import analysis_profile_hash
from regimex.infrastructure.computed_result import ComputedResultDocument
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.model_bundles import MAX_BUNDLE_MANIFEST_BYTES, ModelBundle, verify_bundle_manifest
from regimex.model_registry import RegistryError, canonical_architecture_id
from regimex.operations import Operation, OperationFailure, Sha256
from regimex.report_contracts import MAX_REPORT_BYTES, AnalysisReportRecord
from regimex.resource_limits import require_thread_budget
from regimex.service_contracts import ModelRecord, StaleAttempt
from regimex.storage import json_bytes, open_binary_input

if TYPE_CHECKING:
    from regimex.analysis_process import AnalysisProcess
    from regimex.model_contracts import LoadedPredictor


def load_registered_predictor(
    service: AnalysisService, model: ModelRecord, *, worker_id: str
) -> tuple[LoadedPredictor, ModelBundle]:
    """Materialize committed objects privately and let the backend validate its codec."""
    _validate_registered_model(model)
    from regimex.application.analysis_computation import restore_predictor

    with pinned_bundle(service, model) as bundle:
        return restore_predictor(bundle, model, service.registry, worker_id=worker_id)


def _validate_registered_model(model: ModelRecord) -> None:
    if (
        model.manifest.sha256 != model.bundle_sha256
        or model.manifest.size_bytes > MAX_BUNDLE_MANIFEST_BYTES
        or sum(info.size_bytes for info in model.members.values()) + model.manifest.size_bytes
        > model.inference_runtime.model_cache_budget_bytes
        or hashlib.sha256(json_bytes(model.inference_runtime.model_dump(mode="json"))).hexdigest()
        != model.inference_policy_sha256
    ):
        raise ObjectIntegrityError("registered model digest, policy or resource budget differs")


class _ComputedFiles(StrictModel):
    result_sha256: Sha256
    report_sha256: Sha256
    plotly_version: Annotated[str, Field(min_length=1, max_length=128)]
    predictor_reused: bool = False
    model_load_ms: Annotated[float, Field(ge=0)]
    prediction_ms: Annotated[float, Field(ge=0)]
    backend_predict_ms: Annotated[float, Field(ge=0)]
    report_ms: Annotated[float, Field(ge=0)]

    @model_validator(mode="after")
    def consistent_timings(self) -> Self:
        if self.backend_predict_ms > self.prediction_ms:
            raise ValueError("Backend prediction time exceeds the full prediction stage.")
        return self


def _read_output(path: Path, limit: int, expected_sha256: str) -> bytes:
    with open_binary_input(path) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ObjectIntegrityError("computed output is not a bounded regular file")
        data = stream.read(info.st_size + 1)
    if len(data) != info.st_size or hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ObjectIntegrityError("computed output differs from its manifest")
    return data


def _verify_report(path: Path, expected_sha256: str, checkpoint: Callable[[], None]) -> None:
    checksum = hashlib.sha256()
    size = 0
    with open_binary_input(path) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_REPORT_BYTES:
            raise ObjectIntegrityError("computed report is not a bounded regular file")
        while True:
            checkpoint()
            chunk = stream.read(min(1024 * 1024, MAX_REPORT_BYTES - size + 1))
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_REPORT_BYTES:
                raise ObjectIntegrityError("computed report exceeds its size limit")
            checksum.update(chunk)
    if checksum.hexdigest() != expected_sha256:
        raise ObjectIntegrityError("computed report differs from its manifest")


def run_analysis(
    service: AnalysisService,
    operation_id: UUID,
    *,
    worker_id: str,
    process: AnalysisProcess | None = None,
) -> Operation | None:
    operation = service.repository.claim_operation(operation_id, queue="analysis")
    if operation is None:
        return None
    assert operation.attempt_token is not None
    token = operation.attempt_token
    try:
        with AttemptSupervisor(
            lambda stage: service.repository.heartbeat_operation(operation_id, token, stage),
            heartbeat_seconds=service.heartbeat_seconds,
            time_budget_seconds=service.time_budget_seconds,
        ) as heartbeat:
            analysis, snapshot, model = service.repository.analysis_inputs(operation_id)
            if analysis.operation.attempt_token != token:
                raise StaleAttempt()
            if (
                operation.owner_id != snapshot.owner_id
                or operation.model is None
                or operation.model != analysis.operation.model
            ):
                raise ValueError("operation snapshot ownership or model resolution differs")
            if snapshot.object.size_bytes > service.scratch_budget_bytes:
                raise ComputationFailure(
                    OperationFailure(
                        code="capacity_limit",
                        message="The snapshot exceeds the worker's scratch budget.",
                    )
                )
            if (
                operation.model.model_version_id,
                operation.model.bundle_sha256,
                operation.model.inference_policy_sha256,
            ) != (model.model_version_id, model.bundle_sha256, model.inference_policy_sha256):
                raise ObjectIntegrityError("operation immutable model differs from its registry")
            require_thread_budget(model.inference_runtime.threads)
            with (
                tempfile.TemporaryDirectory(
                    prefix=f"analysis-{operation_id}-", dir=service.work_root
                ) as temporary,
                ExitStack() as bundle_pin,
            ):
                root = Path(temporary)
                export = service._materialize_snapshot(
                    snapshot, root / "export.json", checkpoint=heartbeat.poll
                )
                _validate_registered_model(model)
                descriptor = service.registry.get(model.architecture_id)
                if descriptor.backend_factory is None or descriptor.worker_probe is None:
                    raise RegistryError("the configured backend is unavailable on this worker")
                bundle = bundle_pin.enter_context(
                    pinned_bundle(service, model, heartbeat=heartbeat.poll)
                )
                heartbeat.check("predicting")
                payload: dict[str, JsonValue] = {
                    "snapshot": snapshot.model_dump(mode="json"),
                    "analysis": analysis.model_dump(mode="json"),
                    "model": model.model_dump(mode="json"),
                    "bundle_path": str(bundle.resolve()),
                    "worker_id": worker_id,
                    "descriptor": descriptor.model_dump(mode="json"),
                    "parameter_schema": descriptor.parameters_model.model_json_schema(),
                }
                result_path = root / "analysis-result.json"
                rendering = False

                def poll_child() -> None:
                    nonlocal rendering
                    if not rendering and result_path.exists():
                        heartbeat.check("rendering")
                        rendering = True
                    else:
                        heartbeat.poll()

                remaining = heartbeat.remaining_seconds
                child_started = time.perf_counter_ns()
                limits = ChildLimits(
                    remaining,
                    service.memory_budget_bytes,
                    service.scratch_budget_bytes,
                    model.inference_runtime.threads,
                )
                if process is not None and descriptor.backend_factory.startswith(
                    "regimex.backends."
                ):
                    computed = process.run(
                        payload,
                        root,
                        bundle_sha256=model.bundle_sha256,
                        policy_sha256=model.inference_policy_sha256,
                        limits=limits,
                        heartbeat=poll_child,
                    )
                else:
                    if process is not None:
                        process.close()
                    computed = supervise_child(
                        payload, root, limits=limits, heartbeat=poll_child, task="analysis"
                    )
                child_process_ms = (time.perf_counter_ns() - child_started) / 1_000_000
                heartbeat.check("verifying")
                manifest = verify_bundle_manifest(bundle, manifest_sha256=model.bundle_sha256)
                # Only metadata is needed from here on. Release the reader before report I/O
                # and keep malformed output from triggering a full cache integrity scan.
                bundle_pin.close()
                files = _ComputedFiles.model_validate_json(json_bytes(computed))
                logging.getLogger("regimex.analysis").info(
                    "Analysis child finished",
                    extra={
                        "action": "analysis_child_finished",
                        "operation_id": str(operation_id),
                        "attempt": operation.attempt,
                        "child_process_ms": child_process_ms,
                        "predictor_reused": files.predictor_reused,
                        "model_load_ms": files.model_load_ms,
                        "prediction_ms": files.prediction_ms,
                        "backend_predict_ms": files.backend_predict_ms,
                        "report_ms": files.report_ms,
                    },
                )
                result_bytes = _read_output(result_path, MAX_INPUT_BYTES, files.result_sha256)
                from regimex.application.report import verify_result_observations

                document = ComputedResultDocument(result_bytes)
                result = document.result
                if (
                    result.analysis_id != analysis.analysis_id
                    or result.snapshot_id != snapshot.snapshot_id
                    or result.model != operation.model
                    or result.inference_runtime != model.inference_runtime
                    or canonical_architecture_id(result.architecture_id)
                    != descriptor.architecture_id
                    or result.implementation_version != descriptor.implementation_version
                ):
                    raise ObjectIntegrityError("computed result differs from the claimed analysis")
                if (
                    manifest.model_version_id != model.model_version_id
                    or manifest.architecture_id != model.architecture_id
                    or result.implementation_version != manifest.implementation_version
                    or result.decoder_version != manifest.decoder_version
                    or result.analysis_profile_id != manifest.analysis_profile
                    or analysis_profile_hash(result.analysis) != manifest.analysis_profile_sha256
                ):
                    raise ObjectIntegrityError("computed result differs from the pinned bundle")
                verify_result_observations(export, result)
                path = root / "analysis-report.html"
                _verify_report(path, files.report_sha256, heartbeat.poll)
                heartbeat.check("committing")
                report_object = service.store_owned_object(
                    operation.owner_id,
                    snapshot.source_id,
                    f"reports/{analysis.analysis_id}/{files.report_sha256}.html",
                    path,
                    expected_sha256=files.report_sha256,
                    checkpoint=heartbeat.poll,
                )
                report = AnalysisReportRecord(
                    analysis_id=analysis.analysis_id,
                    owner_id=operation.owner_id,
                    snapshot_id=snapshot.snapshot_id,
                    snapshot_sha256=snapshot.content_sha256,
                    source=export.source,
                    model=result.model,
                    result_sha256=files.result_sha256,
                    plotly_version=files.plotly_version,
                    object=report_object,
                    created_at=datetime.now(UTC),
                )
                heartbeat.check("committing")
                return service.repository.complete_analysis(
                    operation_id, token, document, report=report
                )

    except StaleAttempt:
        if process is not None:
            process.close()
        return service.repository.get_operation_internal(operation_id)
    except Exception as exc:
        if process is not None:
            process.close()
        # Error text can include paths, SQL or provider credentials. Persist only
        # stable public messages; operators can inspect the failed stage and code.
        if isinstance(exc, ComputationFailure):
            failure = exc.failure
        elif isinstance(exc, CachedBundleIntegrityError):
            failure = OperationFailure(
                code="infrastructure_failure", message=str(exc), retryable=True
            )
        elif (resource_error := resource_failure(exc)) is not None:
            failure = resource_error
        elif isinstance(exc, RegistryError):
            failure = OperationFailure(
                code="unsupported_configuration",
                message="This worker cannot load the saved model's backend.",
            )
        elif isinstance(exc, (ObjectIntegrityError, ValueError)):
            failure = OperationFailure(
                code="incompatible_artifact",
                message="The saved experiment or model failed integrity and compatibility checks.",
            )
        else:
            failure = OperationFailure(
                code="infrastructure_failure",
                message="The analysis stopped because of a service error.",
                retryable=isinstance(
                    exc,
                    (
                        OSError,
                        psycopg.OperationalError,
                        psycopg.InterfaceError,
                        psycopg.errors.SerializationFailure,
                        psycopg.errors.DeadlockDetected,
                    ),
                ),
            )
        try:
            return service.repository.fail_operation(operation_id, token, failure)
        except StaleAttempt:
            return service.repository.get_operation_internal(operation_id)
