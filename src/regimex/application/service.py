"""Authorized service workflows without scientific imports in the HTTP process."""

import hashlib
import json
import math
import os
import stat
import tempfile
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

from pydantic import JsonValue, ValidationError

from regimex.analysis_result import AnalysisResult as AnalysisResult
from regimex.analysis_result import PredictionSequence as PredictionSequence
from regimex.application.model_storage import store_verified_bundle
from regimex.application.snapshot_upload import SnapshotUpload
from regimex.contracts import MAX_INPUT_BYTES
from regimex.diagnostic_contracts import QueueStatus
from regimex.exports import (
    ExportV2,
    SourceIdentity,
    parse_snapshot_upload,
)
from regimex.history_contracts import (
    ExperimentName,
    ExperimentNameUpdate,
    ExperimentSummary,
    WorkspaceLimits,
    WorkspaceSummary,
    validate_display_name,
)
from regimex.infrastructure.history_repository import HistoryRepository
from regimex.infrastructure.object_store import (
    ObjectCapacityError,
    ObjectInfo,
    ObjectIntegrityError,
    ObjectStore,
    materialize_object,
)
from regimex.infrastructure.resource_lifecycle import (
    owner_payload_lock,
    require_object_key,
)
from regimex.model_bundles import (
    MAX_BUNDLE_MANIFEST_BYTES,
    BundleIntegrityError,
    ModelBundle,
    verify_model_bundle,
)
from regimex.model_registry import ArchitectureInfo, ArchitectureRegistry, InferenceRuntime
from regimex.operations import LaunchSource, Operation, ResolvedModel
from regimex.report_contracts import MAX_REPORT_BYTES, AnalysisReportRecord
from regimex.service_contracts import (
    AnalysisRecord,
    CapacityExceeded,
    Conflict,
    Forbidden,
    HistoryState,
    ModelRecord,
    NotFound,
    Principal,
    ServiceError,
    SnapshotRecord,
    UnsupportedContract,
)
from regimex.storage import json_bytes, open_binary_input
from regimex.storage_contracts import StorageUsage

if TYPE_CHECKING:
    import psycopg

    from regimex.admin_contracts import ForestValidationCurve
    from regimex.analysis_process import AnalysisProcess
    from regimex.data_catalog import SnapshotMember
    from regimex.direction_quality import DirectionQualityEvidence
    from regimex.external_evaluations import ExternalEvaluation
    from regimex.external_latency import ExternalLatencyEvidence
    from regimex.infrastructure.auth_repository import SessionRead
    from regimex.infrastructure.database import DatabaseRepository
    from regimex.service_contracts import AnalysisSummary


def snapshot_bytes(export: ExportV2 | SnapshotUpload) -> bytes:
    data = (
        export.canonical_bytes
        if type(export) is SnapshotUpload
        else json_bytes(export.model_dump(mode="json"))
    )
    if len(data) > MAX_INPUT_BYTES:
        raise ServiceError(
            "capacity_limit", "Canonical export exceeds the 16 MiB input size limit.", 413
        )
    return data


def _snapshot_key(owner_id: str, data_sha256: str) -> str:
    owner_key = hashlib.sha256(json_bytes(owner_id)).hexdigest()
    return f"snapshots/{owner_key}/{data_sha256}.json"


def _matches_snapshot(record: SnapshotRecord, export: ExportV2) -> bool:
    return (
        export.content_sha256,
        export.source.source_id,
        export.source.run_id,
        export.source.snapshot_id,
    ) == (
        record.content_sha256,
        record.source_id,
        record.run_id,
        record.source_snapshot_id,
    )


@dataclass(frozen=True, slots=True)
class _ResultIdentity:
    analysis_id: UUID
    snapshot_id: UUID
    snapshot_sha256: str
    model: ResolvedModel
    step_count: int
    instrument_ids: tuple[str, ...]
    source: SourceIdentity

    @classmethod
    def from_document(cls, payload: bytes) -> _ResultIdentity:
        try:
            result = AnalysisResult.model_validate_json(payload)
        except ValidationError as exc:
            try:
                document = json.loads(payload)
            except ValueError, RecursionError:
                raise ObjectIntegrityError("invalid analysis result document") from exc
            if not isinstance(document, dict) or document.get("result_version") != "2.0":
                raise UnsupportedContract() from None
            raise ObjectIntegrityError("invalid analysis result document") from exc
        if not result.matches_inference_policy():
            raise ObjectIntegrityError("analysis result identity differs from its resource")
        return cls(
            result.analysis_id,
            result.snapshot_id,
            result.snapshot_sha256,
            result.model,
            result.time_grid.step_count,
            tuple(item.instrument_id for item in result.instruments),
            result.source,
        )

    def with_grid(self, summary: AnalysisSummary) -> AnalysisSummary:
        if summary.step_count is not None:
            return summary
        return summary.model_copy(
            update={"instrument_ids": self.instrument_ids, "step_count": self.step_count}
        )

    def verify_resource(self, analysis_id: UUID, summary: AnalysisSummary) -> None:
        if (
            self.analysis_id != analysis_id
            or self.snapshot_id != summary.snapshot_id
            or self.snapshot_sha256 != summary.snapshot_sha256
            or self.model != summary.operation.model
            or (
                summary.step_count is not None
                and (self.step_count, self.instrument_ids)
                != (summary.step_count, summary.instrument_ids)
            )
            or (self.source.source_id, self.source.run_id, self.source.snapshot_id)
            != (summary.source_id, summary.run_id, summary.source_snapshot_id)
        ):
            raise ObjectIntegrityError("analysis result identity differs from its resource")


class AnalysisService:
    def __init__(
        self,
        repository: DatabaseRepository,
        store: ObjectStore,
        registry: ArchitectureRegistry,
        work_root: Path,
        *,
        max_pending: int = 8,
        integration_max_pending: int = 32,
        max_training_seeds: int | None = None,
        max_training_epochs: int | None = None,
        max_training_updates: int | None = None,
        heartbeat_seconds: float = 10.0,
        stale_seconds: int = 120,
        cache_budget_bytes: int = 512 * 1024**2,
        time_budget_seconds: int = 120,
        memory_budget_bytes: int = 4 * 1024**3,
        scratch_budget_bytes: int = 128 * 1024**2,
        max_owner_storage_bytes: int = 1024**3,
        max_integration_storage_bytes: int = 2 * 1024**3,
    ) -> None:
        if (
            max_pending < 1
            or not 1 <= integration_max_pending <= 1000
            or not math.isfinite(heartbeat_seconds)
            or heartbeat_seconds <= 0
            or type(stale_seconds) is not int
            or stale_seconds < 3 * heartbeat_seconds
            or cache_budget_bytes < 1
            or any(
                type(value) is not int or value < 1
                for value in (time_budget_seconds, memory_budget_bytes, scratch_budget_bytes)
            )
        ):
            raise ValueError("pending quota and heartbeat interval must be positive")
        # Cache only validated identities. Authorization and the digest of the stored
        # bytes are checked by the repository on every download.
        self._result_identities: OrderedDict[str, _ResultIdentity] = OrderedDict()
        self._result_cache_lock = Lock()
        self.repository = repository
        self.store = store
        self.registry = registry
        self.work_root = work_root
        self.work_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.max_pending = max_pending
        self.integration_max_pending = integration_max_pending
        self.max_training_seeds = max_training_seeds
        self.max_training_epochs = max_training_epochs
        self.max_training_updates = max_training_updates
        self.heartbeat_seconds = heartbeat_seconds
        self.stale_seconds = stale_seconds
        self.cache_budget_bytes = cache_budget_bytes
        self.time_budget_seconds = time_budget_seconds
        self.memory_budget_bytes = memory_budget_bytes
        self.scratch_budget_bytes = scratch_budget_bytes
        from regimex.infrastructure.storage_quotas import StorageQuotaRepository

        self.storage_quotas = StorageQuotaRepository(
            repository,
            max_owner_storage_bytes=max_owner_storage_bytes,
            max_integration_storage_bytes=max_integration_storage_bytes,
        )

    def storage_usage(self, principal: Principal) -> StorageUsage:
        return self.storage_quotas.owner_usage(principal)

    def workspace(
        self, viewer: Principal | SessionRead, limits: WorkspaceLimits
    ) -> WorkspaceSummary:
        connection = None
        if isinstance(viewer, Principal):
            principal = viewer
        else:
            principal = viewer.record.principal
            if viewer.database is self.repository:
                connection = viewer.connection
        return HistoryRepository(self.repository).workspace(
            principal, limits, self.storage_quotas, connection=connection
        )

    def integration_storage_usage(self, principal: Principal, integration_id: UUID) -> StorageUsage:
        return self.storage_quotas.integration_usage(principal, integration_id)

    def store_owned_object(
        self,
        owner_id: str,
        source_id: str,
        key: str,
        path: Path,
        *,
        expected_sha256: str,
        principal: Principal | None = None,
        checkpoint: Callable[[], None] | None = None,
    ) -> ObjectInfo:
        """Reserve an owner's bytes before uploading the object."""
        with owner_payload_lock(self.repository, owner_id) as connection:
            return self._upload_owned(
                connection, owner_id, source_id, key, path, expected_sha256, principal, checkpoint
            )

    def store_generated_snapshot(
        self,
        owner_id: str,
        snapshot_id: UUID,
        member: SnapshotMember,
        path: Path,
        *,
        expected_sha256: str,
        checkpoint: Callable[[], None] | None = None,
    ) -> ObjectInfo:
        with owner_payload_lock(self.repository, owner_id) as connection:
            existing = self.repository.existing_snapshot(
                connection,
                owner_id,
                member.source_id,
                member.run_id,
                member.snapshot_id,
                member.export_sha256,
            )
            if existing is not None:
                if existing.snapshot_id != snapshot_id:
                    raise Conflict("Generation cannot replace another registered source snapshot.")
                return self._reuse_snapshot(connection, existing, checkpoint=checkpoint)
            # Concurrent jobs and retries can upload before either dataset becomes visible.
            # The same immutable bytes must use the same quota reservation in that window.
            return self._upload_owned(
                connection,
                owner_id,
                member.source_id,
                _snapshot_key(owner_id, expected_sha256),
                path,
                expected_sha256,
                None,
                checkpoint,
            )

    def _reuse_snapshot(
        self,
        connection: psycopg.Connection[tuple[object, ...]],
        snapshot: SnapshotRecord,
        *,
        principal: Principal | None = None,
        checkpoint: Callable[[], None] | None = None,
    ) -> ObjectInfo:
        self.storage_quotas.reserve(
            snapshot.owner_id,
            snapshot.source_id,
            snapshot.object,
            principal=principal,
            upload_session=connection,
        )
        if self.store.stat(snapshot.object.key, checkpoint=checkpoint) != snapshot.object:
            raise ObjectIntegrityError("Stored snapshot differs from its registered generation.")
        return snapshot.object

    def _upload_owned(
        self,
        connection: psycopg.Connection[tuple[object, ...]],
        owner_id: str,
        source_id: str,
        key: str,
        path: Path,
        expected_sha256: str,
        principal: Principal | None,
        checkpoint: Callable[[], None] | None = None,
    ) -> ObjectInfo:
        expected = ObjectInfo(
            key=key,
            size_bytes=path.stat().st_size,
            sha256=expected_sha256,
            version_id="reservation",
        )
        if expected.size_bytes > self.store.max_object_bytes:
            raise ObjectCapacityError("Object exceeds the configured per-object byte limit.")
        self.storage_quotas.reserve(
            owner_id, source_id, expected, principal=principal, upload_session=connection
        )
        # A dropped session releases the owner lock even while a file is being copied.
        # Recheck on that same session once the store excludes a concurrent deletion.
        actual = self.store.put(
            key,
            path,
            expected_sha256=expected_sha256,
            checkpoint=checkpoint,
            before_publish=lambda: require_object_key(connection, key),
        )
        if (actual.key, actual.sha256, actual.size_bytes) != (
            expected.key,
            expected.sha256,
            expected.size_bytes,
        ):
            raise ObjectIntegrityError("Uploaded object differs from its storage reservation.")
        return actual

    def authenticate(self, raw_token: str) -> Principal:
        return self.repository.authenticate(raw_token)

    def is_ready(self, *, require_model: bool = False) -> bool:
        return self.repository.readiness(require_model=require_model)

    def get_service_status(self, principal: Principal) -> QueueStatus:
        from regimex.service_health import analysis_queue_status

        return analysis_queue_status(self.repository, stale_seconds=self.stale_seconds)

    @staticmethod
    def _checked_snapshot(
        principal: Principal, export: ExportV2 | SnapshotUpload
    ) -> tuple[ExportV2, bytes]:
        # In-process callers can supply unchecked model_copy() updates.
        upload = export if type(export) is SnapshotUpload else ExportV2.checked_copy(export)
        export = upload.export if type(upload) is SnapshotUpload else upload
        if (
            principal.role == "integration"
            and export.source.source_id != principal.source_namespace
        ):
            raise Forbidden("The snapshot source differs from this integration credential.")
        if principal.run_scope is not None and export.source.run_id != principal.run_scope:
            raise Forbidden("The snapshot run differs from this integration's asserted run.")
        return export, snapshot_bytes(upload)

    def create_snapshot(
        self, principal: Principal, export: ExportV2 | SnapshotUpload
    ) -> SnapshotRecord:
        export, data = self._checked_snapshot(principal, export)
        with owner_payload_lock(self.repository, principal.owner_id) as connection:
            return self._store_snapshot(connection, principal, export, data)

    def _store_snapshot(
        self,
        connection: psycopg.Connection[tuple[object, ...]],
        principal: Principal,
        export: ExportV2,
        data: bytes,
    ) -> SnapshotRecord:
        source = export.source
        existing = self.repository.existing_snapshot(
            connection,
            principal.owner_id,
            source.source_id,
            source.run_id,
            source.snapshot_id,
            export.content_sha256,
        )
        if existing is not None:
            self._reuse_snapshot(connection, existing, principal=principal)
            return existing
        data_sha256 = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory(prefix="snapshot-", dir=self.work_root) as temporary:
            path = Path(temporary) / "export.json"
            path.write_bytes(data)
            try:
                info = self._upload_owned(
                    connection,
                    principal.owner_id,
                    source.source_id,
                    _snapshot_key(principal.owner_id, data_sha256),
                    path,
                    data_sha256,
                    principal,
                )
            except ObjectCapacityError as exc:
                raise CapacityExceeded("Snapshot storage capacity is exhausted.") from exc
        record = SnapshotRecord(
            snapshot_id=uuid4(),
            owner_id=principal.owner_id,
            source_id=source.source_id,
            run_id=source.run_id,
            source_snapshot_id=source.snapshot_id,
            content_sha256=export.content_sha256,
            object=info,
            created_at=datetime.now(UTC),
            instrument_ids=tuple(item.instrument_id for item in export.instruments),
            step_count=export.time_grid.step_count,
        )
        return self.repository.add_snapshot(record, upload_session=connection)

    def get_snapshot(self, principal: Principal, snapshot_id: UUID) -> SnapshotRecord:
        return self.repository.get_snapshot(principal, snapshot_id)

    def read_snapshot(self, principal: Principal, snapshot_id: UUID) -> ExportV2:
        return self.read_snapshot_export(self.get_snapshot(principal, snapshot_id))

    def read_snapshot_export(self, record: SnapshotRecord) -> ExportV2:
        if record.object.size_bytes > MAX_INPUT_BYTES:
            raise ObjectIntegrityError("stored snapshot exceeds the input size limit")
        return self._parse_stored_snapshot(record, self.store.read_bytes(record.object))

    def _materialize_snapshot(
        self, record: SnapshotRecord, path: Path, *, checkpoint: Callable[[], None] | None = None
    ) -> ExportV2:
        if record.object.size_bytes > MAX_INPUT_BYTES:
            raise ObjectIntegrityError("stored snapshot exceeds the input size limit")
        materialize_object(self.store, record.object, path, checkpoint=checkpoint)
        return self._parse_stored_snapshot(record, path.read_bytes())

    @staticmethod
    def _parse_stored_snapshot(record: SnapshotRecord, data: bytes) -> ExportV2:
        export, canonical = parse_snapshot_upload(data)
        if len(canonical) > MAX_INPUT_BYTES:
            raise ObjectIntegrityError("canonical stored snapshot exceeds the input size limit")
        if not _matches_snapshot(record, export):
            raise ObjectIntegrityError("stored snapshot differs from its committed identity")
        if record.instrument_ids and (
            record.instrument_ids != tuple(item.instrument_id for item in export.instruments)
            or record.step_count != export.time_grid.step_count
        ):
            raise ObjectIntegrityError("stored snapshot display metadata differs from its content")
        return export

    def submit_analysis(
        self,
        principal: Principal,
        snapshot_id: UUID,
        *,
        model_version_id: str = "active",
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        retry_of: UUID | None = None,
    ) -> AnalysisRecord:
        receipt = self._accept_analysis(
            principal, snapshot_id, model_version_id, idempotency_key, launch_source, retry_of
        )
        return self.repository.record_for_receipt(principal, receipt)

    def accept_analysis(
        self,
        principal: Principal,
        snapshot_id: UUID,
        *,
        model_version_id: str = "active",
        idempotency_key: str,
        launch_source: LaunchSource | None = None,
        retry_of: UUID | None = None,
    ) -> AnalysisSummary:
        summary = self._accept_analysis(
            principal, snapshot_id, model_version_id, idempotency_key, launch_source, retry_of
        )
        return self._with_result_grid(principal, summary)

    def accept_analysis_upload(
        self,
        principal: Principal,
        upload: SnapshotUpload,
        *,
        idempotency_key: str,
        launch_source: LaunchSource,
        retry_of: UUID | None = None,
    ) -> tuple[SnapshotRecord, AnalysisSummary]:
        export, data = self._checked_snapshot(principal, upload)
        with self.repository.analysis_upload(principal, idempotency_key) as (session, snapshot):
            if snapshot is None:
                snapshot = self._store_snapshot(session, principal, export, data)
            elif not _matches_snapshot(snapshot, export):
                raise Conflict("The idempotency key was already used for a different request.")
            # Recheck the receipt under the admission locks, including legacy retries.
            summary = self._accept_analysis(
                principal,
                snapshot.snapshot_id,
                "active",
                idempotency_key,
                launch_source,
                retry_of,
                upload_session=session,
            )
        return snapshot, self._with_result_grid(principal, summary)

    def _accept_analysis(
        self,
        principal: Principal,
        snapshot_id: UUID,
        model_version_id: str,
        idempotency_key: str,
        launch_source: LaunchSource | None,
        retry_of: UUID | None,
        *,
        upload_session: psycopg.Connection[tuple[object, ...]] | None = None,
    ) -> AnalysisSummary:
        # Hash the requested alias, not today's active resolution: a replay must
        # retain the immutable model selected by the first accepted request.
        request = {
            "snapshot_id": str(snapshot_id),
            "model_version_id": model_version_id,
            "retry_of": str(retry_of) if retry_of is not None else None,
        }
        request_sha256 = hashlib.sha256(json_bytes(request)).hexdigest()
        return self.repository.accept_analysis(
            principal,
            snapshot_id,
            model_version_id=model_version_id,
            idempotency_key=idempotency_key,
            request_sha256=request_sha256,
            max_pending=self.max_pending,
            integration_max_pending=self.integration_max_pending,
            retry_of=retry_of,
            launch_source=launch_source,
            upload_session=upload_session,
        )

    def list_analyses(
        self, principal: Principal, *, limit: int = 100, offset: int = 0
    ) -> tuple[AnalysisRecord, ...]:
        return self.repository.list_analyses(principal, limit=limit, offset=offset)

    def get_analysis(self, principal: Principal, analysis_id: UUID) -> AnalysisRecord:
        return self.repository.get_analysis(principal, analysis_id)

    def get_analysis_summary(self, principal: Principal, analysis_id: UUID) -> AnalysisSummary:
        summary = self.repository.get_analysis_summary(principal, analysis_id)
        return self._with_result_grid(principal, summary)

    def _with_result_grid(self, principal: Principal, summary: AnalysisSummary) -> AnalysisSummary:
        # Only individual successful receipts for snapshots saved before grid
        # metadata was recorded need the result. Never rewrite a saved snapshot.
        if summary.step_count is not None or not summary.result_available:
            return summary
        identity = self._cached_result_identity(summary.analysis_id, summary)
        if identity is None:
            identity = self._verified_result(principal, summary.analysis_id, expected=summary)[1]
        return identity.with_grid(summary)

    def list_analysis_summaries(
        self,
        principal: Principal,
        *,
        limit: int = 100,
        offset: int = 0,
        q: str = "",
        state: HistoryState | None = None,
        snapshot_id: UUID | None = None,
    ) -> tuple[AnalysisSummary, ...]:
        return self.repository.list_analysis_summaries(
            principal, limit=limit, offset=offset, q=q, state=state, snapshot_id=snapshot_id
        )

    def compare_analyses(self, principal: Principal, first_id: UUID, second_id: UUID) -> bytes:
        # Authorize both resources before loading input or exposing pair compatibility.
        first = self.repository.get_analysis_summary(principal, first_id)
        second = self.repository.get_analysis_summary(principal, second_id)
        if first_id == second_id:
            raise Conflict("Choose two different analyses to compare.")
        if first.snapshot_id != second.snapshot_id:
            raise Conflict("Comparison requires analyses of the same saved experiment.")
        if not first.result_available or not second.result_available:
            raise Conflict("Both analyses must have successful saved results.")
        export = self.read_snapshot(principal, first.snapshot_id)
        first_result = self.read_result(principal, first_id)
        second_result = self.read_result(principal, second_id)
        assert first.operation.result_sha256 is not None
        assert second.operation.result_sha256 is not None
        from regimex.application.analysis_comparison import render_snapshot_comparison

        try:
            return render_snapshot_comparison(
                export,
                first_result,
                second_result,
                first_sha256=first.operation.result_sha256,
                second_sha256=second.operation.result_sha256,
            ).html
        except ObjectCapacityError as exc:
            raise ServiceError(
                "capacity_limit", "The comparison exceeds the report size limit.", 413
            ) from exc
        except ValueError as exc:
            raise ObjectIntegrityError(
                "Saved analyses failed comparison integrity checks."
            ) from exc

    def list_experiments(
        self,
        principal: Principal,
        *,
        limit: int = 100,
        offset: int = 0,
        q: str = "",
        state: HistoryState | None = None,
    ) -> tuple[ExperimentSummary, ...]:
        return HistoryRepository(self.repository).list_experiments(
            principal, limit=limit, offset=offset, q=q, state=state
        )

    def rename_experiment(
        self, principal: Principal, snapshot_id: UUID, update: ExperimentNameUpdate
    ) -> ExperimentName:
        return HistoryRepository(self.repository).rename(principal, snapshot_id, update)

    def _cached_result_identity(
        self, analysis_id: UUID, summary: AnalysisSummary
    ) -> _ResultIdentity | None:
        digest = summary.operation.result_sha256
        if digest is None:
            raise ObjectIntegrityError("analysis result has no committed digest")
        with self._result_cache_lock:
            identity = self._result_identities.get(digest)
            if identity is not None:
                self._result_identities.move_to_end(digest)
        if identity is not None:
            identity.verify_resource(analysis_id, summary)
        return identity

    def _verified_result(
        self, principal: Principal, analysis_id: UUID, *, expected: AnalysisSummary | None = None
    ) -> tuple[bytes, _ResultIdentity]:
        summary, payload = self.repository.result_document(principal, analysis_id)
        if expected is not None and summary != expected:
            raise ObjectIntegrityError("analysis metadata changed while reading its result")
        identity = self._cached_result_identity(analysis_id, summary)
        if identity is not None:
            return payload, identity
        identity = _ResultIdentity.from_document(payload)
        identity.verify_resource(analysis_id, summary)
        digest = summary.operation.result_sha256
        assert digest is not None
        with self._result_cache_lock:
            self._result_identities[digest] = identity
            if len(self._result_identities) > 128:
                self._result_identities.popitem(last=False)
        return payload, identity

    def get_result(self, principal: Principal, analysis_id: UUID) -> dict[str, JsonValue]:
        return cast(dict[str, JsonValue], json.loads(self.read_result(principal, analysis_id)))

    def read_result(self, principal: Principal, analysis_id: UUID) -> bytes:
        return self._verified_result(principal, analysis_id)[0]

    def get_report_metadata(
        self, principal: Principal, analysis_id: UUID
    ) -> AnalysisReportRecord | None:
        return self._report_with_summary(principal, analysis_id)[1]

    def _report_with_summary(
        self, principal: Principal, analysis_id: UUID
    ) -> tuple[AnalysisSummary, AnalysisReportRecord | None]:
        summary, report = self.repository.report_with_summary(principal, analysis_id)
        if report is None:
            return summary, None
        if (
            summary.operation.state != "succeeded"
            or report.analysis_id != analysis_id
            or report.owner_id != principal.owner_id
            or report.snapshot_id != summary.snapshot_id
            or report.snapshot_sha256 != summary.snapshot_sha256
            or report.result_sha256 != summary.operation.result_sha256
            or report.model != summary.operation.model
            or (report.source.source_id, report.source.run_id, report.source.snapshot_id)
            != (summary.source_id, summary.run_id, summary.source_snapshot_id)
            or report.object.size_bytes > MAX_REPORT_BYTES
        ):
            raise ObjectIntegrityError("report identity differs from its committed analysis")
        return summary, report

    def read_report(self, principal: Principal, analysis_id: UUID) -> bytes:
        # Authorization precedes object access, including integration source/run
        # checks. Reading a report never starts rendering or a scientific task.
        summary, report = self._report_with_summary(principal, analysis_id)
        if summary.operation.state != "succeeded":
            raise Conflict("The analysis has no committed successful report.")
        if report is None:
            raise NotFound("This saved analysis has no available offline report.")
        identity = self._verified_result(principal, analysis_id, expected=summary)[1]
        return self._read_report_file(report, identity.source)

    def _read_report_file(self, report: AnalysisReportRecord, source: SourceIdentity) -> bytes:
        if report.source != source:
            raise ObjectIntegrityError("report source differs from its saved result")
        if report.object.size_bytes > MAX_REPORT_BYTES:
            raise ObjectIntegrityError("the stored report exceeds its download limit")
        return self.store.read_bytes(report.object)

    def delivery_documents(
        self, principal: Principal, analysis_id: UUID, *, include_report: bool
    ) -> tuple[AnalysisSummary, Iterator[tuple[str, bytes]]]:
        if include_report:
            summary, report = self._report_with_summary(principal, analysis_id)
        else:
            summary = self.repository.get_analysis_summary(principal, analysis_id)
            report = None
        if summary.operation.state != "succeeded" or not summary.result_available:
            raise ServiceError(
                "result_pending", "The analysis has no committed successful result.", 409
            )
        if include_report and report is None:
            raise ServiceError(
                "report_unavailable", "This saved analysis has no available offline report.", 404
            )
        payload, identity = self._verified_result(principal, analysis_id, expected=summary)

        def documents(result: bytes) -> Iterator[tuple[str, bytes]]:
            yield "result.json", result
            del result
            if report is not None:
                yield "report.html", self._read_report_file(report, identity.source)

        return identity.with_grid(summary), documents(payload)

    def get_operation(self, principal: Principal, operation_id: UUID) -> Operation:
        return self.repository.get_operation(principal, operation_id)

    def cancel_operation(self, principal: Principal, operation_id: UUID) -> Operation:
        return self.repository.cancel_operation(principal, operation_id)

    def list_models(
        self,
        principal: Principal,
        *,
        limit: int = 100,
        offset: int = 0,
        published_only: bool = False,
    ) -> tuple[ModelRecord, ...]:
        return self.repository.list_models(
            principal, limit=limit, offset=offset, published_only=published_only
        )

    def get_model(self, principal: Principal, model_version_id: str) -> ModelRecord:
        return self.repository.get_visible_model(principal, model_version_id)

    def model_catalog(
        self, principal: Principal, *, limit: int, offset: int, published_only: bool
    ) -> tuple[tuple[ModelRecord, ...], str | None]:
        return self.repository.model_catalog(
            principal, limit=limit, offset=offset, published_only=published_only
        )

    def activate_model(
        self, principal: Principal, model_version_id: str, *, expected_previous: str | None
    ) -> ModelRecord:
        principal.require_admin()
        if model_version_id == "active":
            raise Conflict("Activation requires an immutable model version.")
        model = self.repository.get_model(model_version_id)
        # A verified local cache can outlive lost or corrupted authoritative
        # objects. Publication verifies those objects remain restorable as well.
        for info in (model.manifest, *model.members.values()):
            if self.store.stat(info.key) != info:
                raise ObjectIntegrityError("model storage differs from its committed generation")
        from regimex.application.analysis import load_registered_predictor

        load_registered_predictor(self, model, worker_id="publication")
        return self.repository.activate_model(
            principal, model_version_id, expected_previous=expected_previous
        )

    def list_architectures(self, principal: Principal) -> tuple[ArchitectureInfo, ...]:
        principal.require_admin()
        return tuple(
            descriptor.describe(
                max_training_seeds=self.max_training_seeds,
                max_training_epochs=self.max_training_epochs,
                max_training_updates=self.max_training_updates,
            )
            for descriptor in self.registry.descriptors
        )

    def register_bundle(
        self,
        principal: Principal,
        root: Path,
        *,
        manifest_sha256: str,
        inference_runtime: InferenceRuntime,
        activate: bool = False,
        expected_previous: str | None = None,
        worker_id: str = "registration",
        record_training: bool = False,
        launch_source: LaunchSource | None = None,
        display_name: str | None = None,
        external_evaluations: tuple[ExternalEvaluation, ...] = (),
        external_latency: ExternalLatencyEvidence | None = None,
        forest_validation_curve: ForestValidationCurve | None = None,
        direction_quality: DirectionQualityEvidence | None = None,
    ) -> ModelRecord:
        """Explicit administrator bootstrap; verify actual saved backend restoration.

        This operational path does not turn validation evidence into independent
        quality evidence. Full candidate/evaluation publication is separate.
        """
        principal.require_admin()
        display_name = validate_display_name(display_name)
        if not record_training and (
            display_name
            or external_evaluations
            or external_latency
            or forest_validation_curve
            or direction_quality
        ):
            raise ValueError("Training names and external reports require recording the run.")
        root_descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            with open_binary_input("manifest.json", dir_fd=root_descriptor) as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("bundle manifest must be a regular file")
                data = stream.read(MAX_BUNDLE_MANIFEST_BYTES + 1)
        finally:
            os.close(root_descriptor)
        if len(data) > MAX_BUNDLE_MANIFEST_BYTES:
            raise ValueError("bundle manifest exceeds its input size limit")
        if hashlib.sha256(data).hexdigest() != manifest_sha256:
            raise BundleIntegrityError("bundle manifest differs from its committed digest")
        manifest = ModelBundle.from_manifest_bytes(data)
        descriptor = self.registry.get(manifest.architecture_id)
        manifest = verify_model_bundle(
            root,
            manifest_sha256=manifest_sha256,
            architecture_id=descriptor.architecture_id,
            implementation_version=descriptor.implementation_version,
        )
        if direction_quality is not None:
            direction_quality.validate_for(manifest_sha256, manifest.training)
        total_size = len(data) + sum(member.size_bytes for member in manifest.members)
        if total_size > min(inference_runtime.model_cache_budget_bytes, self.cache_budget_bytes):
            raise CapacityExceeded("Model bundle exceeds the inference cache budget.")
        policy_sha256 = inference_runtime.policy_sha256
        existing = self.repository.existing_registration(principal, manifest.model_version_id)
        if existing is not None:
            if (existing.bundle_sha256, existing.inference_policy_sha256) != (
                manifest_sha256,
                policy_sha256,
            ):
                raise Conflict("The model version already has another immutable bundle or policy.")
            record = existing
            if record_training or activate:
                for info in (record.manifest, *record.members.values()):
                    if self.store.stat(info.key) != info:
                        raise ObjectIntegrityError(
                            "model storage differs from its committed generation"
                        )
        else:
            # Concurrent imports and retries reuse the same uploaded object generations.
            record = store_verified_bundle(
                self.store,
                root,
                prefix=f"models/{manifest_sha256}",
                manifest=manifest,
                manifest_sha256=manifest_sha256,
                inference_runtime=inference_runtime,
            )
        # Imported only in the dedicated operational computation process.
        from regimex.application.analysis import load_registered_predictor

        _, verified = load_registered_predictor(self, record, worker_id=worker_id)
        if record_training:
            from regimex.application.external_training import record_external_training

            record = record_external_training(
                self,
                principal,
                record,
                verified,
                display_name,
                external_evaluations,
                external_latency,
                launch_source,
                forest_validation_curve,
                direction_quality,
            )
        elif existing is None:
            record = self.repository.register_model(principal, record)
        if activate:
            return self.activate_model(
                principal, record.model_version_id, expected_previous=expected_previous
            )
        return record

    def run_analysis(
        self,
        operation_id: UUID,
        *,
        worker_id: str = "analysis",
        process: AnalysisProcess | None = None,
    ) -> Operation | None:
        from regimex.application.analysis import run_analysis

        return run_analysis(self, operation_id, worker_id=worker_id, process=process)
