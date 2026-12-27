"""Transactional review, reference checks and durable deletion receipts."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Annotated, cast
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb
from pydantic import Field, ValidationError

from regimex.contracts import StrictModel
from regimex.deletion_contracts import (
    DeletionBlocker,
    DeletionKind,
    DeletionPreview,
    DeletionReceipt,
)
from regimex.infrastructure.analysis_records import summarize
from regimex.infrastructure.candidate_deletion import detach_candidate_weights, review_candidate
from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.job_records import (
    REPORT_METADATA,
    decode_operation,
    split_analysis_report,
)
from regimex.infrastructure.object_ledger import decode_object, registered_object
from regimex.infrastructure.object_store import ObjectInfo
from regimex.infrastructure.read_sessions import ReadQuery
from regimex.infrastructure.snapshot_records import get_snapshot
from regimex.operations import Operation, Sha256
from regimex.service_contracts import (
    CapacityExceeded,
    Conflict,
    NotFound,
    Principal,
    SnapshotRecord,
)
from regimex.storage import content_hash, json_bytes

Connection = psycopg.Connection[tuple[object, ...]]
MAX_DELETION_ITEMS = 1000
_PLAN_COLUMNS = (
    "document,applied_at,completed_at,plan_id,owner_id,source_id,run_id,target_kind,"
    "target_id,sha256,created_at,expires_at"
)
type _Row = tuple[object, ...]
type _ObjectStates = tuple[tuple[ObjectInfo, str, str | None], ...]


class StoredDeletionPlan(StrictModel):
    preview: DeletionPreview
    owner_id: str
    source_id: str | None
    run_id: str
    store_scope_id: str
    snapshot_id: UUID | None
    resources_sha256: Sha256
    analysis_ids: Annotated[tuple[UUID, ...], Field(max_length=MAX_DELETION_ITEMS)]
    objects: Annotated[tuple[ObjectInfo, ...], Field(max_length=MAX_DELETION_ITEMS)]

    def verify(self) -> None:
        preview = self.preview
        payload = self.model_dump(mode="json")
        payload["preview"]["sha256"] = "0" * 64
        if (
            content_hash(payload) != preview.sha256
            or preview.expires_at <= preview.created_at
            or any(block.count < 1 for block in preview.blockers)
            or len({block.code for block in preview.blockers}) != len(preview.blockers)
            or len(set(self.analysis_ids)) != len(self.analysis_ids)
            or len({item.key for item in self.objects}) != len(self.objects)
            or preview.analysis_count != len(self.analysis_ids)
            or preview.experiment_count != int(preview.target_kind == "experiment")
            or preview.object_count != len(self.objects)
            or preview.size_bytes != sum(item.size_bytes for item in self.objects)
            or (preview.target_kind == "experiment" and preview.target_id != self.snapshot_id)
            or (preview.target_kind == "analysis" and self.analysis_ids != (preview.target_id,))
            or (
                preview.target_kind == "model_weights"
                and (
                    self.snapshot_id is not None
                    or self.source_id is not None
                    or self.run_id != str(preview.target_id)
                    or self.analysis_ids
                    or len(self.objects) != 1
                )
            )
            or (
                preview.target_kind != "model_weights"
                and (self.snapshot_id is None or self.source_id is None)
            )
        ):
            raise Conflict("Stored deletion review failed its integrity check.")


@dataclass(frozen=True)
class _Selection:
    snapshot: SnapshotRecord | None
    analyses: tuple[tuple[UUID, str], ...]
    objects: tuple[ObjectInfo, ...]
    blockers: tuple[DeletionBlocker, ...]
    model_id: str | None = None

    @property
    def sha256(self) -> str:
        return content_hash(
            {
                "snapshot": self.snapshot.model_dump(mode="json") if self.snapshot else None,
                **({"model_version_id": self.model_id} if self.model_id is not None else {}),
                "analyses": [(str(identity), state) for identity, state in self.analyses],
                "objects": [value.model_dump(mode="json") for value in self.objects],
                "blockers": [value.model_dump(mode="json") for value in self.blockers],
            }
        )


@dataclass(frozen=True, slots=True)
class _Reviewed:
    plan: StoredDeletionPlan
    applied: bool
    completed: bool


@dataclass(slots=True)
class _Progress:
    analyses: set[UUID] = field(default_factory=set)
    snapshots: list[_Row] = field(default_factory=list)
    candidates: set[UUID] = field(default_factory=set)
    objects: list[_Row] = field(default_factory=list)


def _plan_batches(rows: Sequence[_Row]) -> Iterator[list[UUID]]:
    # Counts only guide memory use. Each full plan and its tombstones are
    # checked again before any receipt can be returned.
    batch: list[UUID] = []
    size = 0
    for identity, analyses, objects in rows:
        if (
            type(analyses) is not int
            or type(objects) is not int
            or not 0 <= analyses <= MAX_DELETION_ITEMS
            or not 0 <= objects <= MAX_DELETION_ITEMS
        ):
            raise Conflict("Stored deletion review has invalid inventory counts.")
        cost = max(analyses, objects, 1)
        if batch and size + cost > MAX_DELETION_ITEMS:
            yield batch
            batch, size = [], 0
        batch.append(cast(UUID, identity))
        size += cost
    if batch:
        yield batch


def _report_objects(
    connection: Connection,
    snapshot: SnapshotRecord,
    operations: dict[UUID, Operation],
) -> dict[str, ObjectInfo]:
    """Read results and reports after locking the jobs that can publish them."""
    if not operations:
        return {}
    rows = connection.execute(
        f"""
        SELECT {REPORT_METADATA},
               a.analysis_id, a.operation_id, a.model_version_id, a.result IS NOT NULL,
               o.document, o.object_key, o.sha256, o.size_bytes, o.version_id
        FROM regimex_analyses a
        LEFT JOIN regimex_analysis_reports r ON r.analysis_id = a.analysis_id
        LEFT JOIN regimex_objects o ON o.object_key = r.object_key
        WHERE a.snapshot_id = %s AND a.analysis_id = ANY(%s)
        """,
        (snapshot.snapshot_id, list(operations)),
    )
    if rows.rowcount != len(operations):
        raise Conflict("The selected analyses changed during deletion review.")
    objects = {}
    for row in rows:
        report, metadata = split_analysis_report(row)
        analysis_id, operation_id, version, has_result, *stored = metadata
        identity = cast(UUID, analysis_id)
        operation = operations[identity]
        if (
            operation.operation_id != operation_id
            or operation.model is None
            or operation.model.model_version_id != version
        ):
            raise Conflict("The selected analysis differs from its pinned job or model.")
        summary = summarize(
            identity,
            snapshot,
            operation,
            result_available=cast(bool, has_result),
            report_available=report is not None,
        )
        if report is None:
            continue
        info = decode_object(tuple(stored))
        if not report.matches_analysis(summary) or report.object != info:
            raise Conflict("A report differs from the analysis selected for deletion.")
        objects[info.key] = info
    return objects


class DeletionRepository:
    def __init__(self, database: DatabaseRepository) -> None:
        self.database = database

    def authorize(self, connection: Connection, principal: Principal) -> None:
        if principal.role == "integration":
            from regimex.infrastructure.integration_limits import lock_integration
            from regimex.infrastructure.integration_repository import require_integration

            lock_integration(self.database, connection, principal)
            require_integration(connection, principal, scopes=("delete",))

    def _selection(
        self,
        connection: Connection,
        principal: Principal,
        kind: DeletionKind,
        target_id: UUID,
        weight: ObjectInfo | None = None,
    ) -> _Selection:
        if kind == "model_weights":
            principal.require_admin()
            if weight is None:
                raise Conflict("Review the weight member from the verified training manifest.")
            model_id, model_blockers = review_candidate(
                connection, principal.owner_id, target_id, weight
            )
            return _Selection(None, (), (weight,), model_blockers, model_id)
        snapshot_id = target_id
        if kind == "analysis":
            row = connection.execute(
                "SELECT snapshot_id FROM regimex_analyses WHERE analysis_id=%s", (target_id,)
            ).fetchone()
            if row is None:
                raise NotFound()
            snapshot_id = cast(UUID, row[0])
        get_snapshot(connection, snapshot_id, principal=principal)
        rows = connection.execute(
            """
            SELECT a.analysis_id, o.document, o.operation_id, o.owner_id, o.kind, o.state,
                   o.heartbeat_at
            FROM regimex_analyses a
            JOIN regimex_operations o ON o.operation_id = a.operation_id
            WHERE a.snapshot_id = %(snapshot)s
              AND (%(analysis)s::uuid IS NULL OR a.analysis_id = %(analysis)s)
            ORDER BY a.analysis_id
            LIMIT %(limit)s
            FOR UPDATE OF o
            """,
            {
                "snapshot": snapshot_id,
                "analysis": target_id if kind == "analysis" else None,
                "limit": MAX_DELETION_ITEMS + 1,
            },
        ).fetchall()
        if len(rows) > MAX_DELETION_ITEMS:
            raise CapacityExceeded("Remove some analyses before deleting this large experiment.")
        if kind == "analysis" and not rows:
            raise NotFound()
        # Worker commits lock the operation before acquiring foreign-key locks
        # on snapshots/reports. Use that same order to avoid a preview deadlock.
        snapshot = get_snapshot(connection, snapshot_id, principal=principal, lock=True)
        operations = {
            cast(UUID, analysis_id): decode_operation(tuple(job)) for analysis_id, *job in rows
        }
        objects = _report_objects(connection, snapshot, operations)
        analyses = tuple((identity, job.state) for identity, job in operations.items())
        analysis_ids = list(operations)
        if kind == "experiment":
            if registered_object(connection, snapshot.object.key) != snapshot.object:
                raise Conflict("The snapshot differs from the generation selected for deletion.")
            objects[snapshot.object.key] = snapshot.object
        if len(objects) > MAX_DELETION_ITEMS:
            raise CapacityExceeded("Remove some analyses before deleting this large experiment.")
        blockers = []
        active = sum(state in {"queued", "running", "cancel_requested"} for _, state in analyses)
        if active:
            blockers.append(
                DeletionBlocker(
                    code="active_analyses",
                    message="Wait for active analyses to finish or finish cancelling them.",
                    count=active,
                )
            )
        if (
            kind == "experiment"
            and connection.execute(
                "SELECT 1 FROM regimex_catalog_bindings WHERE snapshot_id=%s", (snapshot_id,)
            ).fetchone()
        ):
            blockers.append(
                DeletionBlocker(
                    code="catalog_reference",
                    message="This experiment is registered in the model data catalog.",
                    count=1,
                )
            )
        shared = connection.execute(
            "SELECT count(DISTINCT object_key) FROM ("
            "SELECT object_key FROM regimex_snapshots WHERE snapshot_id<>ALL(%s) UNION ALL "
            "SELECT object_key FROM regimex_analysis_reports WHERE analysis_id<>ALL(%s) UNION ALL "
            "SELECT manifest_key FROM regimex_models UNION ALL "
            "SELECT object_key FROM regimex_model_members UNION ALL "
            "SELECT generation_provenance_key FROM regimex_datasets UNION ALL "
            "SELECT object_key FROM regimex_reference_objects UNION ALL "
            "SELECT report_key FROM regimex_evaluation_records) references_to_keep "
            "WHERE object_key=ANY(%s)",
            ([snapshot_id] if kind == "experiment" else [], analysis_ids, list(objects)),
        ).fetchone()
        assert shared is not None
        if shared[0]:
            blockers.append(
                DeletionBlocker(
                    code="shared_objects",
                    message="Stored files are still referenced by another resource.",
                    count=cast(int, shared[0]),
                )
            )
        return _Selection(
            snapshot, analyses, tuple(objects[key] for key in sorted(objects)), tuple(blockers)
        )

    def preview(
        self,
        principal: Principal,
        target_kind: DeletionKind,
        target_id: UUID,
        *,
        store_scope_id: str,
    ) -> DeletionPreview:
        return self._preview(principal, target_kind, target_id, store_scope_id, None)

    def preview_weights(
        self, principal: Principal, run_id: UUID, weight: ObjectInfo, *, store_scope_id: str
    ) -> DeletionPreview:
        return self._preview(principal, "model_weights", run_id, store_scope_id, weight)

    def _preview(
        self,
        principal: Principal,
        target_kind: DeletionKind,
        target_id: UUID,
        store_scope_id: str,
        weight: ObjectInfo | None,
    ) -> DeletionPreview:
        with self.database.connection() as connection:
            self.authorize(connection, principal)
            self.database._lock(connection, f"owner:{principal.owner_id}")
            connection.execute(
                "DELETE FROM regimex_deletion_plans WHERE owner_id=%s "
                "AND applied_at IS NULL AND expires_at<=clock_timestamp()",
                (principal.owner_id,),
            )
            outstanding = connection.execute(
                "SELECT count(*) FROM regimex_deletion_plans "
                "WHERE owner_id=%s AND applied_at IS NULL",
                (principal.owner_id,),
            ).fetchone()
            if outstanding is not None and cast(int, outstanding[0]) >= 100:
                raise CapacityExceeded("Too many open deletion previews; wait for them to expire.")
            selected = self._selection(connection, principal, target_kind, target_id, weight)
            now = self.database._now(connection)
            preview = DeletionPreview(
                plan_id=uuid4(),
                sha256="0" * 64,
                target_kind=target_kind,
                target_id=target_id,
                analysis_count=len(selected.analyses),
                experiment_count=int(target_kind == "experiment"),
                object_count=len(selected.objects),
                size_bytes=sum(item.size_bytes for item in selected.objects),
                blockers=selected.blockers,
                created_at=now,
                expires_at=now + timedelta(minutes=15),
            )
            plan = StoredDeletionPlan(
                preview=preview,
                owner_id=principal.owner_id,
                source_id=selected.snapshot.source_id if selected.snapshot else None,
                run_id=selected.snapshot.run_id if selected.snapshot else str(target_id),
                store_scope_id=store_scope_id,
                snapshot_id=selected.snapshot.snapshot_id if selected.snapshot else None,
                resources_sha256=selected.sha256,
                analysis_ids=tuple(identity for identity, _ in selected.analyses),
                objects=selected.objects,
            )
            digest = content_hash(plan.model_dump(mode="json"))
            preview = preview.model_copy(update={"sha256": digest})
            plan = plan.model_copy(update={"preview": preview})
            plan.verify()
            connection.execute(
                "INSERT INTO regimex_deletion_plans (plan_id,owner_id,source_id,run_id,"
                "target_kind,target_id,sha256,document,created_at,expires_at) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    preview.plan_id,
                    principal.owner_id,
                    plan.source_id,
                    plan.run_id,
                    target_kind,
                    target_id,
                    digest,
                    Jsonb(plan.model_dump(mode="json")),
                    now,
                    preview.expires_at,
                ),
            )
            return preview

    @staticmethod
    def _scope(principal: Principal) -> tuple[str, list[object]]:
        filters = ["owner_id = %s"]
        parameters: list[object] = [principal.owner_id]
        if principal.role != "admin":
            filters.append("target_kind <> 'model_weights'")
        if principal.role == "integration":
            filters.append("source_id = %s")
            parameters.append(principal.source_namespace)
            if principal.run_scope is not None:
                filters.append("run_id = %s")
                parameters.append(principal.run_scope)
        return " AND ".join(filters), parameters

    def _read_plan(
        self, connection: Connection, principal: Principal, plan_id: UUID, *, lock: bool = False
    ) -> _Reviewed:
        clause, parameters = self._scope(principal)
        lock_clause = "FOR UPDATE" if lock else ""
        row = connection.execute(
            f"""
            SELECT {_PLAN_COLUMNS} FROM regimex_deletion_plans
            WHERE plan_id = %s AND {clause}
            {lock_clause}
            """,
            [plan_id, *parameters],
        ).fetchone()
        if row is None:
            raise NotFound()
        return _Reviewed(
            self._checked_plan(row), applied=row[1] is not None, completed=row[2] is not None
        )

    @staticmethod
    def _checked_plan(row: _Row) -> StoredDeletionPlan:
        try:
            plan = StoredDeletionPlan.model_validate_json(json_bytes(row[0]))
        except ValidationError as exc:
            raise Conflict("Stored deletion review failed schema validation.") from exc
        plan.verify()
        preview = plan.preview
        if row[3:] != (
            preview.plan_id,
            plan.owner_id,
            plan.source_id,
            plan.run_id,
            preview.target_kind,
            preview.target_id,
            preview.sha256,
            preview.created_at,
            preview.expires_at,
        ):
            raise Conflict("Stored deletion identity differs from its reviewed document.")
        return plan

    def apply_metadata(
        self,
        connection: Connection,
        principal: Principal,
        plan_id: UUID,
        *,
        expected_sha256: str,
        store_scope_id: str,
        archive_run: bool = False,
    ) -> tuple[StoredDeletionPlan, bool]:
        """Return the reviewed plan and whether its tombstones were just created."""
        # The following object deletion can outlive a database crash.
        connection.execute("SET LOCAL synchronous_commit=on")
        self.authorize(connection, principal)
        self.database._lock(connection, f"owner:{principal.owner_id}")
        review = self._read_plan(connection, principal, plan_id, lock=True)
        plan = review.plan
        if expected_sha256 != plan.preview.sha256:
            raise Conflict("The confirmation does not match the reviewed deletion preview.")
        if archive_run and plan.preview.target_kind != "model_weights":
            raise Conflict("Only model weight deletion can archive a training run.")
        if review.applied:
            return plan, False
        if plan.preview.expires_at <= self.database._now(connection):
            raise Conflict("The deletion preview expired; review the current resources again.")
        if plan.store_scope_id != store_scope_id:
            raise Conflict(
                "Storage changed since this deletion was reviewed; create a new preview."
            )
        selected = self._selection(
            connection,
            principal,
            plan.preview.target_kind,
            plan.preview.target_id,
            plan.objects[0] if plan.preview.target_kind == "model_weights" else None,
        )
        if selected.sha256 != plan.resources_sha256:
            raise Conflict("The resource changed; review a new deletion preview.")
        if selected.blockers:
            raise Conflict(
                "This deletion is blocked by active work or retained resource references."
            )
        ids = list(plan.analysis_ids)
        for identity in ids:
            connection.execute(
                "INSERT INTO regimex_deleted_analyses(analysis_id,deletion_id) VALUES (%s,%s)",
                (identity, plan_id),
            )
        if plan.preview.target_kind == "experiment":
            snapshot = selected.snapshot
            assert snapshot is not None
            connection.execute(
                "INSERT INTO regimex_deleted_snapshots (snapshot_id,owner_id,source_id,run_id,"
                "source_snapshot_id,deletion_id) VALUES (%s,%s,%s,%s,%s,%s)",
                (
                    snapshot.snapshot_id,
                    snapshot.owner_id,
                    snapshot.source_id,
                    snapshot.run_id,
                    snapshot.source_snapshot_id,
                    plan_id,
                ),
            )
        for info in plan.objects:
            connection.execute(
                "INSERT INTO regimex_deleted_object_keys(object_key,deletion_id) VALUES (%s,%s)",
                (info.key, plan_id),
            )
            connection.execute(
                "INSERT INTO regimex_deletion_objects(deletion_id,object_key,document) "
                "VALUES (%s,%s,%s)",
                (plan_id, info.key, Jsonb(info.model_dump(mode="json"))),
            )
        if ids:
            connection.execute(
                "DELETE FROM regimex_analysis_reports WHERE analysis_id=ANY(%s)", (ids,)
            )
            connection.execute("DELETE FROM regimex_analyses WHERE analysis_id=ANY(%s)", (ids,))
        if selected.model_id is not None:
            detach_candidate_weights(connection, selected.model_id, plan.objects[0], plan_id)
            if archive_run:
                connection.execute(
                    "UPDATE regimex_training_runs SET archived_at=statement_timestamp() "
                    "WHERE operation_id=%s AND archived_at IS NULL",
                    (plan.preview.target_id,),
                )
        if plan.preview.target_kind == "experiment":
            connection.execute(
                "DELETE FROM regimex_snapshots WHERE snapshot_id=%s", (plan.snapshot_id,)
            )
        connection.execute(
            "DELETE FROM regimex_objects WHERE object_key=ANY(%s)",
            ([item.key for item in plan.objects],),
        )
        connection.execute(
            "UPDATE regimex_deletion_plans SET applied_at=clock_timestamp() WHERE plan_id=%s",
            (plan_id,),
        )
        return plan, True

    @staticmethod
    def _progress(
        connection: Connection, plans: Sequence[StoredDeletionPlan]
    ) -> dict[UUID, _Progress]:
        ids = [plan.preview.plan_id for plan in plans]
        progress = {identity: _Progress() for identity in ids}
        for deletion, analysis in connection.execute(
            "SELECT deletion_id,analysis_id FROM regimex_deleted_analyses "
            "WHERE deletion_id=ANY(%s)",
            (ids,),
        ):
            progress[cast(UUID, deletion)].analyses.add(cast(UUID, analysis))
        for row in connection.execute(
            "SELECT deletion_id,snapshot_id,owner_id,source_id,run_id "
            "FROM regimex_deleted_snapshots WHERE deletion_id=ANY(%s)",
            (ids,),
        ):
            progress[cast(UUID, row[0])].snapshots.append(row[1:])
        if any(plan.preview.target_kind == "model_weights" for plan in plans):
            for deletion, run in connection.execute(
                "SELECT m.weights_deletion_id,t.operation_id FROM regimex_models m "
                "JOIN regimex_training_runs t ON m.model_version_id=t.committed_model_version_id "
                "WHERE m.weights_deletion_id=ANY(%s)",
                (ids,),
            ):
                progress[cast(UUID, deletion)].candidates.add(cast(UUID, run))
        for row in connection.execute(
            "SELECT d.deletion_id,d.object_key,d.document,d.state,d.failure,k.deletion_id,"
            "q.owner_id,q.source_id,q.integration_id,q.sha256,q.size_bytes,o.object_key "
            "FROM regimex_deletion_objects d "
            "LEFT JOIN regimex_deleted_object_keys k ON k.object_key=d.object_key "
            "LEFT JOIN regimex_storage_reservations q ON q.object_key=d.object_key "
            "LEFT JOIN regimex_objects o ON o.object_key=d.object_key "
            "WHERE d.deletion_id=ANY(%s) ORDER BY d.deletion_id,d.object_key",
            (ids,),
        ):
            progress[cast(UUID, row[0])].objects.append(row[1:])
        return progress

    @staticmethod
    def _checked_objects(
        principal: Principal, plan: StoredDeletionPlan, progress: _Progress
    ) -> _ObjectStates:
        expected_snapshots = (
            [(plan.snapshot_id, plan.owner_id, plan.source_id, plan.run_id)]
            if plan.preview.target_kind == "experiment"
            else []
        )
        if progress.analyses != set(plan.analysis_ids) or progress.snapshots != expected_snapshots:
            raise Conflict("Deletion progress differs from its reviewed resource identities.")
        if (
            plan.preview.target_kind == "model_weights"
            and plan.preview.target_id not in progress.candidates
        ):
            raise Conflict("The candidate no longer points to its reviewed deletion.")
        rows = progress.objects
        expected = {info.key: info for info in plan.objects}
        if len(rows) != len(expected):
            raise Conflict("Deletion progress differs from its reviewed object inventory.")
        result = []
        for (
            key,
            document,
            state,
            failure,
            deletion_id,
            owner,
            source,
            integration,
            digest,
            size,
            registered,
        ) in rows:
            try:
                info = ObjectInfo.model_validate(document)
            except ValidationError as exc:
                raise Conflict("Deletion progress failed object schema validation.") from exc
            if (
                expected.get(cast(str, key)) != info
                or key != info.key
                or deletion_id != plan.preview.plan_id
                or registered is not None
                or (
                    state == "pending"
                    and plan.preview.target_kind != "model_weights"
                    and (owner, source, integration, digest, size)
                    != (
                        plan.owner_id,
                        plan.source_id,
                        principal.integration_id,
                        info.sha256,
                        info.size_bytes,
                    )
                )
                or (plan.preview.target_kind == "model_weights" and owner is not None)
                or (state == "deleted" and (owner is not None or failure is not None))
            ):
                raise Conflict("Deletion progress differs from its reviewed object inventory.")
            result.append((info, cast(str, state), cast(str | None, failure)))
        return tuple(result)

    def pending_objects(
        self, connection: Connection, principal: Principal, plan: StoredDeletionPlan
    ) -> tuple[ObjectInfo, ...]:
        progress = self._progress(connection, (plan,))[plan.preview.plan_id]
        return tuple(
            info
            for info, state, _ in self._checked_objects(principal, plan, progress)
            if state == "pending"
        )

    def record_object(
        self,
        connection: Connection,
        principal: Principal,
        plan: StoredDeletionPlan,
        info: ObjectInfo,
        *,
        failure: str | None,
    ) -> None:
        changed = connection.execute(
            "UPDATE regimex_deletion_objects SET state=%s,failure=%s "
            "WHERE deletion_id=%s AND object_key=%s AND state='pending' AND document=%s",
            (
                "deleted" if failure is None else "pending",
                failure,
                plan.preview.plan_id,
                info.key,
                Jsonb(info.model_dump(mode="json")),
            ),
        )
        if changed.rowcount != 1:
            raise Conflict("The pending deletion no longer matches the reviewed object generation.")
        if failure is None and plan.preview.target_kind != "model_weights":
            # Recheck the charge after storage I/O in the transaction recording success.
            released = connection.execute(
                "DELETE FROM regimex_storage_reservations "
                "WHERE object_key=%s AND sha256=%s AND size_bytes=%s "
                "AND owner_id=%s AND source_id=%s AND integration_id IS NOT DISTINCT FROM %s",
                (
                    info.key,
                    info.sha256,
                    info.size_bytes,
                    plan.owner_id,
                    plan.source_id,
                    principal.integration_id,
                ),
            )
            if released.rowcount != 1:
                raise Conflict("The storage charge differs from the reviewed object inventory.")

    def finish(self, connection: Connection, plan_id: UUID) -> None:
        connection.execute(
            "UPDATE regimex_deletion_plans "
            "SET completed_at=COALESCE(completed_at,clock_timestamp()) "
            "WHERE plan_id=%s AND applied_at IS NOT NULL AND NOT EXISTS ("
            "SELECT 1 FROM regimex_deletion_objects WHERE deletion_id=%s AND state='pending')",
            (plan_id, plan_id),
        )

    def _receipt(
        self, connection: Connection, principal: Principal, plan_id: UUID
    ) -> DeletionReceipt:
        review = self._read_plan(connection, principal, plan_id)
        if not review.applied:
            raise NotFound("This deletion has not been confirmed.")
        progress = self._progress(connection, (review.plan,))[plan_id]
        return self._checked_receipt(principal, review.plan, progress, completed=review.completed)

    def _checked_receipt(
        self,
        principal: Principal,
        plan: StoredDeletionPlan,
        progress: _Progress,
        *,
        completed: bool,
    ) -> DeletionReceipt:
        rows = self._checked_objects(principal, plan, progress)
        pending = [row for row in rows if row[1] == "pending"]
        if completed and pending:
            raise Conflict("Completed deletion still has pending object generations.")
        return DeletionReceipt(
            deletion_id=plan.preview.plan_id,
            sha256=plan.preview.sha256,
            target_kind=plan.preview.target_kind,
            target_id=plan.preview.target_id,
            state="completed" if completed else "pending",
            analysis_count=plan.preview.analysis_count,
            experiment_count=plan.preview.experiment_count,
            reclaimed_bytes=sum(row[0].size_bytes for row in rows if row[1] == "deleted"),
            pending_bytes=sum(row[0].size_bytes for row in pending),
            pending_objects=len(pending),
            failure=next((row[2] for row in pending if row[2]), None),
        )

    @contextmanager
    def _receipt_transaction(self, principal: Principal) -> Iterator[Connection]:
        # Delegated reads also lock the integration against concurrent revocation.
        source = (
            self.database.connection
            if principal.role == "integration"
            else self.database.read_connection
        )
        with source() as connection:
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            yield connection

    def receipt(self, principal: Principal, plan_id: UUID) -> DeletionReceipt:
        with self._receipt_transaction(principal) as connection:
            self.authorize(connection, principal)
            return self._receipt(connection, principal, plan_id)

    def list_pending(
        self, principal: Principal, *, limit: int = 50, offset: int = 0
    ) -> tuple[DeletionReceipt, ...]:
        with self._receipt_transaction(principal) as connection:
            return self.pending_page(connection, principal, limit=limit, offset=offset)

    def pending_page(
        self, connection: Connection, principal: Principal, *, limit: int, offset: int
    ) -> tuple[DeletionReceipt, ...]:
        return self.pending_query(connection, principal, limit=limit, offset=offset).fetch(
            connection
        )

    def pending_query(
        self, connection: Connection, principal: Principal, *, limit: int, offset: int
    ) -> ReadQuery[tuple[DeletionReceipt, ...]]:
        self.database._page(limit, offset)
        self.authorize(connection, principal)
        clause, parameters = self._scope(principal)
        scope = f"applied_at IS NOT NULL AND completed_at IS NULL AND {clause}"
        sql = f"""
            SELECT plan_id, document->'preview'->'analysis_count',
                   document->'preview'->'object_count'
            FROM regimex_deletion_plans
            WHERE {scope}
            ORDER BY created_at DESC, plan_id DESC
            LIMIT %s OFFSET %s
        """

        def decode(rows: list[_Row]) -> tuple[DeletionReceipt, ...]:
            receipts: list[DeletionReceipt] = []
            for batch in _plan_batches(rows):
                plans = [
                    self._checked_plan(row)
                    for row in connection.execute(
                        f"""
                        SELECT {_PLAN_COLUMNS} FROM regimex_deletion_plans
                        WHERE plan_id = ANY(%s) AND {scope}
                        ORDER BY created_at DESC, plan_id DESC
                        """,
                        [batch, *parameters],
                    )
                ]
                if [plan.preview.plan_id for plan in plans] != batch:
                    raise Conflict("Pending deletion identities changed during the read.")
                progress = self._progress(connection, plans)
                receipts.extend(
                    self._checked_receipt(
                        principal, plan, progress[plan.preview.plan_id], completed=False
                    )
                    for plan in plans
                )
            return tuple(receipts)

        return ReadQuery(sql, [*parameters, limit, offset], decode)
