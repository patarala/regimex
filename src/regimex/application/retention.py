"""Conservative offline orphan cleanup with reviewed plans and durable fences."""

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import batched, islice
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid4

from regimex.infrastructure.maintenance import ServicesStoppedAttestation
from regimex.infrastructure.object_inventory import IncompleteUpload, StoredVersion
from regimex.infrastructure.object_store import (
    ObjectConflictError,
    ObjectInfo,
    ObjectIntegrityError,
)
from regimex.infrastructure.retention_repository import Connection, RetentionRepository
from regimex.infrastructure.storage_quotas import release_absent_reservations
from regimex.retention_contracts import (
    CleanupReceipt,
    CleanupStatus,
    OrphanObject,
    OrphanPlan,
    OrphanPlanPayload,
)
from regimex.service_contracts import CapacityExceeded, Conflict, Principal
from regimex.storage import content_hash, json_bytes, write_new_file


def _completed_candidate(kind: str, status: CleanupStatus) -> bool:
    if kind == "object":
        return status in {"deleted", "already_missing", "protected"}
    return kind == "multipart" and status in {"mpu_aborted", "mpu_already_missing", "protected"}


class MaintenanceStore(Protocol):
    @property
    def scope_id(self) -> str: ...

    def inventory(self) -> tuple[StoredVersion, ...]: ...
    def stat_version(self, key: str, version_id: str) -> ObjectInfo: ...
    def delete_version(self, expected: ObjectInfo) -> None: ...
    def list_multipart_uploads(self) -> tuple[IncompleteUpload, ...]: ...
    def abort_multipart(
        self, expected: IncompleteUpload, *, initiated_before: datetime
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class RetentionLimits:
    minimum_grace_seconds: int = 86400
    max_plan_entries: int = 1000
    max_verified_bytes: int = 2 * 1024**3
    max_plan_bytes: int = 4 * 1024**2
    max_wall_seconds: int = 600

    def __post_init__(self) -> None:
        for name in self.__slots__:
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("Retention limits must be positive integers.")
        if self.max_plan_entries > 1000:
            raise ValueError("An offline orphan plan supports at most 1000 candidates.")


DEFAULT_RETENTION_LIMITS = RetentionLimits()


class RetentionService:
    def __init__(
        self,
        repository: RetentionRepository,
        store: MaintenanceStore,
        *,
        limits: RetentionLimits = DEFAULT_RETENTION_LIMITS,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.repository = repository
        self.store = store
        self.limits = limits
        self.clock = clock

    def _deadline(self) -> float:
        return time.monotonic() + self.limits.max_wall_seconds

    @staticmethod
    def _check_time(deadline: float) -> None:
        if time.monotonic() >= deadline:
            raise CapacityExceeded("Offline retention exceeded its wall-time limit.")

    def _check_plan(self, connection: Connection, plan: OrphanPlan) -> None:
        if plan.installation_id != self.repository.installation_id(connection):
            raise Conflict("The reviewed plan belongs to another database installation.")
        if plan.store_scope_id != self.store.scope_id:
            raise Conflict("The reviewed plan belongs to another object-store location.")
        if plan.created_at > self.clock():
            raise Conflict("The reviewed plan is newer than the current retention clock.")
        if plan.grace_seconds < self.limits.minimum_grace_seconds:
            raise Conflict("The reviewed plan no longer satisfies the configured grace period.")
        if len(plan.objects) + len(plan.multipart) > self.limits.max_plan_entries:
            raise CapacityExceeded("The reviewed plan exceeds the configured candidate limit.")
        if len(json_bytes(plan.model_dump(mode="json"))) > self.limits.max_plan_bytes:
            raise CapacityExceeded("The review plan exceeds its serialized byte limit.")
        if sum(item.object.size_bytes for item in plan.objects) > self.limits.max_verified_bytes:
            raise CapacityExceeded(
                "The reviewed plan exceeds the configured verification byte limit."
            )

    def _unprotected[T: (StoredVersion, IncompleteUpload)](
        self, connection: Connection, entries: Iterable[T], deadline: float
    ) -> Iterator[T]:
        for page in batched(entries, 1000, strict=False):
            self._check_time(deadline)
            protected = self.repository.protected_keys(
                connection, tuple(entry.key for entry in page)
            )
            yield from (entry for entry in page if entry.key not in protected)

    def plan(
        self,
        principal: Principal,
        *,
        attestation: ServicesStoppedAttestation,
        grace_seconds: int = 86400,
    ) -> OrphanPlan:
        if type(grace_seconds) is not int or grace_seconds < self.limits.minimum_grace_seconds:
            raise ValueError("Orphan cleanup requires the configured minimum grace period.")
        deadline = self._deadline()
        with (
            self.repository.maintenance(principal, attestation) as connection,
            self.repository.quiescent_transaction(
                connection, maximum_idle_seconds=self.limits.max_wall_seconds
            ),
        ):
            created_at = self.clock()
            try:
                cutoff = created_at - timedelta(seconds=grace_seconds)
            except OverflowError as exc:
                raise ValueError(
                    "The grace period exceeds the retention clock's date range."
                ) from exc
            inventory = sorted(
                (
                    item
                    for item in self.store.inventory()
                    if not item.is_delete_marker and item.last_modified < cutoff
                ),
                key=lambda item: (item.key, item.version_id),
            )
            objects: list[OrphanObject] = []
            uploads: list[IncompleteUpload] = []
            verified_bytes = 0
            over_budget = False
            for version in self._unprotected(connection, inventory, deadline):
                self._check_time(deadline)
                if verified_bytes + version.size_bytes > self.limits.max_verified_bytes:
                    over_budget = True
                    continue
                verified_bytes += version.size_bytes
                info = self.store.stat_version(version.key, version.version_id)
                if (info.key, info.version_id, info.size_bytes) != (
                    version.key,
                    version.version_id,
                    version.size_bytes,
                ):
                    raise ObjectIntegrityError("Object inventory changed during verification.")
                objects.append(OrphanObject(object=info, last_modified=version.last_modified))
                if len(objects) == self.limits.max_plan_entries:
                    break
            remaining = self.limits.max_plan_entries - len(objects)
            if remaining:
                multipart = sorted(
                    (
                        item
                        for item in self.store.list_multipart_uploads()
                        if item.initiated_at < cutoff
                    ),
                    key=lambda item: (item.key, item.upload_id),
                )
                for upload in islice(self._unprotected(connection, multipart, deadline), remaining):
                    self._check_time(deadline)
                    uploads.append(upload)
            if over_budget and not objects and not uploads:
                raise CapacityExceeded("Orphan verification exceeds its byte limit.")
            payload = OrphanPlanPayload(
                plan_id=uuid4(),
                installation_id=self.repository.installation_id(connection),
                owner_id=principal.owner_id,
                store_scope_id=self.store.scope_id,
                created_at=created_at,
                cutoff_at=cutoff,
                grace_seconds=grace_seconds,
                attestation=attestation,
                registered_objects=self.repository.registered_count(connection),
                objects=tuple(objects),
                multipart=tuple(uploads),
            ).model_dump(mode="json")
            data = json_bytes({**payload, "sha256": content_hash(payload)})
            if len(data) > self.limits.max_plan_bytes:
                raise CapacityExceeded("The review plan exceeds its serialized byte limit.")
            plan = OrphanPlan.model_validate_json(data)
            self._check_time(deadline)
            self.repository.add_plan(connection, plan)
            return plan

    def get_plan(self, principal: Principal, plan_id: UUID) -> OrphanPlan:
        self.repository.database._admin(principal)
        with self.repository.database.connection() as connection:
            return self.repository.plan(connection, principal, plan_id)

    def export_plan(self, principal: Principal, plan_id: UUID, destination: Path) -> OrphanPlan:
        plan = self.get_plan(principal, plan_id)
        data = json_bytes(plan.model_dump(mode="json"))
        if len(data) > self.limits.max_plan_bytes:
            raise CapacityExceeded("The review plan exceeds its serialized byte limit.")
        write_new_file(destination, data, sync_contents=True)
        return plan

    def apply(
        self,
        principal: Principal,
        plan_id: UUID,
        *,
        expected_sha256: str,
        attestation: ServicesStoppedAttestation,
    ) -> CleanupReceipt:
        deadline = self._deadline()
        with self.repository.maintenance(principal, attestation) as connection:
            with self.repository.quiescent_transaction(
                connection, maximum_idle_seconds=self.limits.max_wall_seconds
            ):
                # Deletion can start as soon as the fence transaction acknowledges its commit.
                connection.execute("SET LOCAL synchronous_commit=on")
                plan = self.repository.plan(connection, principal, plan_id)
                if expected_sha256 != plan.sha256:
                    raise Conflict("The supplied review digest does not identify this orphan plan.")
                self._check_plan(connection, plan)
                if plan.multipart and self.repository.protected_keys(
                    connection, tuple(item.key for item in plan.multipart)
                ):
                    raise Conflict("A multipart candidate became registered; create a fresh plan.")
                self.repository.fence(connection, plan)
                self._check_time(deadline)
            # The transaction above MUST commit before any external deletion.
            # Registration inserts every ObjectInfo; the SQL trigger fences its
            # exact version before an external object can be deleted.
            successful = {
                identity: status
                for identity, status in self.repository.latest_statuses(connection, plan_id).items()
                if _completed_candidate(identity[0], status)
            }
            acknowledged: dict[tuple[str, str, str], CleanupStatus] = {}
            for item in plan.objects:
                self._check_time(deadline)
                info = item.object
                if ("object", info.key, info.version_id) in successful:
                    continue
                if self.repository.protected(connection, info.key):
                    status: CleanupStatus = "protected"
                else:
                    try:
                        current = self.store.stat_version(info.key, info.version_id)
                        if current != info:
                            raise ObjectConflictError("A reviewed object has changed.")
                        self._check_time(deadline)
                        self.store.delete_version(info)
                        acknowledged[("object", info.key, info.version_id)] = "deleted"
                        continue
                    except FileNotFoundError:
                        acknowledged[("object", info.key, info.version_id)] = "already_missing"
                        continue
                    except CapacityExceeded:
                        raise
                    except ObjectConflictError, ObjectIntegrityError:
                        status = "changed"
                    except OSError, ValueError:
                        status = "failed"
                self.repository.append_event(
                    connection,
                    plan_id,
                    kind="object",
                    key=info.key,
                    identity=info.version_id,
                    status=status,
                )
            for upload in plan.multipart:
                self._check_time(deadline)
                if ("multipart", upload.key, upload.upload_id) in successful:
                    continue
                if self.repository.protected(connection, upload.key):
                    status = "protected"
                else:
                    try:
                        self.store.abort_multipart(upload, initiated_before=plan.cutoff_at)
                        acknowledged[("multipart", upload.key, upload.upload_id)] = "mpu_aborted"
                        continue
                    except FileNotFoundError:
                        acknowledged[("multipart", upload.key, upload.upload_id)] = (
                            "mpu_already_missing"
                        )
                        continue
                    except ObjectConflictError, ObjectIntegrityError:
                        status = "mpu_changed"
                    except OSError, ValueError:
                        status = "mpu_failed"
                self.repository.append_event(
                    connection,
                    plan_id,
                    kind="multipart",
                    key=upload.key,
                    identity=upload.upload_id,
                    status=status,
                )
            # Reconcile quota only after deletion has finished, with every writer
            # still stopped. A key with any remaining version or multipart upload
            # remains charged. Database registration always wins over inventory.
            inventory = self.store.inventory()
            multipart = self.store.list_multipart_uploads()
            self._check_time(deadline)
            present = {("object", item.key, item.version_id) for item in inventory}
            present.update(("multipart", item.key, item.upload_id) for item in multipart)
            # Older receipts could record success as soon as a provider acknowledged removal.
            for candidate in successful.keys() & present:
                if successful[candidate] != "protected":
                    acknowledged[candidate] = successful[candidate]
            for (kind, key, identity), status in acknowledged.items():
                if (kind, key, identity) in present:
                    status = "failed" if kind == "object" else "mpu_failed"
                self.repository.append_event(
                    connection, plan_id, kind=kind, key=key, identity=identity, status=status
                )
            # Local staging names do not identify their eventual destination.
            # Until they are gone, no absent reservation is provably unused.
            if not any(item.upload_id.startswith("local-temporary-v1:") for item in multipart):
                with self.repository.quiescent_transaction(
                    connection, maximum_idle_seconds=self.limits.max_wall_seconds
                ):
                    release_absent_reservations(
                        connection,
                        frozenset(item.key for item in inventory if not item.is_delete_marker)
                        | frozenset(item.key for item in multipart),
                        created_before=plan.cutoff_at,
                        checkpoint=lambda: self._check_time(deadline),
                    )
            return self._receipt(connection, plan)

    def _receipt(
        self,
        connection: Connection,
        plan: OrphanPlan,
        *,
        after_event_id: int = 0,
        limit: int = 1000,
    ) -> CleanupReceipt:
        events, cursor = self.repository.events(
            connection, plan.plan_id, after_event_id=after_event_id, limit=limit
        )
        latest = self.repository.latest_statuses(connection, plan.plan_id)
        candidates = {("object", item.object.key, item.object.version_id) for item in plan.objects}
        candidates.update(("multipart", item.key, item.upload_id) for item in plan.multipart)
        return CleanupReceipt(
            plan_id=plan.plan_id,
            plan_sha256=plan.sha256,
            installation_id=plan.installation_id,
            store_scope_id=plan.store_scope_id,
            inspected_at=self.clock(),
            events=events,
            next_after_event_id=cursor,
            complete=candidates == latest.keys()
            and all(_completed_candidate(kind, status) for (kind, _, _), status in latest.items()),
        )

    def get_receipt(
        self, principal: Principal, plan_id: UUID, *, after_event_id: int = 0, limit: int = 1000
    ) -> CleanupReceipt:
        self.repository.database._admin(principal)
        with self.repository.database.connection() as connection:
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            plan = self.repository.plan(connection, principal, plan_id)
            return self._receipt(connection, plan, after_event_id=after_event_id, limit=limit)
