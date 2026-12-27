"""PostgreSQL maintenance authority, immutable plans and deletion fencing."""

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from typing import cast
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from regimex.infrastructure.database import DatabaseRepository
from regimex.infrastructure.maintenance import (
    ServicesStoppedAttestation,
    maintenance_lock,
    maintenance_unlock,
    quiescent_transaction,
)
from regimex.retention_contracts import CleanupEvent, CleanupStatus, OrphanPlan
from regimex.service_contracts import Conflict, NotFound, Principal
from regimex.storage import json_bytes

Connection = psycopg.Connection[tuple[object, ...]]


class RetentionRepository:
    def __init__(self, database: DatabaseRepository) -> None:
        self.database = database

    @contextmanager
    def maintenance(
        self, principal: Principal, attestation: ServicesStoppedAttestation
    ) -> Iterator[Connection]:
        principal.require_admin()
        attestation = ServicesStoppedAttestation.checked_copy(attestation)
        if attestation.stopped_at > datetime.now(UTC):
            raise Conflict("A stopped-services assertion cannot come from the future.")
        with self.database.connection() as connection:
            connection.autocommit = True
            connection.execute("SET application_name='regimex-offline-maintenance'")
            maintenance_lock(connection, self.database.schema)
            try:
                yield connection
            finally:
                with suppress(psycopg.Error):
                    maintenance_unlock(connection, self.database.schema)

    @staticmethod
    @contextmanager
    def quiescent_transaction(
        connection: Connection, *, maximum_idle_seconds: int
    ) -> Iterator[None]:
        with quiescent_transaction(connection, maximum_idle_seconds=maximum_idle_seconds):
            yield

    @staticmethod
    def installation_id(connection: Connection) -> UUID:
        row = connection.execute(
            "SELECT installation_id FROM regimex_maintenance_identity WHERE singleton"
        ).fetchone()
        if row is None:
            raise Conflict("Maintenance identity is not initialized.")
        return cast(UUID, row[0])

    @staticmethod
    def protected_keys(connection: Connection, candidates: tuple[str, ...]) -> frozenset[str]:
        # No age, publication or reachability heuristic permits collecting a
        # registered artifact. Older and otherwise unreferenced ledger rows stay.
        return frozenset(
            cast(str, row[0])
            for row in connection.execute(
                "SELECT object_key FROM regimex_objects WHERE object_key=ANY(%s) UNION ALL "
                "SELECT object_key FROM regimex_s3_pending_writes WHERE object_key=ANY(%s) "
                "UNION ALL "
                "SELECT object_key FROM regimex_deletion_objects "
                "WHERE state='pending' AND object_key=ANY(%s)",
                (list(candidates), list(candidates), list(candidates)),
            )
        )

    @staticmethod
    def registered_count(connection: Connection) -> int:
        row = connection.execute("SELECT count(*) FROM regimex_objects").fetchone()
        if row is None:
            raise Conflict("Object registration inventory is unavailable.")
        return cast(int, row[0])

    @staticmethod
    def protected(connection: Connection, key: str) -> bool:
        return key in RetentionRepository.protected_keys(connection, (key,))

    @staticmethod
    def add_plan(connection: Connection, plan: OrphanPlan) -> None:
        plan = OrphanPlan.checked_copy(plan)
        connection.execute(
            "INSERT INTO regimex_orphan_plans "
            "(plan_id,installation_id,owner_id,store_scope_id,sha256,document) "
            "VALUES (%s,%s,%s,%s,%s,%s)",
            (
                plan.plan_id,
                plan.installation_id,
                plan.owner_id,
                plan.store_scope_id,
                plan.sha256,
                Jsonb(plan.model_dump(mode="json")),
            ),
        )

    @staticmethod
    def plan(connection: Connection, principal: Principal, plan_id: UUID) -> OrphanPlan:
        principal.require_admin()
        row = connection.execute(
            "SELECT document,sha256,installation_id,store_scope_id FROM regimex_orphan_plans "
            "WHERE plan_id=%s AND owner_id=%s",
            (plan_id, principal.owner_id),
        ).fetchone()
        if row is None:
            raise NotFound()
        plan = OrphanPlan.model_validate_json(json_bytes(row[0]))
        if (plan.plan_id, plan.owner_id) != (plan_id, principal.owner_id) or (
            plan.sha256,
            plan.installation_id,
            plan.store_scope_id,
        ) != row[1:]:
            raise Conflict("The stored orphan plan differs from its review digest.")
        return plan

    @staticmethod
    def fence(connection: Connection, plan: OrphanPlan) -> None:
        # The following object deletion can outlive a database crash.
        connection.execute("SET LOCAL synchronous_commit=on")
        if not plan.objects:
            return
        objects = tuple(item.object for item in plan.objects)
        keys = [info.key for info in objects]
        versions = [info.version_id for info in objects]
        if RetentionRepository.protected_keys(connection, tuple(keys)):
            raise Conflict("An orphan candidate became registered; create a fresh review plan.")
        connection.execute(
            "INSERT INTO regimex_object_version_claims(object_key,version_id,state) "
            "SELECT key,version,'fenced' FROM unnest(%s::text[],%s::text[]) AS batch(key,version) "
            "ON CONFLICT (object_key,version_id) DO NOTHING",
            (keys, versions),
        )
        if connection.execute(
            "SELECT 1 FROM unnest(%s::text[],%s::text[]) batch(object_key,version_id) "
            "LEFT JOIN regimex_object_version_claims USING(object_key,version_id) "
            "WHERE state IS DISTINCT FROM 'fenced' LIMIT 1",
            (keys, versions),
        ).fetchone():
            raise Conflict("The object version has already been admitted by a writer.")
        batch = "unnest(%s::text[],%s::text[],%s::text[],%s::bigint[])"
        payload = (keys, versions, [i.sha256 for i in objects], [i.size_bytes for i in objects])
        connection.execute(
            "INSERT INTO regimex_object_delete_fences "
            "(object_key,version_id,sha256,size_bytes,plan_id,store_scope_id) "
            f"SELECT b.*,%s,%s FROM {batch} AS b "
            "ON CONFLICT (object_key,version_id) DO NOTHING",
            (plan.plan_id, plan.store_scope_id, *payload),
        )
        if connection.execute(
            f"SELECT 1 FROM {batch} AS b(object_key,version_id,digest,size) "
            "LEFT JOIN regimex_object_delete_fences f USING(object_key,version_id) "
            "WHERE (f.sha256,f.size_bytes,f.store_scope_id) IS DISTINCT FROM (b.digest,b.size,%s) "
            "LIMIT 1",
            (*payload, plan.store_scope_id),
        ).fetchone():
            raise Conflict("An object version has conflicting maintenance evidence.")

    @staticmethod
    def append_event(
        connection: Connection,
        plan_id: UUID,
        *,
        kind: str,
        key: str,
        identity: str,
        status: CleanupStatus,
    ) -> None:
        connection.execute(
            "INSERT INTO regimex_orphan_cleanup_events "
            "(plan_id,kind,object_key,identity,status) VALUES (%s,%s,%s,%s,%s)",
            (plan_id, kind, key, identity, status),
        )

    @staticmethod
    def latest_statuses(
        connection: Connection, plan_id: UUID
    ) -> dict[tuple[str, str, str], CleanupStatus]:
        rows = connection.execute(
            "SELECT DISTINCT ON (kind,object_key,identity) kind,object_key,identity,status "
            "FROM regimex_orphan_cleanup_events WHERE plan_id=%s "
            "ORDER BY kind,object_key,identity,event_id DESC",
            (plan_id,),
        )
        return {
            (cast(str, kind), cast(str, key), cast(str, identity)): cast(CleanupStatus, status)
            for kind, key, identity, status in rows
        }

    @staticmethod
    def events(
        connection: Connection, plan_id: UUID, *, after_event_id: int, limit: int
    ) -> tuple[tuple[CleanupEvent, ...], int | None]:
        if (
            type(after_event_id) is not int
            or after_event_id < 0
            or type(limit) is not int
            or not 1 <= limit <= 1000
        ):
            raise ValueError("Use a nonnegative event cursor and a page size between 1 and 1000.")
        rows = connection.execute(
            "SELECT event_id,kind,object_key,identity,status,occurred_at "
            "FROM regimex_orphan_cleanup_events WHERE plan_id=%s AND event_id>%s "
            "ORDER BY event_id LIMIT %s",
            (plan_id, after_event_id, limit + 1),
        ).fetchall()
        events = tuple(
            CleanupEvent.model_validate(
                {
                    "event_id": row[0],
                    "plan_id": plan_id,
                    "kind": row[1],
                    "key": row[2],
                    "identity": row[3],
                    "status": row[4],
                    "occurred_at": row[5],
                },
                strict=True,
            )
            for row in rows[:limit]
        )
        return events, events[-1].event_id if len(rows) > limit else None
