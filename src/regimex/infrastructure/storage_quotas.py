"""Durable object reservations shared by API processes and workers.

An upload is charged before touching storage. Failed and interrupted uploads
remain charged: their bytes might exist even when the caller saw an error.
Only offline maintenance with a complete inventory can release absent objects.
"""

from collections.abc import Callable, Mapping
from datetime import datetime
from decimal import Decimal
from itertools import batched
from typing import TYPE_CHECKING, NamedTuple, cast
from uuid import UUID, uuid4

from regimex.infrastructure.object_store import ObjectInfo
from regimex.service_contracts import Conflict, NotFound, Principal
from regimex.storage_contracts import StorageQuotaExceeded, StorageUsage

if TYPE_CHECKING:
    from regimex.infrastructure.database import DatabaseRepository
    from regimex.infrastructure.read_sessions import Connection, ReadQuery, Row


class _Reservation(NamedTuple):
    object_key: str
    owner_id: str
    source_id: str
    integration_id: UUID | None
    sha256: str
    size_bytes: int

    @classmethod
    def for_object(
        cls, connection: Connection, owner_id: str, source_id: str, info: ObjectInfo
    ) -> _Reservation:
        row = connection.execute(
            """
            SELECT i.integration_id
            FROM regimex_integrations i
            WHERE i.source_namespace = %(source)s
              AND (i.owner_id = %(owner)s OR EXISTS (
                  SELECT 1 FROM regimex_integration_subjects s
                  WHERE s.integration_owner_id = i.owner_id
                    AND s.source_namespace = i.source_namespace
                    AND s.effective_owner_id = %(owner)s
              ))
            """,
            {"source": source_id, "owner": owner_id},
        ).fetchone()
        integration = None if row is None else cast(UUID, row[0])
        return cls(info.key, owner_id, source_id, integration, info.sha256, info.size_bytes)

    def stored(self, connection: Connection) -> Row | None:
        return connection.execute(
            """
            SELECT object_key, owner_id, source_id, integration_id, sha256, size_bytes
            FROM regimex_storage_reservations
            WHERE object_key = %s
            """,
            (self.object_key,),
        ).fetchone()

    def verify(self, row: Row | None) -> None:
        if row != self:
            raise Conflict("The object key already has a different storage reservation.")

    def record(self, connection: Connection) -> None:
        row = connection.execute(
            """
            INSERT INTO regimex_storage_reservations
                (object_key, owner_id, source_id, integration_id, sha256, size_bytes)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (object_key) DO NOTHING
            RETURNING object_key, owner_id, source_id, integration_id, sha256, size_bytes
            """,
            self,
        ).fetchone()
        # A concurrent insert can commit after this statement took its snapshot.
        self.verify(self.stored(connection) if row is None else row)


def record_owned_object(
    connection: Connection, owner_id: str, source_id: str, info: ObjectInfo
) -> None:
    """Verify an earlier charge or register a trusted import in the visibility transaction."""
    _Reservation.for_object(connection, owner_id, source_id, info).record(connection)


class StorageQuotaRepository:
    def __init__(
        self,
        database: DatabaseRepository,
        *,
        max_owner_storage_bytes: int = 1024**3,
        max_integration_storage_bytes: int = 2 * 1024**3,
    ) -> None:
        if (
            any(
                type(value) is not int or not 1 <= value <= 2**63 - 1
                for value in (max_owner_storage_bytes, max_integration_storage_bytes)
            )
            or max_owner_storage_bytes > max_integration_storage_bytes
        ):
            raise ValueError("Storage limits must be positive, with owner <= connection.")
        self.database = database
        self.max_owner_storage_bytes = max_owner_storage_bytes
        self.max_integration_storage_bytes = max_integration_storage_bytes

    @staticmethod
    def _usage_query(
        identity: str | UUID,
        maximum: int,
        *,
        integration: bool = False,
    ) -> ReadQuery[StorageUsage]:
        from regimex.infrastructure.read_sessions import ReadQuery

        field = "integration_id" if integration else "owner_id"
        sql = f"""
            SELECT COALESCE(sum(r.size_bytes) FILTER (WHERE o.object_key IS NOT NULL), 0),
                   COALESCE(sum(r.size_bytes) FILTER (WHERE o.object_key IS NULL), 0)
            FROM regimex_storage_reservations r
            LEFT JOIN regimex_objects o ON o.object_key = r.object_key
            WHERE r.{field} = %s
        """

        def decode(rows: list[Row]) -> StorageUsage:
            (row,) = rows
            used, reserved = int(cast(Decimal, row[0])), int(cast(Decimal, row[1]))
            return StorageUsage(
                used_bytes=used,
                reserved_bytes=reserved,
                limit_bytes=maximum,
                available_bytes=max(0, maximum - used - reserved),
            )

        return ReadQuery(sql, (identity,), decode)

    def owner_usage(self, principal: Principal) -> StorageUsage:
        with self.database.read_connection(autocommit=True) as connection:
            return self.owner_usage_query(principal).fetch(connection)

    def owner_usage_query(self, principal: Principal) -> ReadQuery[StorageUsage]:
        return self._usage_query(principal.owner_id, self.max_owner_storage_bytes)

    def integration_usage(self, principal: Principal, integration_id: UUID) -> StorageUsage:
        principal.require_admin()
        with self.database.read_connection() as connection:
            if (
                connection.execute(
                    "SELECT 1 FROM regimex_integrations WHERE integration_id=%s", (integration_id,)
                ).fetchone()
                is None
            ):
                raise NotFound()
            return self._usage_query(
                integration_id, self.max_integration_storage_bytes, integration=True
            ).fetch(connection)

    def check_generated_snapshots(self, owner_id: str, sizes_by_sha256: Mapping[str, int]) -> None:
        """Check the projected owner charge without reserving unattempted uploads.

        Generated snapshots reuse canonical bytes across retries and datasets.
        Count both committed and pending reservations from the same database
        snapshot. Each upload still checks its exact key under the owner lock.
        """
        with self.database.read_connection(autocommit=True) as connection:
            row = connection.execute(
                "SELECT COALESCE(sum(size_bytes),0), "
                "array_agg(DISTINCT sha256) FILTER (WHERE sha256=ANY(%s)) "
                "FROM regimex_storage_reservations WHERE owner_id=%s",
                (list(sizes_by_sha256), owner_id),
            ).fetchone()
        assert row is not None
        available = max(0, self.max_owner_storage_bytes - int(cast(Decimal, row[0])))
        covered = set(cast(list[str] | None, row[1]) or ())
        required = sum(size for sha, size in sizes_by_sha256.items() if sha not in covered)
        if required > available:
            raise StorageQuotaExceeded()

    def reserve(
        self,
        owner_id: str,
        source_id: str,
        info: ObjectInfo,
        *,
        principal: Principal | None = None,
        upload_session: Connection | None = None,
    ) -> None:
        """Commit a durable charge before the storage provider receives any bytes."""
        with self.database.upload_transaction(upload_session) as connection:
            from regimex.infrastructure.resource_lifecycle import require_object_key

            require_object_key(connection, info.key)
            reservation = _Reservation.for_object(connection, owner_id, source_id, info)
            integration_id = reservation.integration_id
            if principal is not None and principal.role == "integration":
                from regimex.infrastructure.integration_limits import lock_integration
                from regimex.infrastructure.integration_repository import require_integration

                if principal.owner_id != owner_id or principal.integration_id != integration_id:
                    raise Conflict("The storage owner differs from the authenticated connection.")
                lock_integration(self.database, connection, principal)
                require_integration(connection, principal)
            if integration_id is not None:
                self.database._lock(connection, f"storage-integration:{integration_id}")
            self.database._lock(connection, f"storage-owner:{owner_id}")
            self.database._lock(connection, f"storage-object:{info.key}")
            existing = reservation.stored(connection)
            if existing is not None:
                reservation.verify(existing)
                return
            self._require_capacity(connection, reservation)
            # A provider upload can outlive a database crash immediately after this commit.
            connection.execute("SET LOCAL synchronous_commit=on")
            reservation.record(connection)

    def _require_capacity(self, connection: Connection, reservation: _Reservation) -> None:
        # Both registered and pending objects count. Only the usage display needs
        # to join the object ledger to distinguish them.
        row = connection.execute(
            """
            SELECT
              (SELECT COALESCE(sum(size_bytes), 0)
               FROM regimex_storage_reservations WHERE owner_id = %s),
              (SELECT COALESCE(sum(size_bytes), 0)
               FROM regimex_storage_reservations WHERE integration_id = %s)
            """,
            (reservation.owner_id, reservation.integration_id),
        ).fetchone()
        assert row is not None
        owner_bytes, integration_bytes = cast(tuple[Decimal, Decimal], row)
        if reservation.size_bytes > max(0, self.max_owner_storage_bytes - int(owner_bytes)):
            raise StorageQuotaExceeded()
        if reservation.size_bytes > max(
            0, self.max_integration_storage_bytes - int(integration_bytes)
        ):
            raise StorageQuotaExceeded(integration=True)


def release_absent_reservations(
    connection: Connection,
    existing_keys: frozenset[str],
    *,
    created_before: datetime,
    checkpoint: Callable[[], None] | None = None,
) -> int:
    """Use only under offline maintenance after a complete object/MPU inventory.

    Registered objects remain charged even if missing from a damaged store. The
    grace cutoff keeps a recent failed upload available for an idempotent retry.
    """
    released = 0
    with connection.cursor(name="orphan_reservations_" + uuid4().hex) as cursor:
        cursor.itersize = 1000
        cursor.execute(
            "SELECT r.object_key FROM regimex_storage_reservations r WHERE created_at<%s "
            "AND NOT EXISTS (SELECT 1 FROM regimex_objects o WHERE o.object_key=r.object_key) "
            # A provider PUT can still complete after its database session was lost.
            "AND NOT EXISTS (SELECT 1 FROM regimex_s3_pending_writes w "
            "WHERE w.object_key=r.object_key) "
            "AND NOT EXISTS (SELECT 1 FROM regimex_deletion_objects d "
            "WHERE d.object_key=r.object_key AND d.state='pending')",
            (created_before,),
        )
        for page in batched(cursor, 1000, strict=False):
            if checkpoint is not None:
                checkpoint()
            absent = [key for (key,) in page if key not in existing_keys]
            if absent:
                released += connection.execute(
                    "DELETE FROM regimex_storage_reservations WHERE object_key=ANY(%s)", (absent,)
                ).rowcount
    if checkpoint is not None:
        checkpoint()
    return released
