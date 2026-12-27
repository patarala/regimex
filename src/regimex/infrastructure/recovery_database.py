"""Coordinate a consistent PostgreSQL archive with an offline object transfer."""

import hashlib
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import psycopg
from pydantic import SecretStr

from regimex.infrastructure import postgres_archive
from regimex.infrastructure.benchmark_journal import audit_registry
from regimex.infrastructure.maintenance import (
    Connection,
    ServicesStoppedAttestation,
    maintenance_lock,
    quiescent_transaction,
)
from regimex.infrastructure.object_store import ObjectInfo
from regimex.infrastructure.postgres_schema import has_revision
from regimex.infrastructure.recovery_evidence import rotate_generations, table_evidence
from regimex.recovery_contracts import (
    BackupManifest,
    BackupResult,
    MaintenanceIdentity,
    PostgresTools,
    RecoveryLimits,
    RestoreReceipt,
    TableEvidence,
)
from regimex.recovery_deadline import check_deadline
from regimex.storage import json_bytes


def _first(connection: Connection, query: str) -> object:
    row = connection.execute(query).fetchone()
    if row is None:
        raise ValueError("Required recovery metadata is absent.")
    return row[0]


def _wait_for_restore_guard(connection: Connection, *, deadline: float) -> None:
    # pg_restore uses a separate session that can acknowledge an asynchronous
    # commit. Its closed guard must survive a crash before any object is copied.
    # Capture one position so writes to other databases cannot move the target.
    position = _first(connection, "SELECT pg_catalog.pg_current_wal_insert_lsn()::text")
    while connection.execute(
        "SELECT pg_catalog.pg_current_wal_flush_lsn() >= %s::pg_lsn", (position,)
    ).fetchone() != (True,):
        check_deadline(deadline)
        time.sleep(max(0, min(0.05, deadline - time.monotonic())))


def _maintenance_identity(connection: Connection) -> MaintenanceIdentity:
    return MaintenanceIdentity.model_validate_json(
        json_bytes(
            _first(
                connection, "SELECT to_jsonb(t) FROM regimex_maintenance_identity t WHERE singleton"
            )
        )
    )


def _object_inventory(connection: Connection, limits: RecoveryLimits) -> tuple[ObjectInfo, ...]:
    rows = connection.execute(
        "SELECT document FROM regimex_objects ORDER BY object_key LIMIT %s",
        (limits.max_objects + 1,),
    ).fetchall()
    if len(rows) > limits.max_objects:
        raise ValueError("The backup exceeds its object-count limit.")
    objects = tuple(ObjectInfo.model_validate(row[0]) for row in rows)
    if sum(info.size_bytes for info in objects) > limits.max_total_object_bytes:
        raise ValueError("Registered objects exceed the backup byte limit.")
    return objects


def _verify_restored_rows(
    connection: Connection,
    manifest: BackupManifest,
    objects: dict[str, ObjectInfo],
    limits: RecoveryLimits,
    deadline: float,
    *,
    added_claims: frozenset[tuple[str, str]] = frozenset(),
) -> None:
    current = table_evidence(
        connection,
        manifest.schema_name,
        objects,
        limits,
        expected_revision=manifest.migration_revision,
        added_claims=added_claims,
        pending_restore=True,
        preserve_fields=manifest.evidence_documents == "stored",
        deadline=deadline,
    )
    if current != manifest.tables:
        raise ValueError("The restored database archive differs from its pinned logical rows.")


@dataclass(frozen=True, slots=True)
class BackupSnapshot:
    objects: tuple[ObjectInfo, ...]
    tables: dict[str, TableEvidence]
    source_identity: MaintenanceIdentity
    postgres_version: str
    dump_tool_version: str


@dataclass(frozen=True, slots=True)
class RecoveryDatabase:
    dsn: SecretStr
    tools: PostgresTools
    limits: RecoveryLimits
    deadline: float

    @contextmanager
    def _locked_session(self, schema: str) -> Iterator[Connection]:
        check_deadline(self.deadline)
        with psycopg.connect(
            self.dsn.get_secret_value(), connect_timeout=5, autocommit=True
        ) as connection:
            maintenance_lock(connection, schema)
            yield connection

    @contextmanager
    def backup_snapshot(
        self, schema: str, dump: Path, *, revision: str
    ) -> Iterator[BackupSnapshot]:
        """Hold the same snapshot and locks across pg_dump and the object copy."""
        with (
            self._locked_session(schema) as connection,
            quiescent_transaction(connection, schema=schema, maximum_idle_seconds=0),
        ):
            if not has_revision(connection, revision):
                raise ValueError("Offline recovery requires the current database schema revision.")
            if connection.execute(
                "SELECT singleton,ready FROM regimex_restore_state"
            ).fetchall() != [(True, True)]:
                raise ValueError("The source database has no completed restore guard.")
            objects = _object_inventory(connection, self.limits)
            connection.execute("SET LOCAL TIME ZONE 'UTC'")
            tables = table_evidence(
                connection,
                schema,
                {info.key: info for info in objects},
                self.limits,
                expected_revision=revision,
                deadline=self.deadline,
            )
            audit_registry(
                connection,
                verify_checkpoint=revision >= "0020_benchmark_checkpoint",
                progress=lambda: check_deadline(self.deadline),
            )
            source_identity = _maintenance_identity(connection)
            snapshot = _first(connection, "SELECT pg_export_snapshot()")
            if not isinstance(snapshot, str):
                raise ValueError("PostgreSQL did not return a snapshot identifier.")
            version, tool_version = postgres_archive.dump_snapshot(
                connection,
                self.dsn,
                schema,
                snapshot,
                dump,
                tools=self.tools,
                limits=self.limits,
                deadline=self.deadline,
            )
            yield BackupSnapshot(objects, tables, source_identity, version, tool_version)

    def restore(
        self,
        backup: BackupResult,
        dump: Path,
        *,
        attestation: ServicesStoppedAttestation,
        check_empty: Callable[[], None],
        restore_objects: Callable[[], dict[str, ObjectInfo]],
    ) -> RestoreReceipt:
        """Keep the target closed until the copied rows and new generations agree."""
        schema = backup.manifest.schema_name
        with self._locked_session(schema) as connection:
            postgres_archive.check_restore_target(
                connection,
                self.dsn,
                self.tools,
                backup.manifest,
                deadline=self.deadline,
                metadata_limit=self.limits.max_manifest_bytes,
            )
            check_empty()
            postgres_archive.restore_closed_archive(
                connection,
                self.dsn,
                schema,
                dump,
                tools=self.tools,
                limits=self.limits,
                deadline=self.deadline,
            )
            _wait_for_restore_guard(connection, deadline=self.deadline)
            with quiescent_transaction(connection, schema=schema, maximum_idle_seconds=0):
                return self._finish_restore(connection, backup, attestation, restore_objects)

    def _finish_restore(
        self,
        connection: Connection,
        backup: BackupResult,
        attestation: ServicesStoppedAttestation,
        restore_objects: Callable[[], dict[str, ObjectInfo]],
    ) -> RestoreReceipt:
        manifest = backup.manifest
        old = {info.key: info for info in manifest.objects}
        # A receipt promises that readiness and the new object generations
        # will survive a PostgreSQL restart.
        connection.execute("SET LOCAL synchronous_commit=on")
        if manifest.evidence_timezone == "UTC":
            connection.execute("SET LOCAL TIME ZONE 'UTC'")
        _verify_restored_rows(connection, manifest, old, self.limits, self.deadline)
        audit_registry(
            connection,
            verify_checkpoint=manifest.migration_revision >= "0020_benchmark_checkpoint",
            progress=lambda: check_deadline(self.deadline),
        )
        current_identity = _maintenance_identity(connection)
        if current_identity != manifest.source_maintenance_identity:
            raise ValueError("The copied maintenance identity differs from the backup.")

        replacements = restore_objects()
        new_installation = uuid4()
        connection.execute(
            """
            UPDATE regimex_maintenance_identity
            SET installation_id = %s, created_at = now(),
                restored_from_installation_id = %s, restored_from_backup_sha256 = %s
            WHERE singleton
            """,
            (new_installation, current_identity.installation_id, backup.manifest_sha256),
        )
        added_claims = rotate_generations(connection, old, replacements, deadline=self.deadline)
        _verify_restored_rows(
            connection,
            manifest,
            replacements,
            self.limits,
            self.deadline,
            added_claims=added_claims,
        )
        receipt = RestoreReceipt(
            backup_id=manifest.backup_id,
            backup_manifest_sha256=backup.manifest_sha256,
            restored_at=datetime.now(UTC),
            attestation=attestation,
            schema_name=manifest.schema_name,
            object_count=len(replacements),
            changed_versions=sum(
                old[key].version_id != value.version_id for key, value in replacements.items()
            ),
            table_evidence=manifest.tables,
            new_installation_id=new_installation,
            new_registered_claims=len(added_claims),
            new_claims_sha256=hashlib.sha256(json_bytes(sorted(added_claims))).hexdigest()
            if added_claims
            else None,
        )
        check_deadline(self.deadline)
        connection.execute("INSERT INTO regimex_restore_state(singleton,ready) VALUES (true,true)")
        return receipt
