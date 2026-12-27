"""Coordinate offline archives while services are stopped and storage is exclusive."""

import hashlib
import os
import stat
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

import psycopg
from pydantic import SecretStr, ValidationError

from regimex.application.recovery_objects import transfer_objects
from regimex.infrastructure.maintenance import (
    ServicesStoppedAttestation,
)
from regimex.infrastructure.object_store import LocalObjectStore, ObjectInfo, ObjectStore
from regimex.infrastructure.postgres_schema import archive_schema
from regimex.infrastructure.recovery_database import RecoveryDatabase
from regimex.infrastructure.s3_object_store import S3ObjectStore
from regimex.json_input import parse_record
from regimex.recovery_contracts import (
    RECOVERY_REVISION,
    BackupManifest,
    BackupResult,
    PostgresTools,
    RecoveryLimits,
    RestoreReceipt,
)
from regimex.recovery_deadline import check_deadline
from regimex.storage import json_bytes, write_new_file

_DEFAULT_LIMITS = RecoveryLimits()


def _safe_recovery[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    @wraps(function)
    def checked(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return function(*args, **kwargs)
        except ValidationError:
            raise ValueError("Recovery metadata failed schema validation.") from None
        except psycopg.Error:
            raise ValueError(
                "PostgreSQL recovery failed; the target must remain offline."
            ) from None

    return checked


def _attestation(value: ServicesStoppedAttestation) -> ServicesStoppedAttestation:
    result = ServicesStoppedAttestation.checked_copy(value)
    if result.stopped_at > datetime.now(UTC):
        raise ValueError("The stopped-services attestation cannot come from the future.")
    return result


def _stream_digest(stream: BinaryIO, deadline: float) -> str:
    checksum_value = hashlib.sha256()
    while block := stream.read(1024 * 1024):
        check_deadline(deadline)
        checksum_value.update(block)
    check_deadline(deadline)
    return checksum_value.hexdigest()


def checksum(path: Path, *, deadline: float) -> str:
    with path.open("rb") as stream:
        return _stream_digest(stream, deadline)


def verified_file(path: Path, *, maximum: int, size: int, sha256: str, deadline: float) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size != size or size > maximum:
            raise ValueError("A backup member is not a bounded regular file of the recorded size.")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            actual = _stream_digest(stream, deadline)
        after = os.fstat(descriptor)
        if actual != sha256 or (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        ) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("A backup member failed its immutable byte check.")
    finally:
        os.close(descriptor)


def _read(path: Path, maximum: int) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("Backup members must be regular files.")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            data = stream.read(maximum + 1)
        if len(data) > maximum:
            raise ValueError("A backup member exceeds its byte limit.")
        return data
    finally:
        os.close(descriptor)


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@_safe_recovery
def backup_service(
    database_dsn: SecretStr,
    schema: str,
    store: ObjectStore,
    destination: Path,
    *,
    tools: PostgresTools,
    attestation: ServicesStoppedAttestation,
    limits: RecoveryLimits = _DEFAULT_LIMITS,
) -> BackupResult:
    schema = archive_schema(schema)
    deadline = time.monotonic() + limits.timeout_seconds
    attestation = _attestation(attestation)
    if isinstance(
        store, (LocalObjectStore, S3ObjectStore)
    ) and destination.resolve().is_relative_to(store.root.resolve()):
        raise ValueError("A backup directory must be outside the storage adapter's directory.")
    if destination.exists() or destination.is_symlink():
        raise ValueError("A backup destination must be new; existing paths are never overwritten.")
    destination.mkdir(mode=0o700)
    (destination / "objects").mkdir(mode=0o700)
    dump = destination / "database.dump"
    # pg_dump opens the file itself; restrict access before it writes.
    descriptor = os.open(dump, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    database = RecoveryDatabase(database_dsn, tools, limits, deadline)
    with database.backup_snapshot(schema, dump, revision=RECOVERY_REVISION) as snapshot:
        transfer_objects("backup", store, snapshot.objects, destination, deadline=deadline)
    manifest = BackupManifest(
        backup_id=uuid4(),
        schema_name=schema,
        migration_revision=RECOVERY_REVISION,
        created_at=datetime.now(UTC),
        attestation=attestation,
        postgres_version=snapshot.postgres_version,
        dump_tool_version=snapshot.dump_tool_version,
        dump_size_bytes=dump.stat().st_size,
        dump_sha256=checksum(dump, deadline=deadline),
        objects=snapshot.objects,
        tables=snapshot.tables,
        evidence_timezone="UTC",
        evidence_documents="stored",
        source_maintenance_identity=snapshot.source_identity,
    )
    data = json_bytes(manifest.model_dump(mode="json"))
    if len(data) > limits.max_manifest_bytes:
        raise ValueError("The backup manifest exceeds its byte limit.")
    check_deadline(deadline)
    with dump.open("rb") as stream:
        os.fsync(stream.fileno())
    # Publish the manifest only after the archive data it identifies is durable.
    for directory in (destination / "objects", destination, destination.parent):
        _sync_directory(directory)
    check_deadline(deadline)
    write_new_file(destination / "manifest.json", data, sync_contents=True)
    _sync_directory(destination)
    return BackupResult(manifest=manifest, manifest_sha256=hashlib.sha256(data).hexdigest())


@_safe_recovery
def restore_service(
    target_dsn: SecretStr,
    store: ObjectStore,
    backup: Path,
    *,
    expected_manifest_sha256: str,
    tools: PostgresTools,
    attestation: ServicesStoppedAttestation,
    limits: RecoveryLimits = _DEFAULT_LIMITS,
) -> RestoreReceipt:
    attestation = _attestation(attestation)
    deadline = time.monotonic() + limits.timeout_seconds
    if (backup / "objects").is_symlink():
        raise ValueError("The archive object directory cannot be a symbolic link.")
    data = _read(backup / "manifest.json", limits.max_manifest_bytes)
    if hashlib.sha256(data).hexdigest() != expected_manifest_sha256:
        raise ValueError("The backup manifest differs from the trusted external digest.")
    manifest = parse_record(data, BackupManifest)
    if any(table.rows > limits.max_rows_per_table for table in manifest.tables.values()):
        raise ValueError("A database table exceeds its recovery row limit.")
    if (
        len(manifest.objects) > limits.max_objects
        or sum(item.size_bytes for item in manifest.objects) > limits.max_total_object_bytes
    ):
        raise ValueError("Backup object inventory exceeds restore limits.")
    if any(item.size_bytes > store.max_object_bytes for item in manifest.objects) or (
        sum(item.size_bytes for item in manifest.objects) > store.max_total_bytes
    ):
        raise ValueError("Backup objects exceed the target store's configured capacity.")
    if isinstance(store, S3ObjectStore):
        if len(manifest.objects) > store.config.max_inventory_entries:
            raise ValueError("The target S3 inventory cannot hold all backup objects.")
        for item in manifest.objects:
            store._full_key(item.key)
    dump = backup / "database.dump"
    verified_file(
        dump,
        maximum=limits.max_dump_bytes,
        size=manifest.dump_size_bytes,
        sha256=manifest.dump_sha256,
        deadline=deadline,
    )
    # Several logical objects can use the same content-addressed archive member.
    for digest, size in dict.fromkeys((item.sha256, item.size_bytes) for item in manifest.objects):
        verified_file(
            backup / "objects" / digest,
            maximum=limits.max_total_object_bytes,
            size=size,
            sha256=digest,
            deadline=deadline,
        )

    def check_empty() -> None:
        transfer_objects("check_empty", store, (), backup, deadline=deadline)

    def restore_objects() -> dict[str, ObjectInfo]:
        return transfer_objects("restore", store, manifest.objects, backup, deadline=deadline)

    database = RecoveryDatabase(target_dsn, tools, limits, deadline)
    return database.restore(
        BackupResult(manifest=manifest, manifest_sha256=expected_manifest_sha256),
        dump,
        attestation=attestation,
        check_empty=check_empty,
        restore_objects=restore_objects,
    )
