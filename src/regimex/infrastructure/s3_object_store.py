"""Immutable object storage with PostgreSQL admission and S3 version checks.

Authorize deletion against application references before calling this store.
The service owns the entire provider prefix and sends each reserved write once.
"""

import io
import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

from regimex.infrastructure.object_store import (
    ObjectCapacityError,
    ObjectConflictError,
    ObjectInfo,
    ObjectIntegrityError,
    _check_read_size,
)
from regimex.infrastructure.s3_config import S3Config, S3MultipartUpload, S3ObjectVersion
from regimex.infrastructure.s3_transfer import (
    _MAX_LIST_PAGES,
    S3Transfer,
    _CheckedUpload,
    _Client,
    _mapping,
    _rows,
    _string,
    _truncated,
    _version,
)

if TYPE_CHECKING:
    from regimex.infrastructure.maintenance import Connection, ServicesStoppedAttestation
    from regimex.infrastructure.s3_coordination import PendingWrite, S3Coordinator


_RECONCILE_BATCH_SIZE = 1000


@dataclass(frozen=True)
class WriteReconciliation:
    verified: int
    released_missing: int
    pending: int
    next_after: str | None


class S3ObjectStore(S3Transfer):
    """Version-pinned immutable payloads with explicit writer coordination."""

    def __init__(
        self,
        config: S3Config,
        *,
        max_object_bytes: int,
        max_total_bytes: int,
        coordinator: S3Coordinator,
    ) -> None:
        if coordinator is None:
            raise ValueError("S3 writes require PostgreSQL coordination")
        self.coordinator = coordinator
        super().__init__(config, max_object_bytes=max_object_bytes, max_total_bytes=max_total_bytes)

    def _reading(self, checkpoint: Callable[[], None] | None) -> AbstractContextManager[object]:
        return self._access(shared=True, checkpoint=checkpoint)

    @contextmanager
    def _access(
        self,
        *,
        shared: bool = False,
        key: str | None = None,
        checkpoint: Callable[[], None] | None = None,
        initialize: bool = False,
    ) -> Iterator[tuple[int, Connection]]:
        with self._locked_root(shared=shared, checkpoint=checkpoint) as root:
            limits = self.max_object_bytes, self.max_total_bytes, self.config.max_inventory_entries

            def inventory() -> tuple[S3ObjectVersion, ...]:
                return self._inventory(self._ready(), checkpoint=checkpoint)

            with self.coordinator.session(
                self.scope_id,
                limits,
                shared=shared,
                key=key,
                checkpoint=checkpoint,
                verify_namespace=inventory if initialize or key is not None else None,
            ) as connection:
                yield root, connection

    def check(self) -> None:
        """Probe configuration/versioning explicitly; construction performs no network I/O."""
        with self._access(shared=True):
            self._ready()

    def capacity_report(self) -> dict[str, int]:
        with self._access() as (_, db):
            versions = self._inventory(self._ready())
            self.coordinator.verify_transition(db, self.scope_id, versions)
            counts = dict(
                retained_versions=len(versions),
                retained_payload_bytes=sum(v.size_bytes for v in versions),
            )
            size, entries = self.coordinator.pending_usage(db, self.scope_id)
            counts.update(pending_writes=entries, reserved_payload_bytes=size)
            return counts

    def assert_empty_store(self) -> None:
        with self._access() as (root, db):
            if self.coordinator.pending_usage(db, self.scope_id)[1]:
                raise ObjectConflictError("Restore requires a prefix without pending S3 writes")
            self._check_empty(root)

    def put(
        self,
        key: str,
        source: Path,
        *,
        expected_sha256: str,
        checkpoint: Callable[[], None] | None = None,
        before_publish: Callable[[], None] | None = None,
    ) -> ObjectInfo:
        self._full_key(key)
        with (
            self._access(shared=True, key=key, checkpoint=checkpoint) as (root, db),
            self._staged_upload(
                root, source, expected_sha256, checkpoint, before_publish
            ) as staged,
        ):
            temporary, size = staged
            return self._put_reserved(
                db, self._ready(), key, temporary, size, expected_sha256, checkpoint
            )

    def _verify_pending(
        self,
        client: _Client,
        write: PendingWrite,
        info: ObjectInfo,
    ) -> None:
        head = self._request(
            lambda: client.head_object(
                Bucket=self.config.bucket,
                Key=self._full_key(write.key),
                VersionId=info.version_id,
            )
        )
        if (
            _version(head.get("VersionId")) != info.version_id
            or _mapping(head.get("Metadata")).get("regimex-write-id") != str(write.token)
            or (info.sha256, info.size_bytes) != (write.digest, write.size)
        ):
            raise ObjectIntegrityError("S3 version differs from the pending write token or payload")

    def _put_reserved(
        self,
        db: Connection,
        client: _Client,
        key: str,
        temporary: int,
        size: int,
        digest: str,
        checkpoint: Callable[[], None] | None,
    ) -> ObjectInfo:
        coordinator = self.coordinator
        pending = coordinator.pending(db, self.scope_id, key)
        try:
            existing = self._read(client, key, checkpoint=checkpoint)
        except FileNotFoundError:
            existing = None
        if pending is not None:
            if existing is None:
                raise ObjectConflictError(
                    "An earlier S3 write is unconfirmed; reconcile it after the provider drains"
                )
            self._verify_pending(client, pending, existing)
            coordinator.finish(db, self.scope_id, pending)
        if existing is not None:
            return self._same_payload(existing, size, digest)

        def usage() -> tuple[int, int]:
            versions = self._inventory(client, checkpoint=checkpoint)
            return sum(item.size_bytes for item in versions), len(versions)

        os.fsync(temporary)
        with _CheckedUpload(temporary, checkpoint) as upload:
            upload.seek(0)
            upload.check()
            write = coordinator.reserve(
                db,
                self.scope_id,
                key,
                digest,
                size,
                usage,
                byte_limit=self.max_total_bytes,
                entry_limit=self.config.max_inventory_entries,
                checkpoint=checkpoint,
            )
            # Commit the admission before sending bytes. Never resend this token: once
            # its version exists another node can conclusively recover a lost response.
            try:
                response = self._send_put(
                    client,
                    key,
                    upload,
                    size,
                    digest,
                    metadata={"regimex-write-id": str(write.token)},
                )
            except Exception:
                if upload.failure is not None:
                    raise upload.failure from None
                raise
            info = self._read(
                client, key, version_id=_version(response.get("VersionId")), checkpoint=checkpoint
            )
            self._verify_pending(client, write, info)
            coordinator.finish(db, self.scope_id, write)
            return info

    def stat_version(self, key: str, version_id: str) -> ObjectInfo:
        self._full_key(key)
        _version(version_id)
        with self._access(shared=True):
            return self._read(self._ready(), key, version_id=version_id)

    def read_bytes(self, expected: ObjectInfo) -> bytes:
        _check_read_size(expected.size_bytes, self.max_object_bytes)
        self._full_key(expected.key)
        with self._access(shared=True), io.BytesIO() as data:
            info = self._read(
                self._ready(), expected.key, write=data.write, materialized_size=expected.size_bytes
            )
            if info.version_id != expected.version_id:
                raise ObjectIntegrityError("object generation differs from its committed metadata")
            if info.sha256 != expected.sha256:
                raise ObjectIntegrityError("stored object differs from expected size or SHA-256")
            return data.getvalue()

    def delete(self, expected: ObjectInfo) -> None:
        expected = ObjectInfo.checked_copy(expected)
        self._full_key(expected.key)
        with self._access(initialize=True) as (_, db):
            self._require_settled(db, expected.key)
            client = self._ready()
            if self._read(client, expected.key) != expected:
                raise ObjectConflictError("conditional deletion received stale object information")
            self._delete_version(client, expected)

    def delete_version(self, expected: ObjectInfo) -> None:
        """Delete a verified orphan version after caller authorization/reference checks."""
        expected = ObjectInfo.checked_copy(expected)
        self._full_key(expected.key)
        with self._access(initialize=True) as (_, db):
            self._require_settled(db, expected.key)
            client = self._ready()
            if self._read(client, expected.key, version_id=expected.version_id) != expected:
                raise ObjectConflictError("version deletion received stale object information")
            self._delete_version(client, expected)

    def reconcile_pending_writes(
        self,
        attestation: ServicesStoppedAttestation,
        *,
        provider_drained: bool,
        after_key: str | None = None,
    ) -> WriteReconciliation:
        """Settle up to 1000 reservations in a quiesced deployment, without deleting objects."""
        from regimex.infrastructure.maintenance import (
            ServicesStoppedAttestation,
            maintenance_lock,
            quiescent_transaction,
        )

        attestation = ServicesStoppedAttestation.checked_copy(attestation)
        if attestation.stopped_at > datetime.now(UTC):
            raise ValueError("The stopped-services attestation cannot come from the future")
        coordinator = self.coordinator
        if after_key is not None:
            self._full_key(after_key)
        schema = coordinator.database.schema
        with self._access() as (_, db):
            maintenance_lock(db, schema)
            verified = missing = 0
            with quiescent_transaction(db, schema=schema):
                client = self._ready()
                keys = db.execute(
                    "SELECT object_key FROM regimex_s3_pending_writes WHERE scope_id=%s "
                    "AND object_key>%s ORDER BY object_key LIMIT %s",
                    (self.scope_id, after_key or "", _RECONCILE_BATCH_SIZE + 1),
                ).fetchall()
                page = keys[:_RECONCILE_BATCH_SIZE]
                for (raw_key,) in page:
                    key = cast(str, raw_key)
                    write = coordinator.pending(db, self.scope_id, key)
                    assert write is not None
                    try:
                        info = self._read(client, key)
                    except FileNotFoundError:
                        if not provider_drained:
                            continue
                        self._require_no_payload(client, key)
                        missing += 1
                    else:
                        self._verify_pending(client, write, info)
                        verified += 1
                    coordinator.finish(db, self.scope_id, write)
                remaining = db.execute(
                    "SELECT count(*) FROM regimex_s3_pending_writes WHERE scope_id=%s",
                    (self.scope_id,),
                ).fetchone()
                assert remaining is not None
            next_after = cast(str, page[-1][0]) if len(keys) > len(page) else None
            return WriteReconciliation(verified, missing, cast(int, remaining[0]), next_after)

    def _require_settled(self, db: Connection, key: str) -> None:
        if self.coordinator.pending(db, self.scope_id, key) is not None:
            raise ObjectConflictError("Reconcile the pending S3 write before deleting its key")

    def assert_payload_absent(self, key: str) -> None:
        self._full_key(key)
        with self._access(shared=True) as (_, db):
            self._require_settled(db, key)
            self._require_no_payload(self._ready(), key)

    def _require_no_payload(self, client: _Client, key: str) -> None:
        # A delete marker can hide retained payload generations from HEAD.
        full_key = self._full_key(key)
        arguments: dict[str, object] = {
            "Bucket": self.config.bucket,
            "Prefix": full_key,
            "MaxKeys": 1000,
        }
        seen: set[tuple[str, str]] = set()
        for _ in range(_MAX_LIST_PAGES):
            response = self._request(lambda: client.list_object_versions(**arguments))
            for field in ("Versions", "DeleteMarkers"):
                for row in _rows(response.get(field, [])):
                    found = _string(row.get("Key"), bound=1024)
                    if not found.startswith(full_key):
                        raise ObjectIntegrityError("S3 inventory escaped the requested prefix")
                    if found == full_key and field == "Versions":
                        raise ObjectConflictError(
                            "Another object generation occupies the removed key."
                        )
            if not _truncated(response.get("IsTruncated")):
                return
            marker = (
                _string(response.get("NextKeyMarker"), bound=1024),
                _string(response.get("NextVersionIdMarker"), bound=256, empty=True),
            )
            if not marker[0].startswith(full_key) or marker in seen:
                raise ObjectIntegrityError("S3 inventory pagination made no progress")
            # S3 orders keys lexicographically. Later keys with the same prefix cannot occupy it.
            if marker[0] != full_key:
                return
            seen.add(marker)
            arguments.update(KeyMarker=marker[0], VersionIdMarker=marker[1])
        raise ObjectCapacityError("S3 inventory exceeds the bounded page limit")

    def _delete_version(self, client: _Client, expected: ObjectInfo) -> None:
        self._request(
            lambda: client.delete_object(
                Bucket=self.config.bucket,
                Key=self._full_key(expected.key),
                VersionId=expected.version_id,
            )
        )

    def inventory(self) -> tuple[S3ObjectVersion, ...]:
        """Inventory retained versions/markers; metadata does not attest their SHA256."""
        with self._access():
            return self._inventory(self._ready())

    def list_multipart_uploads(self) -> tuple[S3MultipartUpload, ...]:
        with self._access():
            return self._multipart_uploads(self._ready())

    def abort_multipart(self, expected: S3MultipartUpload, *, initiated_before: datetime) -> None:
        """Abort an old authorized upload; no ownership/grace decision is inferred."""
        expected = S3MultipartUpload.checked_copy(expected)
        if expected.upload_id.startswith("local-temporary-v1:"):
            raise ObjectConflictError("S3 cleanup cannot address node-local staging files")
        self._full_key(expected.key)
        if (
            initiated_before.tzinfo is None
            or initiated_before.utcoffset() is None
            or initiated_before > datetime.now(UTC)
        ):
            raise ValueError("multipart cutoff must be an aware timestamp in the past")
        if expected.initiated_at >= initiated_before:
            raise ObjectConflictError("multipart upload is newer than the authorized cutoff")
        with self._access(initialize=True):
            client = self._ready()
            found = next(
                (
                    item
                    for item in self._multipart_uploads(client, target=expected)
                    if (item.key, item.upload_id) == (expected.key, expected.upload_id)
                ),
                None,
            )
            if found is None:
                raise FileNotFoundError("multipart upload was not found")
            if found != expected:
                raise ObjectConflictError("multipart cleanup received stale upload information")
            self._request(
                lambda: client.abort_multipart_upload(
                    Bucket=self.config.bucket,
                    Key=self._full_key(expected.key),
                    UploadId=expected.upload_id,
                )
            )
