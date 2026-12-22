"""S3 transfers while recovery holds the maintenance lock and all writers are stopped."""

import os
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

from regimex.infrastructure.object_store import (
    ObjectCapacityError,
    ObjectInfo,
    ObjectIntegrityError,
)
from regimex.infrastructure.s3_transfer import (
    S3Transfer,
    _CheckedUpload,
    _ConditionalConflict,
    _PreconditionFailed,
    _version,
)


class RecoveryS3Transfer(S3Transfer):
    """Copy verified objects into a fresh target before its database is available."""

    def _reading(self, checkpoint: Callable[[], None] | None) -> AbstractContextManager[object]:
        return self._locked_root(shared=True, checkpoint=checkpoint)

    def assert_empty_store(self) -> None:
        with self._locked_root() as root:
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
            self._locked_root(checkpoint=checkpoint) as root,
            self._staged_upload(
                root, source, expected_sha256, checkpoint, before_publish
            ) as staged,
        ):
            temporary, size = staged
            client = self._ready()
            try:
                existing = self._read(client, key, checkpoint=checkpoint)
            except FileNotFoundError:
                pass
            else:
                return self._same_payload(existing, size, expected_sha256)
            versions = self._inventory(client, checkpoint=checkpoint)
            if len(versions) >= self.config.max_inventory_entries:
                raise ObjectCapacityError("S3 inventory has reached its configured entry limit")
            if sum(item.size_bytes for item in versions) + size > self.max_total_bytes:
                raise ObjectCapacityError("object store exceeds committed-payload capacity")
            os.fsync(temporary)
            with _CheckedUpload(temporary, checkpoint) as upload:
                upload.seek(0)
                upload.check()
                try:
                    response = self._send_put(client, key, upload, size, expected_sha256)
                except Exception as exc:
                    if upload.failure is not None:
                        raise upload.failure from None
                    if not isinstance(exc, (OSError, _PreconditionFailed, _ConditionalConflict)):
                        raise
                    # A lost response can conceal a successful PUT. Verify it without resending.
                    try:
                        existing = self._read(client, key, checkpoint=checkpoint)
                    except FileNotFoundError:
                        raise OSError("S3 conditional upload did not complete") from None
                    except OSError:
                        raise OSError("S3 upload outcome could not be verified") from None
                    return self._same_payload(existing, size, expected_sha256)
                info = self._read(
                    client,
                    key,
                    version_id=_version(response.get("VersionId")),
                    checkpoint=checkpoint,
                )
                if (info.size_bytes, info.sha256) != (size, expected_sha256):
                    raise ObjectIntegrityError("uploaded S3 version failed integrity verification")
                return info
