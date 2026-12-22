"""Checked immutable objects on a local filesystem, with no application ownership.

The root must be dedicated to this backend. A root lock serializes namespace
changes and capacity accounting. File locks pin the generation being transferred.
Filesystem access outside this adapter is not an authorized way to mutate stored
objects. Callers must authorize deletion and establish that an object is unused.
"""

import errno
import fcntl
import hashlib
import os
import re
import stat
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Protocol, Self

from pydantic import Field, model_validator

from regimex.contracts import StrictModel
from regimex.infrastructure.object_inventory import IncompleteUpload, StoredVersion
from regimex.storage import json_bytes

_INTERNAL_PREFIX = ".regimex-"
_LOCK_NAME = _INTERNAL_PREFIX + "lock"
_CHUNK_BYTES = 1024 * 1024
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_ASCII_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_USAGE_ATTRIBUTE = "user.regimex.committed-usage-v1"
_SCOPE_ATTRIBUTE = "user.regimex.store-scope-v1"
_VERSION_ATTRIBUTE = "user.regimex.object-version"
_TEMPORARY_NAME = re.compile(r"\.regimex-temporary-[0-9a-f]{32}\Z")
_BINDING_NAME = ".regimex-s3-binding.json"
_LOCK_TIMEOUT_SECONDS = 5.0
_MAX_COMMITTED_ENTRIES = 100_000


class ObjectConflictError(ValueError):
    """An immutable key or an exclusive destination already has other content."""


class ObjectIntegrityError(ValueError):
    """An object or upload source differs from its recorded bytes or revision."""


class ObjectCapacityError(ValueError):
    """A byte or inventory entry limit would be exceeded."""


def _key_parts(key: str) -> tuple[str, ...]:
    if (
        not isinstance(key, str)
        or not key
        or len(key.encode("utf-8")) > 1024
        or "\\" in key
        or ":" in key
        or _ASCII_CONTROL.search(key)
    ):
        raise ValueError("object key must be a bounded relative POSIX path")
    parts = tuple(key.split("/"))
    if any(part in {"", ".", ".."} or part.startswith(_INTERNAL_PREFIX) for part in parts):
        raise ValueError("object key contains a reserved or unsafe path component")
    return parts


def _check_digest(value: str) -> None:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise ValueError("expected SHA-256 must be 64 lowercase hexadecimal characters")


def _check_read_size(size: int, limit: int) -> None:
    if type(size) is not int or not 0 <= size <= limit:
        raise ValueError("expected object size exceeds the configured byte limit")


class ObjectInfo(StrictModel):
    key: str
    size_bytes: Annotated[int, Field(ge=0)]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    version_id: Annotated[str, Field(min_length=1, max_length=256)]

    @model_validator(mode="after")
    def safe_key(self) -> Self:
        _key_parts(self.key)
        return self


class ObjectTransfer(Protocol):
    """Operations available during an offline backup or restore."""

    def put(
        self,
        key: str,
        source: Path,
        *,
        expected_sha256: str,
        checkpoint: Callable[[], None] | None = None,
        before_publish: Callable[[], None] | None = None,
    ) -> ObjectInfo:
        """Check admission after staging while holding the lock that excludes deletion."""
        ...

    def stat(self, key: str, *, checkpoint: Callable[[], None] | None = None) -> ObjectInfo:
        """Read and hash the current generation, returning its verified identity."""
        ...

    def materialize(
        self,
        key: str,
        destination: Path,
        *,
        expected_sha256: str,
        expected_size_bytes: int,
        expected_version_id: str | None = None,
        checkpoint: Callable[[], None] | None = None,
    ) -> ObjectInfo: ...

    def assert_empty_store(self) -> None: ...


class ObjectStore(ObjectTransfer, Protocol):
    @property
    def max_object_bytes(self) -> int: ...

    @property
    def max_total_bytes(self) -> int: ...

    @property
    def scope_id(self) -> str: ...

    def read_bytes(self, expected: ObjectInfo) -> bytes:
        """Return the verified contents of the current committed generation."""
        ...

    def delete(self, expected: ObjectInfo) -> None: ...

    def inventory(self) -> tuple[StoredVersion, ...]: ...

    def stat_version(self, key: str, version_id: str) -> ObjectInfo: ...

    def delete_version(self, expected: ObjectInfo) -> None: ...

    def assert_payload_absent(self, key: str) -> None: ...

    def list_multipart_uploads(self) -> tuple[IncompleteUpload, ...]: ...

    def abort_multipart(
        self, expected: IncompleteUpload, *, initiated_before: datetime
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class ObjectUpload:
    key: str
    path: Path
    sha256: str
    size_bytes: int


def check_batch_capacity(store: ObjectStore, sizes: Iterable[int]) -> None:
    """Reject distinct objects that could never fit, even in an empty store.

    Live usage and retries depend on the exact key and generation. Each put
    still acquires its own reservation under the storage backend's lock.
    """
    total = 0
    for size in sizes:
        if size < 0:
            raise ValueError("object size must be nonnegative")
        if size > store.max_object_bytes:
            raise ObjectCapacityError("object exceeds the configured per-object byte limit")
        total += size
    if total > store.max_total_bytes:
        raise ObjectCapacityError("batch exceeds the configured storage byte limit")


def upload_objects(
    store: ObjectStore,
    files: Sequence[ObjectUpload],
    *,
    checkpoint: Callable[[], None] | None = None,
) -> tuple[ObjectInfo, ...]:
    """Check a complete batch before its first write and verify every receipt."""
    for file in files:
        _key_parts(file.key)
        _check_digest(file.sha256)
    if len({file.key for file in files}) != len(files):
        raise ValueError("a batch cannot contain duplicate object keys")
    check_batch_capacity(store, (file.size_bytes for file in files))
    uploaded = []
    for file in files:
        if checkpoint is not None:
            checkpoint()
        info = store.put(file.key, file.path, expected_sha256=file.sha256, checkpoint=checkpoint)
        if (info.key, info.sha256, info.size_bytes) != (file.key, file.sha256, file.size_bytes):
            raise ObjectIntegrityError("stored object differs from the verified upload")
        uploaded.append(info)
    return tuple(uploaded)


def materialize_object(
    store: ObjectTransfer,
    info: ObjectInfo,
    destination: Path,
    *,
    checkpoint: Callable[[], None] | None = None,
) -> None:
    """Verify the committed generation as well as the bytes of a stored input."""
    actual = store.materialize(
        info.key,
        destination,
        expected_sha256=info.sha256,
        expected_size_bytes=info.size_bytes,
        expected_version_id=info.version_id,
        checkpoint=checkpoint,
    )
    if actual != info:
        raise ObjectIntegrityError("object generation differs from its committed metadata")


def _absolute_parts(path: Path) -> tuple[str, ...]:
    parts = path.absolute().parts
    if parts[0] != "/" or any(part == ".." for part in parts):
        raise ValueError("local paths must not contain parent traversal")
    return parts[1:]


@contextmanager
def _child_directory(
    parent: int, parts: tuple[str, ...], *, create: bool, sync_existing: bool = False
) -> Iterator[int]:
    descriptor = os.dup(parent)
    try:
        for part in parts:
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    if sync_existing:
                        os.fsync(descriptor)
                else:
                    os.fsync(descriptor)
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        yield descriptor
    finally:
        os.close(descriptor)


@contextmanager
def _local_parent(path: Path, *, create: bool) -> Iterator[tuple[int, str]]:
    parts = _absolute_parts(path)
    if not parts:
        raise ValueError("local object paths must name a regular file")
    root = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        with _child_directory(root, parts[:-1], create=create) as parent:
            yield parent, parts[-1]
    finally:
        os.close(root)


@contextmanager
def _regular_file(parent: int, name: str) -> Iterator[int]:
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("object inputs must be regular files without symbolic links")
        yield descriptor
    finally:
        os.close(descriptor)


def _create_temporary_file(parent: int) -> tuple[int, str]:
    name = _INTERNAL_PREFIX + "temporary-" + uuid.uuid4().hex
    descriptor = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
    return descriptor, name


@contextmanager
def _temporary_file(parent: int) -> Iterator[tuple[int, str]]:
    descriptor, name = _create_temporary_file(parent)
    try:
        yield descriptor, name
    finally:
        try:
            # A successful put renamed this file to its immutable key.
            with suppress(FileNotFoundError):
                os.unlink(name, dir_fd=parent)
        finally:
            os.close(descriptor)


@contextmanager
def _anonymous_temporary_file(parent: int) -> Iterator[int]:
    if hasattr(os, "O_TMPFILE"):
        try:
            descriptor = os.open(".", os.O_RDWR | os.O_TMPFILE, 0o600, dir_fd=parent)
        except OSError as error:
            if error.errno not in (errno.EOPNOTSUPP, errno.EISDIR, errno.EINVAL, errno.ENOSYS):
                raise
        else:
            try:
                yield descriptor
            finally:
                os.close(descriptor)
            return

    # Unlink before the first transfer so killing the uploader releases its staging space.
    descriptor, name = _create_temporary_file(parent)
    try:
        os.unlink(name, dir_fd=parent)
        yield descriptor
    finally:
        os.close(descriptor)


def _revision(metadata: os.stat_result) -> str:
    return ":".join(
        str(value)
        for value in (
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_size,
            metadata.st_mtime_ns,
            metadata.st_ctime_ns,
        )
    )


def _stream(
    source: int,
    destination: int | None,
    *,
    limit: int,
    checkpoint: Callable[[], None] | None = None,
) -> tuple[int, str]:
    if checkpoint is not None:
        checkpoint()
    before = os.fstat(source)
    if before.st_size > limit:
        raise ObjectCapacityError("object exceeds the configured per-object byte limit")
    checksum = hashlib.sha256()
    size = 0
    while block := os.read(source, min(_CHUNK_BYTES, limit - size + 1)):
        if checkpoint is not None:
            checkpoint()
        size += len(block)
        if size > limit:
            raise ObjectCapacityError("object exceeds the configured per-object byte limit")
        checksum.update(block)
        if destination is not None:
            pending = memoryview(block)
            while pending:
                written = os.write(destination, pending)
                if written <= 0:
                    raise OSError("object copy made no progress")
                pending = pending[written:]
    if checkpoint is not None:
        checkpoint()
    if size != before.st_size or _revision(before) != _revision(os.fstat(source)):
        raise ObjectIntegrityError("object source changed while it was being read")
    return size, checksum.hexdigest()


def _stored_version(descriptor: int) -> str:
    try:
        generation = os.getxattr(descriptor, _VERSION_ATTRIBUTE).decode("ascii")
    except (OSError, UnicodeDecodeError) as exc:
        raise ObjectIntegrityError("stored object has no readable immutable version") from exc
    if re.fullmatch(r"[0-9a-f]{32}", generation) is None:
        raise ObjectIntegrityError("stored object has an invalid immutable version")
    return generation + ":" + _revision(os.fstat(descriptor))


def _upload_identity(metadata: os.stat_result) -> str:
    value = {"revision": _revision(metadata), "links": metadata.st_nlink}
    return "local-temporary-v1:" + hashlib.sha256(json_bytes(value)).hexdigest()


def _upload_parts(key: str) -> tuple[str, ...]:
    parts = tuple(key.split("/"))
    if len(key.encode("utf-8")) > 1024 or _TEMPORARY_NAME.fullmatch(parts[-1]) is None:
        raise ValueError("local incomplete upload requires an exact reserved temporary name")
    _key_parts("/".join((*parts[:-1], "upload")))
    return parts


def _linked_payloads(directory: int) -> set[tuple[int, int]]:
    """Find public sibling files that can account for the other link to a staging inode."""
    result = set()
    # The caller is still iterating the directory, so open a separate directory stream.
    with (
        _child_directory(directory, (".",), create=False) as sibling_dir,
        os.scandir(sibling_dir) as entries,
    ):
        for entry in entries:
            if entry.name.startswith(_INTERNAL_PREFIX) or not entry.is_file(follow_symlinks=False):
                continue
            metadata = entry.stat(follow_symlinks=False)
            if metadata.st_nlink == 2:
                _key_parts(entry.name)
                result.add((metadata.st_dev, metadata.st_ino))
    return result


@contextmanager
def _inactive_temporary_file(parent: int, name: str) -> Iterator[int | None]:
    # A cancelled upload can remove its staging file while inventory walks the
    # directory. A live upload holds its file lock until close.
    with ExitStack() as stack:
        try:
            descriptor = stack.enter_context(_regular_file(parent, name))
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except FileNotFoundError, BlockingIOError:
            yield None
        else:
            yield descriptor


def _incomplete_uploads(root: int) -> tuple[IncompleteUpload, ...]:
    """List abandoned local staging files through the incomplete-upload DTO."""
    results: list[IncompleteUpload] = []

    def visit(directory: int, parents: tuple[str, ...]) -> None:
        linked_payloads: set[tuple[int, int]] | None = None
        with os.scandir(directory) as entries:
            for entry in entries:
                if not parents and entry.name in {_LOCK_NAME, _BINDING_NAME}:
                    with _regular_file(directory, entry.name):
                        pass
                    continue
                if entry.is_symlink():
                    raise ValueError("upload inventory cannot traverse symbolic links")
                key = "/".join((*parents, entry.name))
                if entry.name.startswith(_INTERNAL_PREFIX):
                    _upload_parts(key)
                    with _inactive_temporary_file(directory, entry.name) as descriptor:
                        if descriptor is None:
                            continue
                        metadata = os.fstat(descriptor)
                        if metadata.st_nlink == 2:
                            if linked_payloads is None:
                                linked_payloads = _linked_payloads(directory)
                            if (metadata.st_dev, metadata.st_ino) in linked_payloads:
                                # An older writer already published this inode. Removing the
                                # private link would invalidate the recorded public generation.
                                _stored_version(descriptor)
                                continue
                        if len(results) >= 100_000:
                            raise ObjectCapacityError(
                                "local upload inventory exceeds its entry limit"
                            )
                        results.append(
                            IncompleteUpload(
                                key=key,
                                upload_id=_upload_identity(metadata),
                                initiated_at=datetime.fromtimestamp(
                                    max(metadata.st_mtime, metadata.st_ctime), UTC
                                ),
                            )
                        )
                elif entry.is_dir(follow_symlinks=False):
                    _key_parts(key)
                    with _child_directory(directory, (entry.name,), create=False) as child:
                        visit(child, (*parents, entry.name))
                elif not entry.is_file(follow_symlinks=False):
                    raise ValueError("upload inventory requires regular files and directories")

    visit(root, ())
    return tuple(sorted(results, key=lambda item: (item.key, item.upload_id)))


def _abort_local_upload(
    root: int, expected: IncompleteUpload, *, initiated_before: datetime
) -> None:
    expected = IncompleteUpload.checked_copy(expected)
    parts = _upload_parts(expected.key)
    now = datetime.now(UTC)
    if initiated_before.tzinfo is None or initiated_before > now:
        raise ValueError("incomplete upload cutoff must be an aware timestamp in the past")
    if expected.initiated_at >= initiated_before:
        raise ObjectConflictError("the local upload is newer than the authorized cutoff")
    with (
        _child_directory(root, parts[:-1], create=False) as parent,
        _regular_file(parent, parts[-1]) as descriptor,
    ):
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ObjectConflictError("the local upload is still active") from exc
        metadata = os.fstat(descriptor)
        observed = datetime.fromtimestamp(max(metadata.st_mtime, metadata.st_ctime), UTC)
        if (
            _upload_identity(metadata) != expected.upload_id
            or observed != expected.initiated_at
            or observed >= initiated_before
            or metadata.st_nlink != 1
        ):
            raise ObjectConflictError(
                "conditional local upload cleanup received stale or linked metadata"
            )
        os.unlink(parts[-1], dir_fd=parent)
        os.fsync(parent)


def _info(
    key: str,
    descriptor: int,
    *,
    limit: int,
    checkpoint: Callable[[], None] | None = None,
) -> ObjectInfo:
    size, checksum = _stream(descriptor, None, limit=limit, checkpoint=checkpoint)
    return ObjectInfo(
        key=key,
        size_bytes=size,
        sha256=checksum,
        version_id=_stored_version(descriptor),
    )


def _committed_usage(root: int) -> tuple[int, int]:
    count = total_bytes = 0
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.name.startswith(_INTERNAL_PREFIX):
                continue
            if entry.is_symlink():
                raise ValueError("object store cannot contain symbolic links")
            if entry.is_dir(follow_symlinks=False):
                with _child_directory(root, (entry.name,), create=False) as child:
                    child_count, child_bytes = _committed_usage(child)
                    count += child_count
                    total_bytes += child_bytes
            elif entry.is_file(follow_symlinks=False):
                count += 1
                total_bytes += entry.stat(follow_symlinks=False).st_size
            else:
                raise ValueError("object store must contain only regular files and directories")
    # An interrupted mutation may have returned before syncing a nested directory.
    os.fsync(root)
    return count, total_bytes


def _set_usage(root: int, record: bytes) -> None:
    checksum = hashlib.sha256(record).hexdigest().encode("ascii")
    os.setxattr(root, _USAGE_ATTRIBUTE, checksum + b" " + record)
    os.fsync(root)


def _save_usage(root: int, count: int, size: int) -> None:
    _set_usage(root, f"{count} {size}".encode("ascii"))


def _rebuild_usage(root: int) -> tuple[int, int]:
    count, size = _committed_usage(root)
    _save_usage(root, count, size)
    return count, size


def _local_scope(root: int, path: Path) -> str:
    """Assign the volume identity once, under the exclusive namespace lock."""
    location = {"backend": "local", "root": str(path)}
    try:
        token = os.getxattr(root, _SCOPE_ATTRIBUTE)
    except OSError as exc:
        if exc.errno != errno.ENODATA:
            raise
        # Older stores with committed data can have outstanding deletion and
        # retention receipts bound to the path. Preserve their existing scope.
        token = (
            b"existing"
            if _USAGE_ATTRIBUTE in os.listxattr(root)
            else uuid.uuid4().hex.encode("ascii")
        )
        os.setxattr(root, _SCOPE_ATTRIBUTE, token, os.XATTR_CREATE)
        os.fsync(root)
    if token != b"existing":
        if not re.fullmatch(rb"[0-9a-f]{32}", token):
            raise ObjectIntegrityError("Invalid local storage identity.")
        location["volume"] = token.decode("ascii")
    return "local:" + hashlib.sha256(json_bytes(location)).hexdigest()


def _read_usage(root: int) -> tuple[int, int]:
    try:
        raw = os.getxattr(root, _USAGE_ATTRIBUTE)
    except OSError as exc:
        if exc.errno != errno.ENODATA:
            raise
        return _rebuild_usage(root)
    checksum, _, record = raw.partition(b" ")
    if checksum == hashlib.sha256(record).hexdigest().encode("ascii"):
        if record == b"pending":
            return _rebuild_usage(root)
        if re.fullmatch(rb"[0-9]{1,20} [0-9]{1,30}", record):
            count, size = record.split()
            return int(count), int(size)
    raise ObjectIntegrityError("invalid local capacity record; run storage-reconcile-local")


def _wait_for_lock(
    descriptor: int,
    *,
    shared: bool,
    deadline: float,
    checkpoint: Callable[[], None] | None = None,
) -> None:
    mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    while True:
        if checkpoint is not None:
            checkpoint()
        try:
            fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Object-store coordination lock wait exceeded its deadline."
                ) from None
            time.sleep(0.02)


def _is_current(parent: int, name: str, descriptor: int) -> bool:
    try:
        current = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return False
    # The open descriptor keeps its inode alive even if another writer unlinks it.
    return os.path.samestat(current, os.fstat(descriptor))


@contextmanager
def _namespace_lock(
    root: int,
    *,
    create: bool,
    shared: bool,
    checkpoint: Callable[[], None] | None,
    identity: tuple[int, int] | None,
    deadline: float,
) -> Iterator[tuple[int, int]]:
    try:
        lock = os.open(
            _LOCK_NAME,
            os.O_RDWR | (os.O_CREAT if create else 0) | os.O_NOFOLLOW | os.O_NONBLOCK,
            0o600,
            dir_fd=root,
        )
    except FileNotFoundError:
        raise ObjectIntegrityError("Object-store coordination lock disappeared.") from None
    try:
        info = os.fstat(lock)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Object-store coordination lock must be a regular file.")
        found = (info.st_dev, info.st_ino)
        if identity is not None and found != identity:
            raise ObjectIntegrityError("Object-store coordination lock changed.")
        _wait_for_lock(lock, shared=shared, deadline=deadline, checkpoint=checkpoint)
        if not _is_current(root, _LOCK_NAME, lock):
            raise ObjectIntegrityError("Object-store coordination lock changed while waiting.")
        yield found
    finally:
        os.close(lock)


def _pin_current(
    parent: int,
    name: str,
    descriptor: int,
    *,
    shared: bool,
    deadline: float,
    checkpoint: Callable[[], None] | None = None,
) -> bool:
    # Never wait for a payload lock while holding the namespace lock. A deleter
    # holding the payload lock may need the namespace lock to finish its commit.
    _wait_for_lock(descriptor, shared=shared, deadline=deadline, checkpoint=checkpoint)
    if _is_current(parent, name, descriptor):
        return True
    if time.monotonic() >= deadline:
        raise TimeoutError("local object generation changed repeatedly")
    return False


class LocalObjectStore:
    """Immutable local objects; byte limits count payloads, excluding temporary copies.

    Commits fsync the file and containing directory. The opaque revision supports
    conditional deletion across compliant local-store instances; it is not a
    portable content digest or an application reference/authorization check.
    The filesystem must support user extended attributes, file/directory fsync,
    advisory locks and hard links; unsupported operations fail explicitly.
    """

    def __init__(self, root: Path, *, max_object_bytes: int, max_total_bytes: int) -> None:
        for limit in (max_object_bytes, max_total_bytes):
            if type(limit) is not int or limit < 0:
                raise ValueError("object-store byte limits must be nonnegative integers")
        if max_object_bytes > max_total_bytes:
            raise ValueError("per-object capacity must not exceed total committed-byte capacity")
        self.root = root.absolute()
        if self.root == Path("/"):
            raise ValueError(
                "object store requires a dedicated directory below the filesystem root"
            )
        self.max_object_bytes = max_object_bytes
        self.max_total_bytes = max_total_bytes
        _absolute_parts(self.root)
        self._root_identity: tuple[int, int] | None = None
        self._lock_identity: tuple[int, int] | None = None
        with self._locked_root(create=True) as root_fd:
            info = os.fstat(root_fd)
            self._root_identity = (info.st_dev, info.st_ino)
            self._scope_id = _local_scope(root_fd, self.root)

    @property
    def scope_id(self) -> str:
        return self._scope_id

    def require_local_generations(self, objects: tuple[ObjectInfo, ...]) -> None:
        """Check local identities without streaming payloads or waiting for their readers."""
        with self._locked_root(shared=True) as root:
            for item in objects:
                parts = _key_parts(item.key)
                with (
                    _child_directory(root, parts[:-1], create=False) as parent,
                    _regular_file(parent, parts[-1]) as source,
                ):
                    if _stored_version(source) != item.version_id:
                        raise ObjectConflictError("A local generation differs from its record.")

    @contextmanager
    def _locked_root(
        self,
        *,
        create: bool = False,
        shared: bool = False,
        checkpoint: Callable[[], None] | None = None,
    ) -> Iterator[int]:
        anchor = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
        try:
            with _child_directory(anchor, _absolute_parts(self.root), create=create) as root:
                info = os.fstat(root)
                if (
                    self._root_identity is not None
                    and (info.st_dev, info.st_ino) != self._root_identity
                ):
                    raise ObjectIntegrityError("Local object store directory identity changed.")
                with _namespace_lock(
                    root,
                    create=create,
                    shared=shared,
                    checkpoint=checkpoint,
                    identity=self._lock_identity,
                    deadline=time.monotonic() + _LOCK_TIMEOUT_SECONDS,
                ) as lock_identity:
                    self._lock_identity = lock_identity
                    yield root
        finally:
            os.close(anchor)

    @contextmanager
    def _pinned_object(
        self,
        parts: tuple[str, ...],
        *,
        shared: bool,
        checkpoint: Callable[[], None] | None = None,
    ) -> Iterator[tuple[int, int]]:
        deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
        while True:
            with ExitStack() as opened:
                with self._locked_root(shared=True, checkpoint=checkpoint) as root:
                    parent = opened.enter_context(_child_directory(root, parts[:-1], create=False))
                    source = opened.enter_context(_regular_file(parent, parts[-1]))
                if _pin_current(
                    parent,
                    parts[-1],
                    source,
                    shared=shared,
                    deadline=deadline,
                    checkpoint=checkpoint,
                ):
                    yield parent, source
                    return

    def put(
        self,
        key: str,
        source: Path,
        *,
        expected_sha256: str,
        checkpoint: Callable[[], None] | None = None,
        before_publish: Callable[[], None] | None = None,
    ) -> ObjectInfo:
        parts = _key_parts(key)
        _check_digest(expected_sha256)
        with ExitStack() as staging:
            with self._locked_root(checkpoint=checkpoint) as root:
                # Keep the parent and staging descriptors open across the copy.
                parent = staging.enter_context(
                    _child_directory(root, parts[:-1], create=True, sync_existing=True)
                )
                temporary, temporary_name = staging.enter_context(_temporary_file(parent))
                fcntl.flock(temporary, fcntl.LOCK_EX)
            with (
                _local_parent(source, create=False) as (source_parent, source_name),
                _regular_file(source_parent, source_name) as source_file,
            ):
                size, checksum = _stream(
                    source_file, temporary, limit=self.max_object_bytes, checkpoint=checkpoint
                )
            if checksum != expected_sha256:
                raise ObjectIntegrityError("upload source SHA-256 mismatch")
            os.setxattr(temporary, _VERSION_ATTRIBUTE, uuid.uuid4().hex.encode("ascii"))
            os.fchmod(temporary, 0o444)
            os.fsync(temporary)

            deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
            while True:
                with ExitStack() as opened:
                    with self._locked_root(checkpoint=checkpoint) as root:
                        try:
                            existing = opened.enter_context(_regular_file(parent, parts[-1]))
                        except FileNotFoundError:
                            if before_publish is not None:
                                before_publish()
                            self._publish(root, parent, parts[-1], temporary_name, size, checkpoint)
                            return ObjectInfo(
                                key=key,
                                size_bytes=size,
                                sha256=checksum,
                                version_id=_stored_version(temporary),
                            )
                    if not _pin_current(
                        parent,
                        parts[-1],
                        existing,
                        shared=True,
                        deadline=deadline,
                        checkpoint=checkpoint,
                    ):
                        continue
                    info = _info(key, existing, limit=self.max_object_bytes, checkpoint=checkpoint)
                    with self._locked_root(checkpoint=checkpoint) as root:
                        if not _is_current(parent, parts[-1], existing) or (
                            _stored_version(existing) != info.version_id
                        ):
                            continue
                        if (info.sha256, info.size_bytes) != (checksum, size):
                            raise ObjectConflictError(
                                "immutable object key already has other content"
                            )
                        if before_publish is not None:
                            before_publish()
                        _read_usage(root)
                        os.fsync(parent)
                        return info

    def _publish(
        self,
        root: int,
        parent: int,
        name: str,
        staged_name: str,
        size: int,
        checkpoint: Callable[[], None] | None,
    ) -> None:
        """Publish an absent key while the caller owns the root lock."""
        count, committed_bytes = _read_usage(root)
        if count >= _MAX_COMMITTED_ENTRIES:
            raise ObjectCapacityError("local inventory has reached its entry limit")
        if committed_bytes + size > self.max_total_bytes:
            raise ObjectCapacityError("object store exceeds committed-payload capacity")
        if checkpoint is not None:
            checkpoint()
        # Persist the intent before publishing so interruption forces a recount.
        _set_usage(root, b"pending")
        os.rename(staged_name, name, src_dir_fd=parent, dst_dir_fd=parent)
        os.fsync(parent)
        _save_usage(root, count + 1, committed_bytes + size)

    def reconcile_usage(self) -> tuple[int, int]:
        """Recount the committed files and replace the persisted local quota."""
        with self._locked_root() as root:
            return _rebuild_usage(root)

    def stat(self, key: str, *, checkpoint: Callable[[], None] | None = None) -> ObjectInfo:
        parts = _key_parts(key)
        with self._pinned_object(parts, shared=True, checkpoint=checkpoint) as (_, source):
            return _info(key, source, limit=self.max_object_bytes, checkpoint=checkpoint)

    def read_bytes(self, expected: ObjectInfo) -> bytes:
        _check_read_size(expected.size_bytes, self.max_object_bytes)
        parts = _key_parts(expected.key)
        with self._pinned_object(parts, shared=True) as (_, source):
            if _stored_version(source) != expected.version_id:
                raise ObjectIntegrityError("object generation differs from its committed metadata")
            if os.fstat(source).st_size != expected.size_bytes:
                raise ObjectIntegrityError("stored object differs from expected size or SHA-256")
            with open(source, "rb", closefd=False) as reader:
                data = reader.read(expected.size_bytes + 1)
            if (
                len(data) != expected.size_bytes
                or hashlib.sha256(data).hexdigest() != expected.sha256
            ):
                raise ObjectIntegrityError("stored object differs from expected size or SHA-256")
            if _stored_version(source) != expected.version_id:
                raise ObjectIntegrityError("stored object version changed during download")
            return data

    def materialize(
        self,
        key: str,
        destination: Path,
        *,
        expected_sha256: str,
        expected_size_bytes: int,
        expected_version_id: str | None = None,
        checkpoint: Callable[[], None] | None = None,
    ) -> ObjectInfo:
        parts = _key_parts(key)
        _check_digest(expected_sha256)
        _check_read_size(expected_size_bytes, self.max_object_bytes)
        _absolute_parts(destination)
        if destination.absolute().is_relative_to(self.root):
            raise ValueError("materialization destination must be outside the object-store root")
        with self._pinned_object(parts, shared=True, checkpoint=checkpoint) as (_, source):
            version = _stored_version(source)
            if expected_version_id is not None and version != expected_version_id:
                raise ObjectIntegrityError("object generation differs from its committed metadata")
            with _local_parent(destination, create=True) as (target_parent, target_name):
                try:
                    os.stat(target_name, dir_fd=target_parent, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    raise ObjectConflictError("materialization destination already exists")
                with _temporary_file(target_parent) as (temporary, temporary_name):
                    # The caller admits scratch space for the registered size only.
                    if os.fstat(source).st_size != expected_size_bytes:
                        raise ObjectIntegrityError(
                            "stored object differs from expected size or SHA-256"
                        )
                    try:
                        size, checksum = _stream(
                            source, temporary, limit=expected_size_bytes, checkpoint=checkpoint
                        )
                    except ObjectCapacityError as exc:
                        raise ObjectIntegrityError("stored object exceeds expected size") from exc
                    if (size, checksum) != (expected_size_bytes, expected_sha256):
                        raise ObjectIntegrityError(
                            "stored object differs from expected size or SHA-256"
                        )
                    if _stored_version(source) != version:
                        raise ObjectIntegrityError(
                            "stored object version changed during materialization"
                        )
                    os.fsync(temporary)
                    if checkpoint is not None:
                        checkpoint()
                    try:
                        os.link(
                            temporary_name,
                            target_name,
                            src_dir_fd=target_parent,
                            dst_dir_fd=target_parent,
                            follow_symlinks=False,
                        )
                    except FileExistsError as exc:
                        raise ObjectConflictError(
                            "materialization destination already exists"
                        ) from exc
                os.fsync(target_parent)
            return ObjectInfo(
                key=key,
                size_bytes=size,
                sha256=checksum,
                version_id=version,
            )

    def delete(self, expected: ObjectInfo) -> None:
        expected = ObjectInfo.checked_copy(expected)
        parts = _key_parts(expected.key)
        with self._pinned_object(parts, shared=False) as (parent, source):
            if _info(expected.key, source, limit=self.max_object_bytes) != expected:
                raise ObjectConflictError("conditional deletion received stale object information")
            with self._locked_root() as root:
                if (
                    not _is_current(parent, parts[-1], source)
                    or _stored_version(source) != expected.version_id
                ):
                    raise ObjectConflictError(
                        "conditional deletion received stale object information"
                    )
                count, committed_bytes = _read_usage(root)
                if count < 1 or committed_bytes < expected.size_bytes:
                    raise ObjectIntegrityError(
                        "inconsistent local capacity; run storage-reconcile-local"
                    )
                _set_usage(root, b"pending")
                os.unlink(parts[-1], dir_fd=parent)
                os.fsync(parent)
                _save_usage(root, count - 1, committed_bytes - expected.size_bytes)

    def inventory(self) -> tuple[StoredVersion, ...]:
        """List bounded immutable generations, preserving unverified private files."""
        results: list[StoredVersion] = []

        def visit(directory: int, parents: tuple[str, ...]) -> None:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.name.startswith(_INTERNAL_PREFIX):
                        continue
                    if entry.is_symlink():
                        raise ValueError("object inventory cannot traverse symbolic links")
                    parts = (*parents, entry.name)
                    key = "/".join(parts)
                    _key_parts(key)
                    if entry.is_dir(follow_symlinks=False):
                        with _child_directory(directory, (entry.name,), create=False) as child:
                            visit(child, parts)
                    elif entry.is_file(follow_symlinks=False):
                        if len(results) >= _MAX_COMMITTED_ENTRIES:
                            raise ObjectCapacityError("local inventory exceeds its entry limit")
                        with _regular_file(directory, entry.name) as descriptor:
                            metadata = os.fstat(descriptor)
                            results.append(
                                StoredVersion(
                                    key=key,
                                    version_id=_stored_version(descriptor),
                                    size_bytes=metadata.st_size,
                                    last_modified=datetime.fromtimestamp(
                                        max(metadata.st_mtime, metadata.st_ctime), UTC
                                    ),
                                )
                            )
                    else:
                        raise ValueError("object inventory requires regular payload files")

        with self._locked_root(shared=True) as root:
            visit(root, ())
        return tuple(sorted(results, key=lambda item: (item.key, item.version_id)))

    def stat_version(self, key: str, version_id: str) -> ObjectInfo:
        info = self.stat(key)
        if info.version_id != version_id:
            raise ObjectConflictError("the requested local object generation no longer exists")
        return info

    def delete_version(self, expected: ObjectInfo) -> None:
        self.delete(expected)

    def assert_payload_absent(self, key: str) -> None:
        parts = _key_parts(key)
        # Deletion never removes directories. A missing parent can mean the
        # reviewed volume is offline, even if a restart recreated the root.
        with (
            self._locked_root(shared=True) as root,
            _child_directory(root, parts[:-1], create=False) as parent,
        ):
            try:
                os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                # The previous attempt could have stopped between unlink and fsync.
                os.fsync(parent)
                return
            raise ObjectConflictError("Another object generation occupies the removed key.")

    def list_multipart_uploads(self) -> tuple[IncompleteUpload, ...]:
        with self._locked_root() as root:
            return _incomplete_uploads(root)

    def abort_multipart(self, expected: IncompleteUpload, *, initiated_before: datetime) -> None:
        with self._locked_root() as root:
            _abort_local_upload(root, expected, initiated_before=initiated_before)

    def assert_empty_store(self) -> None:
        """Reject payloads and private upload remnants before offline restoration."""

        def visit(directory: int, *, root: bool) -> None:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if root and entry.name == _LOCK_NAME:
                        continue
                    if entry.is_symlink():
                        raise ValueError("restore targets cannot contain symbolic links")
                    if entry.name.startswith(_INTERNAL_PREFIX):
                        raise ObjectConflictError("restore target contains private upload remnants")
                    if entry.is_dir(follow_symlinks=False):
                        with _child_directory(directory, (entry.name,), create=False) as child:
                            visit(child, root=False)
                    elif entry.is_file(follow_symlinks=False):
                        raise ObjectConflictError("restore requires an empty object store")
                    else:
                        raise ValueError("restore targets require regular directories")

        with self._locked_root() as root:
            visit(root, root=True)
            if _read_usage(root) != (0, 0):
                raise ObjectIntegrityError(
                    "Restore target has stale capacity accounting; run storage-reconcile-local"
                )
