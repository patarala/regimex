"""Local object integrity, exclusive commits and conditional deletion."""

import hashlib
import os
import stat
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event, current_thread

import pytest

from regimex.infrastructure import object_store
from regimex.infrastructure.object_store import (
    LocalObjectStore,
    ObjectCapacityError,
    ObjectConflictError,
    ObjectInfo,
    ObjectIntegrityError,
    ObjectStore,
)
from regimex.resource_limits import TimeBudgetExceeded
from regimex.storage import content_hash


def checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def store(root: Path, *, object_limit: int = 1024, total_limit: int = 4096) -> LocalObjectStore:
    return LocalObjectStore(root, max_object_bytes=object_limit, max_total_bytes=total_limit)


def source(root: Path, name: str = "source.bin", data: bytes = b"payload") -> Path:
    path = root / name
    path.write_bytes(data)
    return path


def assert_no_temporary_files(root: Path) -> None:
    assert not tuple(root.rglob(".regimex-temporary-*"))


@pytest.mark.parametrize("operation", ["upload", "download", "stat"])
def test_interrupted_copy_has_no_partial_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    objects = store(tmp_path / "objects", object_limit=4096, total_limit=8192)
    upload = source(tmp_path, data=b"x" * 2048)
    original = objects.put("existing", upload, expected_sha256=checksum(upload.read_bytes()))
    monkeypatch.setattr(object_store, "_CHUNK_BYTES", 64)
    consumed = 0

    def checkpoint() -> None:
        nonlocal consumed
        consumed += 1
        if consumed == 5:
            raise TimeBudgetExceeded("fixture transfer deadline")

    destination = tmp_path / "copy"
    with pytest.raises(TimeBudgetExceeded):
        if operation == "upload":
            objects.put("cancelled", upload, expected_sha256=original.sha256, checkpoint=checkpoint)
        elif operation == "stat":
            objects.stat(original.key, checkpoint=checkpoint)
        else:
            objects.materialize(
                original.key,
                destination,
                expected_sha256=original.sha256,
                expected_size_bytes=original.size_bytes,
                checkpoint=checkpoint,
            )
    assert objects.stat(original.key) == original
    assert not destination.exists()
    with pytest.raises(FileNotFoundError):
        objects.stat("cancelled")
    assert_no_temporary_files(tmp_path)


def test_readers_progress_together_while_deletion_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = store(tmp_path / "objects")
    upload = source(tmp_path)
    info = objects.put("payload", upload, expected_sha256=checksum(upload.read_bytes()))
    reading, release = Event(), Event()
    real_read = os.read

    def delayed_read(descriptor: int, size: int) -> bytes:
        if current_thread().name.startswith("slow-reader"):
            reading.set()
            assert release.wait(5)
        return real_read(descriptor, size)

    monkeypatch.setattr(os, "read", delayed_read)
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="slow-reader") as slow,
        ThreadPoolExecutor(max_workers=2) as concurrent,
    ):
        pending = slow.submit(objects.stat, info.key)
        try:
            assert reading.wait(5)
            assert concurrent.submit(objects.stat, info.key).result(timeout=2) == info
            deletion = concurrent.submit(objects.delete, info)
            with pytest.raises(TimeoutError):
                deletion.result(timeout=0.1)
            other = concurrent.submit(objects.put, "other", upload, expected_sha256=info.sha256)
            assert other.result(timeout=2).key == "other"
        finally:
            release.set()
        assert pending.result(timeout=5) == info
        deletion.result(timeout=5)
    with pytest.raises(FileNotFoundError):
        objects.stat(info.key)


def test_immutable_put_idempotency_materialization_and_conditional_delete(tmp_path: Path) -> None:
    objects: ObjectStore = store(tmp_path / "objects")
    upload = source(tmp_path)
    info = objects.put("snapshots/raw.json", upload, expected_sha256=checksum(b"payload"))
    assert info.size_bytes == 7
    assert info.sha256 == checksum(b"payload")
    assert ObjectInfo.model_validate_json(info.model_dump_json()) == info
    assert objects.stat(info.key) == info
    assert objects.put(info.key, upload, expected_sha256=info.sha256) == info
    upload.write_bytes(b"changed-source")
    destination = tmp_path / "materialized" / "raw.json"
    assert (
        objects.materialize(
            info.key, destination, expected_sha256=info.sha256, expected_size_bytes=info.size_bytes
        )
        == info
    )
    assert destination.read_bytes() == b"payload"
    destination.write_bytes(b"changed-download")
    assert objects.stat(info.key) == info
    objects.delete(info)
    with pytest.raises(FileNotFoundError):
        objects.stat(info.key)
    assert_no_temporary_files(tmp_path)


def test_zero_byte_objects_are_valid_with_zero_capacity(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects", object_limit=0, total_limit=0)
    upload = source(tmp_path, data=b"")
    info = objects.put("empty", upload, expected_sha256=checksum(b""))
    assert info.size_bytes == 0
    destination = tmp_path / "empty-copy"
    objects.materialize(info.key, destination, expected_sha256=info.sha256, expected_size_bytes=0)
    assert destination.read_bytes() == b""
    objects.delete(info)


def test_conflicting_upload_keeps_original_bytes_and_revision(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    original = source(tmp_path, data=b"original")
    replacement = source(tmp_path, "replacement.bin", b"replacement")
    info = objects.put("fixed", original, expected_sha256=checksum(b"original"))
    with pytest.raises(ObjectConflictError):
        objects.put("fixed", replacement, expected_sha256=checksum(b"replacement"))
    assert objects.stat("fixed") == info
    assert (objects.root / "fixed").read_bytes() == b"original"
    assert_no_temporary_files(tmp_path)


def test_idempotent_upload_still_validates_the_supplied_source(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    upload = source(tmp_path)
    info = objects.put("fixed", upload, expected_sha256=checksum(b"payload"))
    upload.write_bytes(b"incorrect")
    with pytest.raises(ObjectIntegrityError, match="upload source SHA-256 mismatch"):
        objects.put(info.key, upload, expected_sha256=info.sha256)
    assert objects.stat(info.key) == info
    assert_no_temporary_files(tmp_path)


@pytest.mark.parametrize("identical", [True, False])
def test_racing_commits_are_idempotent_or_conflict_without_overwrite(
    tmp_path: Path, identical: bool
) -> None:
    root = tmp_path / "objects"
    first = source(tmp_path, "first", b"first")
    second = source(tmp_path, "second", b"first" if identical else b"second")
    stores = (store(root), store(root))
    start = Barrier(2)

    def upload(index: int) -> ObjectInfo | ObjectConflictError:
        start.wait()
        path = (first, second)[index]
        try:
            return stores[index].put(
                "shared/key", path, expected_sha256=checksum(path.read_bytes())
            )
        except ObjectConflictError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = tuple(executor.map(upload, (0, 1)))
    successes = tuple(result for result in results if isinstance(result, ObjectInfo))
    assert len(successes) == (2 if identical else 1)
    assert all(info == stores[0].stat("shared/key") for info in successes)
    if not identical:
        assert sum(isinstance(result, ObjectConflictError) for result in results) == 1
    assert_no_temporary_files(tmp_path)


def test_deletion_rejects_stale_revision_even_after_identical_recreation(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    upload = source(tmp_path)
    first = objects.put("recreated", upload, expected_sha256=checksum(b"payload"))
    objects.delete(first)
    second = objects.put(first.key, upload, expected_sha256=first.sha256)
    assert first.sha256 == second.sha256
    assert first.size_bytes == second.size_bytes
    assert first.version_id != second.version_id
    with pytest.raises(ObjectConflictError, match="stale object information"):
        objects.delete(first)
    assert objects.stat(second.key) == second


def test_deleted_object_is_not_a_placeholder_success(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    info = objects.put("once", source(tmp_path), expected_sha256=checksum(b"payload"))
    objects.delete(info)
    with pytest.raises(FileNotFoundError):
        objects.delete(info)


@pytest.mark.parametrize("operation", ["put", "materialize"])
def test_interrupted_copy_never_commits_or_leaves_temporary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    objects = store(tmp_path / "objects")
    payload = b"abcdefgh"
    upload = source(tmp_path, data=payload)
    info = objects.put("existing", upload, expected_sha256=checksum(payload))
    real_read = os.read
    reads = 0

    def interrupted_read(descriptor: int, size: int) -> bytes:
        nonlocal reads
        reads += 1
        if reads == 2:
            raise OSError("simulated interrupted copy")
        return real_read(descriptor, size)

    monkeypatch.setattr(object_store, "_CHUNK_BYTES", 4)
    monkeypatch.setattr(os, "read", interrupted_read)
    with pytest.raises(OSError, match="interrupted copy"):
        if operation == "put":
            objects.put("uncommitted", upload, expected_sha256=checksum(payload))
        else:
            objects.materialize(
                info.key,
                tmp_path / "uncommitted",
                expected_sha256=info.sha256,
                expected_size_bytes=info.size_bytes,
            )
    assert not (objects.root / "uncommitted").exists()
    assert not (tmp_path / "uncommitted").exists()
    assert_no_temporary_files(tmp_path)


def test_source_mutation_cannot_publish_bytes_other_than_the_declared_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = store(tmp_path / "objects")
    payload = b"original"
    upload = source(tmp_path, data=payload)
    real_read = os.read
    changed = False

    def changing_read(descriptor: int, size: int) -> bytes:
        nonlocal changed
        block = real_read(descriptor, size)
        if not changed:
            changed = True
            upload.write_bytes(b"replaced")
        return block

    monkeypatch.setattr(os, "read", changing_read)
    try:
        info = objects.put("snapshot", upload, expected_sha256=checksum(payload))
    except ObjectIntegrityError:
        assert not (objects.root / "snapshot").exists()
    else:
        # Capturing all original bytes before mutation is a valid immutable snapshot.
        assert info.sha256 == checksum(payload)
        assert (objects.root / info.key).read_bytes() == payload
    assert_no_temporary_files(tmp_path)


def test_source_mutation_that_mixes_chunks_fails_before_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = store(tmp_path / "objects")
    upload = source(tmp_path, data=b"abcdefgh")
    real_read = os.read
    changed = False

    def changing_read(descriptor: int, size: int) -> bytes:
        nonlocal changed
        block = real_read(descriptor, size)
        if not changed:
            changed = True
            upload.write_bytes(b"xxxxxxxx")
        return block

    monkeypatch.setattr(object_store, "_CHUNK_BYTES", 4)
    monkeypatch.setattr(os, "read", changing_read)
    with pytest.raises(ObjectIntegrityError):
        objects.put("mixed", upload, expected_sha256=checksum(b"abcdefgh"))
    assert not (objects.root / "mixed").exists()
    assert_no_temporary_files(tmp_path)


def test_missing_immutable_version_prevents_materialization(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    info = objects.put("test", source(tmp_path), expected_sha256=checksum(b"payload"))
    path = objects.root / info.key
    path.chmod(0o600)
    os.removexattr(path, "user.regimex.object-version")
    destination = tmp_path / "uncommitted"
    with pytest.raises(ObjectIntegrityError, match="immutable version"):
        objects.materialize(
            info.key, destination, expected_sha256=info.sha256, expected_size_bytes=info.size_bytes
        )
    assert not destination.exists()
    assert_no_temporary_files(tmp_path)


def test_unsupported_extended_attributes_fail_without_committing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = store(tmp_path / "objects")
    upload = source(tmp_path)

    def unsupported(descriptor: int, name: str, value: bytes) -> None:
        raise OSError("extended attributes unsupported")

    monkeypatch.setattr(os, "setxattr", unsupported)
    with pytest.raises(OSError, match="attributes unsupported"):
        objects.put("uncommitted", upload, expected_sha256=checksum(b"payload"))
    assert not (objects.root / "uncommitted").exists()
    assert_no_temporary_files(tmp_path)


@pytest.mark.parametrize("wrong", ["digest", "size", "stored-bytes"])
def test_download_rejects_mismatched_identity_before_exposing_destination(
    tmp_path: Path, wrong: str
) -> None:
    objects = store(tmp_path / "objects")
    info = objects.put("verified", source(tmp_path), expected_sha256=checksum(b"payload"))
    if wrong == "stored-bytes":
        path = objects.root / info.key
        path.chmod(0o600)
        path.write_bytes(b"corrupt")
    destination = tmp_path / "downloaded"
    with pytest.raises(ObjectIntegrityError, match="expected size or SHA-256"):
        objects.materialize(
            info.key,
            destination,
            expected_sha256="a" * 64 if wrong == "digest" else info.sha256,
            expected_size_bytes=info.size_bytes + 1 if wrong == "size" else info.size_bytes,
        )
    assert not destination.exists()
    assert_no_temporary_files(tmp_path)
    if wrong == "stored-bytes":
        with pytest.raises(ObjectConflictError):
            objects.delete(info)


def test_upload_digest_mismatch_never_commits(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    with pytest.raises(ObjectIntegrityError):
        objects.put("uncommitted", source(tmp_path), expected_sha256="a" * 64)
    assert not (objects.root / "uncommitted").exists()
    assert_no_temporary_files(tmp_path)


@pytest.mark.parametrize(
    "key",
    [
        "",
        "/absolute",
        "a/../b",
        "a//b",
        "./a",
        "a/",
        "a\\b",
        "a:b",
        "a\x00b",
        "a\nb",
        "a\x01b",
        "a\x1fb",
        "a\x7fb",
        ".regimex-lock",
        "a/.regimex-temporary-x",
    ],
)
def test_unsafe_keys_fail_before_touching_objects(tmp_path: Path, key: str) -> None:
    objects = store(tmp_path / "objects")
    with pytest.raises(ValueError):
        objects.put(key, source(tmp_path), expected_sha256=checksum(b"payload"))
    with pytest.raises(ValueError):
        objects.stat(key)


def test_key_scanner_preserves_non_ascii_and_space(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    key = "data/price \u0080 \u03bb"
    saved = objects.put(key, source(tmp_path), expected_sha256=checksum(b"payload"))
    assert objects.stat(key) == saved


def test_nested_store_symlink_cannot_write_or_read_outside_root(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = source(outside, "file", b"unchanged")
    (objects.root / "nested").symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        objects.put("nested/file", source(tmp_path), expected_sha256=checksum(b"payload"))
    with pytest.raises(OSError):
        objects.stat("nested/file")
    assert victim.read_bytes() == b"unchanged"
    assert_no_temporary_files(tmp_path)


def test_symlink_object_and_symlink_lock_are_rejected(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    outside = source(tmp_path)
    (objects.root / "linked").symlink_to(outside)
    with pytest.raises(OSError):
        objects.stat("linked")
    with pytest.raises(OSError):
        objects.put("linked", outside, expected_sha256=checksum(b"payload"))
    lock = objects.root / ".regimex-lock"
    lock.unlink()
    lock.symlink_to(outside)
    with pytest.raises(OSError):
        objects.stat("linked")
    assert outside.read_bytes() == b"payload"


@pytest.mark.parametrize("location", ["root", "source", "source-parent", "destination-parent"])
def test_symlinks_in_local_path_components_are_rejected(tmp_path: Path, location: str) -> None:
    actual = tmp_path / "actual"
    actual.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(actual, target_is_directory=True)
    if location == "root":
        with pytest.raises(OSError):
            store(linked / "objects")
        return
    objects = store(tmp_path / "objects")
    upload = source(actual)
    if location == "source":
        link = tmp_path / "source-link"
        link.symlink_to(upload)
        with pytest.raises(OSError):
            objects.put("test", link, expected_sha256=checksum(b"payload"))
    elif location == "source-parent":
        with pytest.raises(OSError):
            objects.put("test", linked / upload.name, expected_sha256=checksum(b"payload"))
    else:
        info = objects.put("test", upload, expected_sha256=checksum(b"payload"))
        with pytest.raises(OSError):
            objects.materialize(
                info.key,
                linked / "download",
                expected_sha256=info.sha256,
                expected_size_bytes=info.size_bytes,
            )
        assert not (actual / "download").exists()
    assert_no_temporary_files(tmp_path)


def test_special_sources_are_rejected_without_blocking(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="regular files"):
        objects.put("fifo", fifo, expected_sha256=checksum(b""))
    assert_no_temporary_files(tmp_path)


def test_materialization_destination_is_exclusive_and_must_be_outside_store(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    info = objects.put("test", source(tmp_path), expected_sha256=checksum(b"payload"))
    existing = source(tmp_path, "existing", b"do-not-overwrite")
    for destination in (existing, objects.root / "new"):
        with pytest.raises(ValueError):
            objects.materialize(
                info.key,
                destination,
                expected_sha256=info.sha256,
                expected_size_bytes=info.size_bytes,
            )
    linked = tmp_path / "existing-link"
    linked.symlink_to(existing)
    with pytest.raises(ObjectConflictError):
        objects.materialize(
            info.key, linked, expected_sha256=info.sha256, expected_size_bytes=info.size_bytes
        )
    assert existing.read_bytes() == b"do-not-overwrite"
    assert not (objects.root / "new").exists()
    assert_no_temporary_files(tmp_path)


def test_object_and_total_capacity_limits_preserve_prior_commits(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects", object_limit=4, total_limit=6)
    upload = source(tmp_path, data=b"four")
    info = objects.put("first", upload, expected_sha256=checksum(b"four"))
    assert objects.put(info.key, upload, expected_sha256=info.sha256) == info
    with pytest.raises(ObjectCapacityError, match="committed-payload capacity"):
        objects.put("second", upload, expected_sha256=info.sha256)
    upload.write_bytes(b"five!")
    with pytest.raises(ObjectCapacityError, match="per-object byte limit"):
        objects.put("large", upload, expected_sha256=checksum(b"five!"))
    assert objects.stat(info.key) == info
    assert not (objects.root / "second").exists()
    assert not (objects.root / "large").exists()
    assert_no_temporary_files(tmp_path)


def test_new_key_must_fit_local_inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(object_store, "_MAX_COMMITTED_ENTRIES", 1)
    objects = store(tmp_path / "objects")
    upload = source(tmp_path, data=b"")
    first = objects.put("nested/first", upload, expected_sha256=checksum(b""))
    assert objects.put(first.key, upload, expected_sha256=first.sha256) == first
    with pytest.raises(ObjectCapacityError, match="entry limit"):
        objects.put("second", upload, expected_sha256=first.sha256)
    assert [item.key for item in objects.inventory()] == [first.key]
    objects.delete(first)
    assert objects.put("second", upload, expected_sha256=first.sha256).key == "second"


def test_racing_uploads_cannot_exceed_total_capacity(tmp_path: Path) -> None:
    root = tmp_path / "objects"
    stores = tuple(store(root, object_limit=4, total_limit=4) for _ in range(2))
    upload = source(tmp_path, data=b"four")
    start = Barrier(2)

    def put(index: int) -> ObjectInfo | ObjectCapacityError:
        start.wait()
        try:
            return stores[index].put(str(index), upload, expected_sha256=checksum(b"four"))
        except ObjectCapacityError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = tuple(executor.map(put, (0, 1)))
    assert sum(isinstance(result, ObjectInfo) for result in results) == 1
    assert sum(isinstance(result, ObjectCapacityError) for result in results) == 1
    assert_no_temporary_files(tmp_path)


def test_commits_sync_payload_and_containing_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = store(tmp_path / "objects")
    synced: list[tuple[int, int]] = []
    real_fsync = os.fsync

    def record_fsync(descriptor: int) -> None:
        metadata = os.fstat(descriptor)
        synced.append((metadata.st_mode, metadata.st_size))
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", record_fsync)
    objects.put("nested/test", source(tmp_path), expected_sha256=checksum(b"payload"))
    assert any(stat.S_ISREG(mode) and size == 7 for mode, size in synced)
    assert any(stat.S_ISDIR(mode) for mode, _ in synced)


@pytest.mark.parametrize("key", ["saved", "new-directory/saved"])
def test_retry_waits_for_durable_directory_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    objects = store(tmp_path / "objects")
    payload = source(tmp_path)
    sync = os.fsync

    def fail_root_sync(descriptor: int) -> None:
        if os.path.samestat(os.fstat(descriptor), objects.root.stat()):
            raise OSError("directory sync failed")
        sync(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_root_sync)
        for _ in range(2):
            with pytest.raises(OSError, match="directory sync failed"):
                objects.put(key, payload, expected_sha256=checksum(b"payload"))
    saved = objects.put(key, payload, expected_sha256=checksum(b"payload"))
    assert objects.stat(key) == saved


@pytest.mark.parametrize("object_limit,total_limit", [(-1, 4), (1, -1), (True, 4), (5, 4)])
def test_invalid_capacity_configuration_fails(
    tmp_path: Path, object_limit: int, total_limit: int
) -> None:
    with pytest.raises(ValueError):
        store(tmp_path / "objects", object_limit=object_limit, total_limit=total_limit)


def test_slow_upload_does_not_block_readers_writers_or_list_as_abandoned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    objects = store(tmp_path / "objects")
    upload = source(tmp_path)
    known = objects.put("known", upload, expected_sha256=checksum(b"payload"))
    copying, release = Event(), Event()
    read = os.read

    def slow_read(fd: int, size: int) -> bytes:
        if current_thread().name.startswith("slow-upload"):
            copying.set()
            assert release.wait(5)
        return read(fd, size)

    monkeypatch.setattr(os, "read", slow_read)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="slow-upload") as pool:
        pending = pool.submit(objects.put, "slow", upload, expected_sha256=known.sha256)
        try:
            assert copying.wait(5)
            assert objects.stat(known.key) == known
            assert objects.list_multipart_uploads() == ()
            other = objects.put("fast", upload, expected_sha256=known.sha256)
        finally:
            release.set()
        assert pending.result(timeout=5).sha256 == other.sha256


def test_local_usage_adopts_existing_payloads_once_and_supports_offline_recount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    objects = store(tmp_path / "objects", object_limit=4, total_limit=8)
    upload = source(tmp_path, data=b"four")
    first = objects.put("one", upload, expected_sha256=checksum(b"four"))
    os.removexattr(objects.root, object_store._USAGE_ATTRIBUTE)
    second = objects.put("two", upload, expected_sha256=first.sha256)
    with monkeypatch.context() as patch:

        def unexpected_scan(directory: int) -> tuple[int, int]:
            pytest.fail("A clean quota record must avoid an inventory walk")

        patch.setattr(object_store, "_committed_usage", unexpected_scan)
        with pytest.raises(ObjectCapacityError):
            objects.put("three", upload, expected_sha256=first.sha256)
        objects.delete(first)
        objects.put("three", upload, expected_sha256=second.sha256)
    os.setxattr(objects.root, object_store._USAGE_ATTRIBUTE, b"broken")
    with pytest.raises(ObjectIntegrityError, match="storage-reconcile-local"):
        objects.delete(second)
    assert objects.reconcile_usage() == (2, 8)
    objects.delete(second)
    assert objects.reconcile_usage() == (1, 4)


@pytest.mark.parametrize("operation", ["put", "delete"])
def test_restart_recovers_capacity_after_namespace_change_before_quota_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    objects = store(tmp_path / "objects", object_limit=4, total_limit=4)
    upload = source(tmp_path, data=b"four")
    digest = checksum(b"four")
    known = objects.put("old", upload, expected_sha256=digest)
    if operation == "put":
        objects.delete(known)
    with monkeypatch.context() as patch:

        def interrupted(root: int, count: int, size: int) -> None:
            raise OSError("interrupted quota commit")

        patch.setattr(object_store, "_save_usage", interrupted)
        with pytest.raises(OSError, match="interrupted quota"):
            if operation == "put":
                objects.put("new", upload, expected_sha256=digest)
            else:
                objects.delete(known)
    restarted = store(objects.root, object_limit=4, total_limit=4)
    if operation == "put":
        with pytest.raises(ObjectCapacityError):
            restarted.put("another", upload, expected_sha256=digest)
        restarted.delete(restarted.stat("new"))
    restarted.put("another", upload, expected_sha256=digest)
    assert restarted.reconcile_usage() == (1, 4)


@pytest.mark.parametrize("operation", ["duplicate", "stat", "materialize", "delete"])
def test_slow_payload_verification_allows_an_independent_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    objects = store(tmp_path / "objects")
    upload = source(tmp_path)
    known = objects.put("slow", upload, expected_sha256=checksum(b"payload"))
    inode = (objects.root / "slow").stat()
    hashing, release = Event(), Event()
    read = os.read

    def slow_payload(fd: int, count: int) -> bytes:
        if current_thread().name.startswith("slow-verify") and os.path.samestat(
            inode, os.fstat(fd)
        ):
            hashing.set()
            assert release.wait(5)
        return read(fd, count)

    def verify() -> None:
        if operation == "duplicate":
            assert objects.put(known.key, upload, expected_sha256=known.sha256) == known
        elif operation == "stat":
            assert objects.stat(known.key) == known
        elif operation == "delete":
            objects.delete(known)
        else:
            assert (
                objects.materialize(
                    known.key,
                    tmp_path / "download",
                    expected_sha256=known.sha256,
                    expected_size_bytes=known.size_bytes,
                )
                == known
            )

    monkeypatch.setattr(os, "read", slow_payload)
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="slow-verify") as slow,
        ThreadPoolExecutor(max_workers=1) as other,
    ):
        verification = slow.submit(verify)
        try:
            assert hashing.wait(5)
            committed = other.submit(objects.put, "fast", upload, expected_sha256=known.sha256)
            assert committed.result(timeout=2).key == "fast"
        finally:
            release.set()
        verification.result(timeout=5)


@pytest.mark.parametrize("replacement", ["identical", "different", "full"])
def test_duplicate_rechecks_its_open_generation_after_concurrent_deletion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: str,
) -> None:
    objects = store(tmp_path / "objects", object_limit=7, total_limit=7)
    upload = source(tmp_path)
    original = objects.put("raced", upload, expected_sha256=checksum(b"payload"))
    opened, release = Event(), Event()
    pin = object_store._pin_current

    def pause_before_pin(
        parent: int,
        name: str,
        fd: int,
        *,
        shared: bool,
        deadline: float,
        checkpoint: Callable[[], None] | None = None,
    ) -> bool:
        if current_thread().name.startswith("verify-duplicate") and not opened.is_set():
            opened.set()
            assert release.wait(5)
        return pin(parent, name, fd, shared=shared, deadline=deadline, checkpoint=checkpoint)

    monkeypatch.setattr(object_store, "_pin_current", pause_before_pin)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="verify-duplicate") as worker:
        result = worker.submit(objects.put, "raced", upload, expected_sha256=original.sha256)
        try:
            assert opened.wait(5)
            objects.delete(original)
            source_file = (
                source(tmp_path, "replacement", b"changed")
                if replacement == "different"
                else upload
            )
            current = objects.put(
                "full" if replacement == "full" else "raced",
                source_file,
                expected_sha256=checksum(source_file.read_bytes()),
            )
        finally:
            release.set()
        if replacement == "identical":
            assert current.version_id != original.version_id and result.result(timeout=5) == current
        else:
            expected = ObjectCapacityError if replacement == "full" else ObjectConflictError
            with pytest.raises(expected):
                result.result(timeout=5)
        assert [item.key for item in objects.inventory()] == [current.key]
        assert objects.stat(current.key) == current


def test_missing_payload_needs_a_durable_unlink_before_quota_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = store(tmp_path / "objects")
    upload = source(tmp_path)
    info = objects.put("nested/saved", upload, expected_sha256=checksum(upload.read_bytes()))
    parent = (objects.root / info.key).parent.stat()
    sync = os.fsync

    def fail_directory_sync(descriptor: int) -> None:
        if os.path.samestat(os.fstat(descriptor), parent):
            raise OSError("directory sync failed")
        sync(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_directory_sync)
        with pytest.raises(OSError, match="directory sync failed"):
            objects.delete_version(info)
        assert not (objects.root / info.key).exists()
        restarted = store(objects.root)
        with pytest.raises(OSError, match="directory sync failed"):
            restarted.assert_payload_absent(info.key)
    restarted.assert_payload_absent(info.key)


def test_missing_payload_directory_cannot_confirm_removal_after_restart(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    upload = source(tmp_path)
    info = objects.put("nested/saved", upload, expected_sha256=checksum(upload.read_bytes()))
    (objects.root / "nested").rename(tmp_path / "offline")
    restarted = store(objects.root)
    with pytest.raises(OSError):
        restarted.assert_payload_absent(info.key)
    assert (tmp_path / "offline" / "saved").exists()


def test_replaced_volume_cannot_confirm_removed_object(tmp_path: Path) -> None:
    objects = store(tmp_path / "objects")
    upload = source(tmp_path)
    info = objects.put("retained", upload, expected_sha256=checksum(upload.read_bytes()))
    objects.root.rename(tmp_path / "unmounted")
    objects.root.mkdir()
    with pytest.raises(ObjectIntegrityError, match="directory identity"):
        objects.assert_payload_absent(info.key)
    assert (tmp_path / "unmounted" / info.key).exists()


def test_local_scope_follows_one_store_across_restarts(tmp_path: Path) -> None:
    root = tmp_path / "objects"
    with ThreadPoolExecutor(max_workers=4) as executor:
        opened = list(executor.map(store, [root] * 8))
    original = opened[0]
    assert {item.scope_id for item in opened} == {original.scope_id}
    original.put("example", source(tmp_path), expected_sha256=checksum(b"payload"))
    assert store(root).scope_id == original.scope_id
    offline = root.rename(tmp_path / "offline")
    assert store(root).scope_id != original.scope_id
    root.rename(tmp_path / "replacement")
    offline.rename(root)
    assert store(root).scope_id == original.scope_id


def test_previous_volume_receipts_remain_valid_but_new_roots_cannot_replay_them(
    tmp_path: Path,
) -> None:
    root = tmp_path / "objects"
    original = store(root)
    info = original.put("example", source(tmp_path), expected_sha256=checksum(b"payload"))
    os.removexattr(root, object_store._SCOPE_ATTRIBUTE)
    old_scope = "local:" + content_hash({"backend": "local", "root": str(root)})
    upgraded = store(root)
    assert upgraded.stat(info.key) == info
    assert upgraded.scope_id == store(root).scope_id == old_scope
    root.rename(tmp_path / "offline")
    assert store(root).scope_id != old_scope


def test_invalid_local_volume_identity_blocks_startup(tmp_path: Path) -> None:
    original = store(tmp_path / "objects")
    os.setxattr(original.root, object_store._SCOPE_ATTRIBUTE, b"broken")
    with pytest.raises(ObjectIntegrityError, match="storage identity"):
        store(original.root)


def test_empty_restore_target_must_have_consistent_capacity_accounting(tmp_path: Path) -> None:
    objects = LocalObjectStore(tmp_path / "objects", max_object_bytes=4, max_total_bytes=4)
    path = tmp_path / "input"
    path.write_bytes(b"four")
    info = objects.put("offline-moved", path, expected_sha256=hashlib.sha256(b"four").hexdigest())
    (objects.root / info.key).rename(tmp_path / "removed-while-offline")
    with pytest.raises(ObjectIntegrityError, match="capacity accounting"):
        objects.assert_empty_store()
    assert objects.reconcile_usage() == (0, 0)
    objects.assert_empty_store()
    assert objects.put("restored", path, expected_sha256=info.sha256).size_bytes == 4


def test_inventory_can_run_while_another_reader_holds_the_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = store(tmp_path / "store")
    monkeypatch.setattr(object_store, "_LOCK_TIMEOUT_SECONDS", 0.1)
    with objects._locked_root(shared=True):
        assert objects.inventory() == ()


@pytest.mark.parametrize("replacement", [False, True])
def test_active_store_cannot_start_a_second_lock_namespace(
    tmp_path: Path, replacement: bool
) -> None:
    objects = store(tmp_path)
    lock = objects.root / ".regimex-lock"
    lock.rename(tmp_path / "previous-lock")
    if replacement:
        lock.touch()
    with pytest.raises(ObjectIntegrityError, match="coordination lock"):
        objects.inventory()
    assert lock.exists() == replacement
