"""Worker-local verified bundles, reader pins and budgeted eviction."""

import fcntl
import os
import re
import shutil
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from regimex.application.service import AnalysisService, materialize_bundle
from regimex.computation_worker import ComputationFailure
from regimex.infrastructure.object_store import ObjectCapacityError
from regimex.model_bundles import BundleIntegrityError, verify_model_bundle
from regimex.resource_limits import TimeBudgetExceeded
from regimex.service_contracts import ModelRecord
from regimex.storage_contracts import StorageBusy

_ENTRY_NAME = re.compile(r"[0-9a-f]{64}-[0-9a-f]{64}")
_DAMAGED = ".damaged-"


class CachedBundleIntegrityError(BundleIntegrityError):
    """Damage to an admitted local copy can be repaired from the registered objects."""

    def __init__(self) -> None:
        super().__init__("The worker's cached copy of the model failed its integrity check.")


def _cached_bundle_bytes(root: Path, *, checkpoint: Callable[[], None] | None = None) -> int:
    """Count the entire entry or propagate the I/O error before admitting another bundle."""
    total = 0
    directories = [os.fspath(root)]
    while directories:
        with os.scandir(directories.pop()) as entries:
            for index, entry in enumerate(entries):
                if checkpoint is not None and index % 64 == 0:
                    checkpoint()
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    directories.append(entry.path)
                elif stat.S_ISREG(info.st_mode):
                    total += info.st_size
                else:
                    raise BundleIntegrityError(
                        "model cache must contain regular files and directories"
                    )
    return total


def _raise_walk_error(error: OSError) -> None:
    raise error


def _discard_incoming_bundle(path: Path) -> None:
    for parent, _, _ in os.walk(path, followlinks=False, onerror=_raise_walk_error):
        Path(parent).chmod(0o700)
    shutil.rmtree(path)


def _publish_cached_bundle(incoming: Path, destination: Path) -> None:
    """Publish the directory only after all verified files and directories are read-only."""
    for parent, directories, names in os.walk(incoming, onerror=_raise_walk_error):
        for name in names:
            (Path(parent) / name).chmod(0o400)
        for name in directories:
            (Path(parent) / name).chmod(0o500)
    incoming.chmod(0o500)
    incoming.rename(destination)


def _mark_damaged(path: Path) -> None:
    # A reader still holds its pin here (or admission holds the writer lock), so
    # the marker always belongs to this copy and cannot invalidate a replacement.
    with suppress(FileExistsError):
        path.with_name(_DAMAGED + path.name).touch(mode=0o600, exist_ok=False)


def _can_retire(path: Path) -> bool:
    # Callers hold the writer lock, so no new reader can pin the entry before rename.
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def _retire(path: Path) -> None:
    # An interrupted removal is cleaned as an incoming directory on the next admission.
    retired = path.with_name(".incoming-retired")
    path.rename(retired)
    _discard_incoming_bundle(retired)
    path.with_name(_DAMAGED + path.name).unlink(missing_ok=True)


def _make_cache_space(entries: list[tuple[int, Path, int]], shortage: int) -> None:
    if shortage <= 0:
        return
    victims = []
    for _, path, size in sorted(entries):
        if not _can_retire(path):
            continue
        victims.append(path)
        shortage -= size
        if shortage <= 0:
            break
    if shortage > 0:
        raise ObjectCapacityError("model cache capacity is exhausted")
    for path in victims:
        _retire(path)


def _cache_directories(
    cache: Path, destination: Path, *, checkpoint: Callable[[], None] | None = None
) -> set[Path]:
    entries = set()
    damage_markers = []
    for path in cache.iterdir():
        if checkpoint is not None:
            checkpoint()
        if path.name == ".lock":
            continue
        mode = path.stat(follow_symlinks=False).st_mode
        if path.name.startswith(".incoming-") and stat.S_ISDIR(mode):
            # No other writer can own an incoming entry under this lock.
            _discard_incoming_bundle(path)
        elif path.name.startswith(_DAMAGED):
            if _ENTRY_NAME.fullmatch(path.name.removeprefix(_DAMAGED)) is None or not stat.S_ISREG(
                mode
            ):
                raise ValueError("model cache contains an unexpected damage marker")
            damage_markers.append(path)
        elif _ENTRY_NAME.fullmatch(path.name) is None:
            raise ValueError("model cache contains an unexpected entry")
        elif not stat.S_ISDIR(mode):
            raise ValueError("model cache entries must be regular directories")
        else:
            entries.add(path)

    # Finish interrupted retirements before reusing the retirement directory.
    for marker in damage_markers:
        damaged = cache / marker.name.removeprefix(_DAMAGED)
        if damaged not in entries:
            marker.unlink()
        elif _can_retire(damaged):
            _retire(damaged)
            entries.remove(damaged)
        elif damaged == destination:
            raise StorageBusy()
    return entries


def _verify_cache_files(service: AnalysisService, model: ModelRecord, path: Path) -> None:
    descriptor = service.registry.get(model.architecture_id)
    verify_model_bundle(
        path,
        manifest_sha256=model.bundle_sha256,
        architecture_id=descriptor.architecture_id,
        implementation_version=descriptor.implementation_version,
    )


def _acquire_bundle(
    service: AnalysisService, model: ModelRecord, heartbeat: Callable[[], None] | None
) -> tuple[Path, int]:
    """Admit and pin a verified immutable bundle while holding the cache-wide writer lock."""
    required = model.manifest.size_bytes + sum(info.size_bytes for info in model.members.values())
    if required > service.cache_budget_bytes:
        raise ObjectCapacityError("model cache capacity is exhausted")
    cache = service.work_root / "model-cache"
    cache.mkdir(mode=0o700, exist_ok=True)
    cache_info = cache.stat(follow_symlinks=False)
    if (
        not stat.S_ISDIR(cache_info.st_mode)
        or cache_info.st_uid != os.geteuid()
        or cache_info.st_mode & 0o022
    ):
        raise ValueError("model cache must be a worker-owned directory without other writers")
    destination = cache / f"{model.bundle_sha256}-{model.inference_policy_sha256}"
    lock = os.open(cache / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        lock_info = os.fstat(lock)
        if (
            not stat.S_ISREG(lock_info.st_mode)
            or lock_info.st_uid != os.geteuid()
            or lock_info.st_nlink != 1
            or lock_info.st_mode & 0o022
        ):
            raise ValueError("model cache lock must be an unshared worker-owned regular file")
        deadline = time.monotonic() + service.time_budget_seconds

        def checkpoint(*, waiting_for_lock: bool = False) -> None:
            if heartbeat is not None:
                heartbeat()
            if time.monotonic() >= deadline:
                if waiting_for_lock:
                    raise StorageBusy()
                raise TimeBudgetExceeded("Loading the model exceeded the worker time budget.")

        while True:
            checkpoint(waiting_for_lock=True)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.05)
        exists = False
        used = 0
        entries = []
        for entry in _cache_directories(cache, destination, checkpoint=checkpoint):
            try:
                size = _cached_bundle_bytes(entry, checkpoint=checkpoint)
                if entry == destination and size != required:
                    _verify_cache_files(service, model, entry)
                    raise ValueError("registered model size differs from its verified bundle")
            except BundleIntegrityError as exc:
                _mark_damaged(entry)
                if entry == destination:
                    raise CachedBundleIntegrityError() from exc
                # An unrelated damaged entry can be cleared now, unless another reader owns it.
                if not _can_retire(entry):
                    raise StorageBusy() from exc
                _retire(entry)
                continue
            used += size
            if entry == destination:
                exists = True
            else:
                entries.append((entry.stat().st_mtime_ns, entry, size))
        _make_cache_space(entries, used + (0 if exists else required) - service.cache_budget_bytes)
        if not exists:
            # Keep both names in the same parent so a sealed directory can be renamed.
            incoming = cache / ".incoming-bundle"
            try:
                materialize_bundle(
                    service.store,
                    model,
                    incoming,
                    before_copy=lambda _: checkpoint(),
                    checkpoint=checkpoint,
                )
                _verify_cache_files(service, model, incoming)
                checkpoint()
                _publish_cached_bundle(incoming, destination)
            finally:
                if incoming.exists():
                    _discard_incoming_bundle(incoming)
        pin = os.open(destination, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(pin, fcntl.LOCK_SH)
            os.utime(pin)
            return destination, pin
        except BaseException:
            os.close(pin)
            raise
    finally:
        os.close(lock)


@contextmanager
def pinned_bundle(
    service: AnalysisService, model: ModelRecord, *, heartbeat: Callable[[], None] | None = None
) -> Iterator[Path]:
    path, pin = _acquire_bundle(service, model, heartbeat)
    try:
        yield path
    except (ValueError, ComputationFailure) as error:
        if isinstance(error, ValueError) or error.failure.code == "incompatible_artifact":
            # A codec can fail on data inside a valid archive. Check the registered
            # envelope while this reader still pins the exact copy that failed.
            try:
                _verify_cache_files(service, model, path)
            except BundleIntegrityError as exc:
                _mark_damaged(path)
                raise CachedBundleIntegrityError() from exc
            except ValueError, OSError:
                pass
        raise
    finally:
        os.close(pin)
