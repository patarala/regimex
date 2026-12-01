"""Worker-local verified bundles, reader pins and budgeted eviction."""

import fcntl
import os
import re
import shutil
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from regimex.application.service import AnalysisService, materialize_bundle
from regimex.infrastructure.object_store import ObjectCapacityError
from regimex.model_bundles import verify_model_bundle
from regimex.service_contracts import ModelRecord


def _cached_bundle_bytes(root: Path) -> int:
    """Count the entire entry or propagate the I/O error before admitting another bundle."""
    total = 0
    directories = [os.fspath(root)]
    while directories:
        with os.scandir(directories.pop()) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    directories.append(entry.path)
                elif stat.S_ISREG(info.st_mode):
                    total += info.st_size
                else:
                    raise ValueError("model cache must contain regular files and directories")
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


def _make_cache_space(entries: list[tuple[int, Path, int]], shortage: int) -> None:
    if shortage <= 0:
        return
    victims = []
    for _, path, size in sorted(entries):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            continue
        finally:
            os.close(fd)
        # New readers cannot pin a victim until this admission releases the cache-wide lock.
        victims.append(path)
        shortage -= size
        if shortage <= 0:
            break
    if shortage > 0:
        raise ObjectCapacityError("model cache capacity is exhausted")
    for path in victims:
        # An interrupted removal is cleaned as an incoming directory on the next admission.
        retired = path.with_name(".incoming-retired")
        path.rename(retired)
        _discard_incoming_bundle(retired)


def _acquire_bundle(
    service: AnalysisService, model: ModelRecord, heartbeat: Callable[[], None] | None
) -> tuple[Path, int]:
    """Admit and pin a verified immutable bundle while holding the cache-wide writer lock."""
    cache = service.work_root / "model-cache"
    cache.mkdir(mode=0o700, exist_ok=True)
    if cache.is_symlink():
        raise ValueError("model cache cannot be a symbolic link")
    destination = cache / f"{model.bundle_sha256}-{model.inference_policy_sha256}"
    lock = os.open(cache / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(lock).st_mode):
            raise ValueError("model cache lock must be a regular file")
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if heartbeat is not None:
                    heartbeat()
                time.sleep(0.05)
        exists = destination.exists() or destination.is_symlink()
        used = 0
        entries = []
        for entry in cache.iterdir():
            if entry.name == ".lock":
                continue
            if entry.name.startswith(".incoming-") and entry.is_dir() and not entry.is_symlink():
                # No other writer can own an incoming entry under this lock.
                _discard_incoming_bundle(entry)
                continue
            if re.fullmatch(r"[0-9a-f]{64}-[0-9a-f]{64}", entry.name) is None:
                raise ValueError("model cache contains an unexpected entry")
            if not entry.is_dir() or entry.is_symlink():
                raise ValueError("model cache entries must be regular directories")
            size = _cached_bundle_bytes(entry)
            used += size
            if entry != destination:
                entries.append((entry.stat().st_mtime_ns, entry, size))
        required = model.manifest.size_bytes + sum(
            info.size_bytes for info in model.members.values()
        )
        if required > service.cache_budget_bytes:
            raise ObjectCapacityError("model cache capacity is exhausted")
        _make_cache_space(entries, used + (0 if exists else required) - service.cache_budget_bytes)
        if not exists:
            # Keep both names in the same parent so a sealed directory can be renamed.
            incoming = cache / ".incoming-bundle"
            try:
                materialize_bundle(
                    service.store,
                    model,
                    incoming,
                    before_copy=None if heartbeat is None else lambda _: heartbeat(),
                    checkpoint=heartbeat,
                )
                descriptor = service.registry.get(model.architecture_id)
                verify_model_bundle(
                    incoming,
                    manifest_sha256=model.bundle_sha256,
                    architecture_id=descriptor.architecture_id,
                    implementation_version=descriptor.implementation_version,
                )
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
    finally:
        os.close(pin)
