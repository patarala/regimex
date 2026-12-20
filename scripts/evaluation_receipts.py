"""Bind offline benchmark openings to their selected model and population."""

import ast
import errno
import hashlib
import os
import sys
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager, suppress
from functools import lru_cache
from pathlib import Path
from typing import Any

from regimex.json_input import decode_json
from regimex.storage import digest, json_bytes, write_new_file


@lru_cache(maxsize=128)
def _script_imports(source: bytes) -> frozenset[str]:
    # Several scoring helpers are imported only inside the final phase.
    result: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            result.update(name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            result.add(node.module)
    return frozenset(result)


def experiment_sources(
    root: Path, entrypoint: str, *, freeze_later: Collection[str] = ()
) -> dict[str, str]:
    """Bind the package, its environment and the local scripts used by an experiment."""
    excluded = set(freeze_later)
    files = {path: digest(root / path) for path in (".python-version", "pyproject.toml", "uv.lock")}
    # Backends can be loaded dynamically. Pin the whole package as in the
    # training protocol, except for candidates to be selected after reservation.
    package = root / "src/regimex"
    if not (package / "__init__.py").is_file():
        raise ValueError("Missing Regimex source tree")
    for module in sorted(package.rglob("*.py")):
        relative = module.relative_to(root).as_posix()
        if relative not in excluded:
            files[relative] = digest(module)
    script_hashes = script_digests(
        root / "scripts" / f"{entrypoint}.py",
        freeze_later=excluded,
    )
    files.update({f"scripts/{name}.py": value for name, value in script_hashes.items()})
    return files


def script_digests(
    entrypoint: str | Path, *dynamic: str, freeze_later: Collection[str] = ()
) -> dict[str, str]:
    """Collect direct, deferred and explicitly loaded helpers from the command directory."""
    path = Path(entrypoint).resolve()
    scripts = {item.stem: item for item in path.parent.glob("*.py")}
    pending = {path.stem, *dynamic}
    hashes: dict[str, str] = {}
    while pending:
        name = pending.pop()
        if name in hashes or f"scripts/{name}.py" in freeze_later:
            continue
        if name not in scripts:
            raise ValueError(f"Missing experiment script {name}")
        data = scripts[name].read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        pending.update(_script_imports(data).intersection(scripts))
    return hashes


class FrozenInputs:
    """Pin small identity files before loading weights and opening the held-out data."""

    def __init__(self, **files: Path) -> None:
        self._files = {name: (path, digest(path)) for name, path in files.items()}

    def checked(self) -> dict[str, str]:
        for path, fingerprint in self._files.values():
            if digest(path) != fingerprint:
                raise ValueError(f"Evaluation input changed during scoring: {path.name}")
        return {key: value for key, (_, value) in self._files.items()}


def claim_selection(output: Path, selection: object) -> dict[str, str]:
    """Claim a final cohort whose protocol permits only one attempt."""
    if (output / "results.json").exists():
        raise ValueError("This benchmark has already been scored")
    recorded, fingerprint = read_inventory(output / "freeze.json")
    if json_bytes(recorded) != json_bytes(selection):
        raise ValueError("The frozen selection changed before scoring")
    opening = {"freeze_sha256": fingerprint}
    write_new_file(output / "opened.json", json_bytes(opening))
    return opening


@contextmanager
def open_evaluation(output: Path, binding: object, *, phase: str | None = None) -> Iterator[None]:
    if phase is not None and phase not in ("validation", "test"):
        raise ValueError("Unknown evaluation phase")
    result = output / (f"{phase}.json" if phase else "results.json")
    if result.exists():
        raise ValueError("This benchmark has already been scored")
    path = output / (f"{phase}-opened.json" if phase else "opened.json")
    with suppress(FileExistsError):
        write_new_file(path, json_bytes(binding))

    # The opening receipt stays in place after a crash. Its kernel lock is released
    # when the descriptor closes, so a retry can reuse the same immutable binding.
    with path.open("r+b" if sys.platform == "win32" else "rb") as receipt:
        try:
            if sys.platform == "win32":
                import msvcrt

                # Lock beyond EOF so readers can still inspect the receipt.
                receipt.seek(0, os.SEEK_END)
                msvcrt.locking(receipt.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(receipt.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise ValueError("This benchmark is already being scored") from exc
        receipt.seek(0)
        if json_bytes(decode_json(receipt.read())) != json_bytes(binding):
            raise ValueError("The benchmark was opened with different inputs")
        if result.exists():
            raise ValueError("This benchmark has already been scored")
        yield


def check_native_selection(data: Path, frozen: Mapping[str, Any]) -> None:
    inputs = frozen.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("Missing inputs in the frozen selection")
    for filename in ("dataset.json", "reservation.json"):
        if inputs.get(filename) != digest(data / filename):
            raise ValueError("Native population differs from the frozen selection")


def read_inventory(path: Path) -> tuple[dict[str, Any], str]:
    # Local training inventories grow with the number of registered experiments.
    data = path.read_bytes()
    record = decode_json(data)
    if not isinstance(record, dict):
        raise ValueError("Expected a scientific inventory object")
    return record, hashlib.sha256(data).hexdigest()


def checked_protocol_digest(path: Path, design: object) -> str:
    """Check a protocol nested in a reservation and bind the same bytes we inspected."""
    reservation, fingerprint = read_inventory(path)
    if json_bytes(reservation.get("protocol")) != json_bytes(design):
        raise ValueError("The reserved protocol or source changed")
    return fingerprint


def checked_plan_digest(path: Path, design: object) -> str:
    expected = json_bytes(design)
    if path.read_bytes() != expected:
        raise ValueError("Transfer generator or scoring rules differ from the registered design")
    return hashlib.sha256(expected).hexdigest()
