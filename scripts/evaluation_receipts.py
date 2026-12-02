"""Bind offline benchmark openings to their selected model and population."""

import errno
import hashlib
import os
import sys
from contextlib import contextmanager, suppress

from regimex.json_input import decode_json
from regimex.storage import digest, json_bytes, write_new_file


@contextmanager
def open_evaluation(output, binding, *, phase=None):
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


def check_native_selection(data, frozen):
    for filename in ("dataset.json", "reservation.json"):
        if frozen["inputs"].get(filename) != digest(data / filename):
            raise ValueError("Native population differs from the frozen selection")


def read_inventory(path):
    # Local training inventories grow with the number of registered experiments.
    data = path.read_bytes()
    record = decode_json(data)
    if not isinstance(record, dict):
        raise ValueError("Expected a scientific inventory object")
    return record, hashlib.sha256(data).hexdigest()


def checked_plan_digest(path, design):
    expected = json_bytes(design)
    if path.read_bytes() != expected:
        raise ValueError("Transfer generator or scoring rules differ from the registered design")
    return hashlib.sha256(expected).hexdigest()
