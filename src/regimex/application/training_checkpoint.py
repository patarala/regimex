"""Transfer bounded training state between the compute child and its supervisor."""

import logging
import os
import stat
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

from regimex.storage import open_binary_input
from regimex.training_recovery import MAX_CHECKPOINT_BYTES

_LOG = logging.getLogger("regimex.training")
_INTERVAL_SECONDS = 30.0
_SAVED = "fit-checkpoint.bin"
_INITIAL = "resume-checkpoint.bin"


def _read(path: Path) -> bytes:
    with open_binary_input(path) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_CHECKPOINT_BYTES:
            raise ValueError("Invalid training checkpoint file")
        data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError("Training checkpoint changed during read")
        return data


@dataclass(slots=True)
class CheckpointFiles:
    """The child can write only its scratch directory. The parent owns durability."""

    root: Path
    binding: str
    max_bytes: int = MAX_CHECKPOINT_BYTES
    restored_steps: int = 0
    _next: float = field(default=0.0, init=False)

    def load(self) -> bytes | None:
        try:
            data = _read(self.root / _INITIAL)
            # Include the run, inputs and software in the digest. A retry on a new
            # build must restart even when its model still has the same layout.
            if data[:32] != self._digest(memoryview(data)[32:]):
                raise ValueError("Incompatible training checkpoint")
            return data[32:]
        except FileNotFoundError:
            return None
        except OSError, ValueError:
            _LOG.warning("Ignoring an unreadable or incompatible training checkpoint")
            return None

    def _digest(self, payload: bytes | memoryview) -> bytes:
        digest = sha256(self.binding.encode("ascii"))
        digest.update(payload)
        return digest.digest()

    def due(self) -> bool:
        return monotonic() >= self._next

    def save(self, payload: bytes) -> None:
        self._next = monotonic() + _INTERVAL_SECONDS
        if len(payload) + 32 > min(self.max_bytes, MAX_CHECKPOINT_BYTES):
            self._next = float("inf")
            _LOG.warning("Training checkpoint exceeds the recovery size limit")
            return
        try:
            with NamedTemporaryFile(dir=self.root, delete_on_close=False) as staged:
                staged.write(self._digest(payload))
                staged.write(payload)
                staged.close()
                os.replace(staged.name, self.root / _SAVED)
        except OSError:
            _LOG.warning("Could not write a training checkpoint")


@dataclass(slots=True)
class CheckpointRelay:
    root: Path
    persist: Callable[[bytes], None]
    _sent: tuple[int, int] | None = field(default=None, init=False)

    def stage(self, data: bytes | None) -> None:
        if data is not None:
            with (self.root / _INITIAL).open("xb") as stream:
                stream.write(data)

    def flush(self) -> None:
        path = self.root / _SAVED
        try:
            info = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            return
        revision = (info.st_ino, info.st_mtime_ns)
        if revision != self._sent:
            data = _read(path)
            self.persist(data)
            self._sent = revision
