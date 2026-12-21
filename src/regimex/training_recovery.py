"""Private, replaceable recovery state for one active training operation."""

from typing import Protocol

# One row per active neural fit. Leave room for 32,000 measurements alongside
# the network, the best checkpoint and two Adam moments per parameter.
MAX_CHECKPOINT_BYTES = 16 * 1024**2


class TrainingRecovery(Protocol):
    restored_steps: int

    def load(self) -> bytes | None: ...

    def due(self) -> bool: ...

    def save(self, payload: bytes) -> None: ...
