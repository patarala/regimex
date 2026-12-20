"""Dependency-free resource failures shared by backends and computation workers."""

import os

MIN_WORKER_MEMORY_BYTES = 128 * 1024**2
WORKER_MEMORY_REQUIREMENT = (
    f"An isolated worker needs at least {MIN_WORKER_MEMORY_BYTES // 1024**2} MiB "
    "of virtual address space to start."
)


class ResourceBudgetExceeded(RuntimeError):
    """Valid computation inputs cannot be processed within the assigned budget."""


class TimeBudgetExceeded(ResourceBudgetExceeded):
    """The worker's elapsed-time limit was reached."""


class ThreadBudgetExceeded(ResourceBudgetExceeded):
    """The process cannot supply the requested CPU thread count."""


def require_thread_budget(requested: int) -> None:
    """Check the inherited hard limit before starting native computation."""
    configured = os.environ.get("OMP_THREAD_LIMIT")
    if configured is None:
        return
    value = configured.strip()
    try:
        if not value.isascii() or not value.isdecimal():
            raise ValueError
        limit = int(value)
        if limit < 1:
            raise ValueError
    except ValueError:
        raise ThreadBudgetExceeded("OMP_THREAD_LIMIT must be a positive decimal integer.") from None
    if requested > limit:
        raise ThreadBudgetExceeded(
            f"Requested {requested} CPU threads but OMP_THREAD_LIMIT permits {limit}."
        )
