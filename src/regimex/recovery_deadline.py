"""One monotonic deadline for database work and isolated object transfers."""

import time

RECOVERY_TIMEOUT = "Offline recovery exceeded its wall-time budget."


def check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError(RECOVERY_TIMEOUT)
