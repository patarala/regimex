"""Trigger and check one rolling replacement on the disposable workspace API."""

import signal
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from load_environment import Process


@dataclass
class ApiReload:
    signalled: datetime
    read_until: datetime
    replacements: dict[int, str] = field(default_factory=dict)
    retired: dict[int, str] = field(default_factory=dict)
    shutdown: set[int] = field(default_factory=set)
    during: int = 0
    after: Counter[int] = field(default_factory=Counter)

    def observe(self, action: str, pid: int, timestamp: str, expected: int) -> None:
        """Check lifecycle order and count completed status reads in the common window."""
        when = datetime.fromisoformat(timestamp)
        if when < self.signalled:
            if action == "api_stopped":
                raise ValueError("An API process stopped before the reload")
            return
        if action == "api_started":
            if when >= self.read_until or len(self.replacements) != len(self.retired):
                raise ValueError("Unexpected or late replacement API process")
            self.replacements[pid] = timestamp
        elif action == "api_stopped":
            if pid in self.replacements:
                if when < self.read_until or pid in self.shutdown:
                    raise ValueError("Unexpected replacement API process shutdown")
                self.shutdown.add(pid)
            elif (
                when >= self.read_until
                or pid in self.retired
                or len(self.replacements) != len(self.retired) + 1
            ):
                raise ValueError("Missing or late API process handover")
            else:
                self.retired[pid] = timestamp
        elif when < self.read_until:
            if len(self.retired) < expected:
                self.during += 1
            else:
                self.after[pid] += 1

    def report(self, originals: set[int]) -> dict[str, object]:
        if (
            self.retired.keys() != originals
            or len(self.replacements) != len(originals)
            or self.shutdown != self.replacements.keys()
        ):
            raise ValueError("Incomplete API process replacement or shutdown")
        if not self.during or self.after.keys() != self.replacements.keys():
            raise ValueError("Missing signed-in status reads during or after the API reload")
        return {
            "signal_at": self.signalled.isoformat(),
            "read_until": self.read_until.isoformat(),
            "replacement_starts": self.replacements,
            "original_stops": self.retired,
            "status_reads_during": self.during,
            "status_reads_after": self.after,
        }


def reload_during_visits(
    api: Process, k6: Process, console: Path, duration: int, deadline: float
) -> ApiReload | None:
    """Wait for the first VU's checked visit, excluding fixture and k6 setup time."""
    while k6.poll() is None:
        if api.poll() is not None:
            raise RuntimeError("The API supervisor exited before the reload")
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for the API reload marker")
        if console.exists():
            with console.open("rb") as stream:
                line = stream.readline(128)
            if line.startswith(b"REGIMEX_WORKSPACE "):
                # Another user finished first. Keep k6 running to capture its
                # summary and any missing-user or failed-request diagnostics.
                return None
            if line.endswith(b"\n"):
                prefix = b"REGIMEX_API_RELOAD "
                if not line.startswith(prefix) or not line[len(prefix) : -1].isdigit():
                    raise ValueError("Missing or invalid API reload marker")
                end = datetime.fromtimestamp(int(line[len(prefix) :]) / 1000, UTC)
                now = datetime.now(UTC)
                if not 0 < (end - now).total_seconds() <= duration * 2 / 3:
                    raise ValueError("API reload marker outside the browsing window")
                api.send_signal(signal.SIGHUP)
                return ApiReload(now, end)
        time.sleep(0.1)
    # Preserve the k6 exit code, including failures before the first visit.
    return None
