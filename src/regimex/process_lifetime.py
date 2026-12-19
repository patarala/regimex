"""Lifetime of child processes supervised by the service."""

import ctypes
import math
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress


def bind_to_parent(parent: int) -> bool:
    # Linux delivers the signal even while the child is blocked in native I/O.
    # Check again after prctl in case the coordinator died before registration.
    if sys.platform == "linux":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            return False
    return os.getppid() == parent


def child_finished(child: subprocess.Popen[bytes]) -> bool:
    # Keep the leader waitable until all group signals have been sent. Reaping
    # it here would allow its numeric PID/PGID to be reused by another process.
    return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


@contextmanager
def child_exit_waiter(child: subprocess.Popen[bytes]) -> Iterator[Callable[[float], None]]:
    """Wake at exit or the next budget check, leaving the group leader waitable."""
    try:
        fd = os.pidfd_open(child.pid)
    except (AttributeError, OSError):
        # Older kernels and restricted containers can still use waitid polling.
        yield time.sleep
        return
    try:
        events = select.poll()
        events.register(fd, select.POLLIN)

        def wait(seconds: float) -> None:
            events.poll(math.ceil(seconds * 1000))

        yield wait
    finally:
        os.close(fd)


def stop_child_group(child: subprocess.Popen[bytes]) -> None:
    # The session leader can finish before its descendants. Keep the grace
    # period and forced cleanup scoped to the group created for this child.
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait(timeout=5)
        return

    # A waitable leader keeps its PGID reserved. killpg(pgid, 0) would see
    # that leader for the entire grace period even after all work has exited.
    if not child_finished(child) or has_group_members(child.pid):
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            if child_finished(child) and not has_group_members(child.pid):
                break
            time.sleep(0.05)
    with suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGKILL)
    child.wait(timeout=5)


def has_group_members(leader: int) -> bool:
    try:
        with os.scandir("/proc") as entries:
            for entry in entries:
                if entry.name.isdecimal() and int(entry.name) != leader:
                    try:
                        if os.getpgid(int(entry.name)) == leader:
                            return True
                    except ProcessLookupError:
                        continue
    except OSError:
        # An unavailable process table still permits group-wide cleanup.
        return True
    return False
