"""Keep a disposable load fixture alive long enough to clean up on driver loss."""

import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable


def run_supervisor(command: list[str], *, pass_fds: tuple[int, ...] = ()) -> int:
    # Only the driver holds the write end. Losing the whole terminal group
    # closes the pipe even when the driver cannot run a signal handler.
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, start_new_session=True, pass_fds=pass_fds
    ) as supervisor:
        try:
            return supervisor.wait()
        finally:
            assert supervisor.stdin is not None
            supervisor.stdin.close()
            supervisor.wait()


def run_workspace(work: Callable[[], None]) -> None:
    signal.signal(signal.SIGTERM, lambda number, _frame: sys.exit(128 + number))
    if sys.argv[1:2] != ["--watch-driver"]:
        command = [sys.executable, sys.argv[0], "--watch-driver", *sys.argv[1:]]
        status = run_supervisor(command)
        raise SystemExit(status if status >= 0 else 128 - status)

    del sys.argv[1]

    def watch_driver() -> None:
        os.read(sys.stdin.fileno(), 1)
        # Interrupt even a blocking wait for k6 so ExitStack can stop the
        # workers, the separate API supervisor and PostgreSQL in order.
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch_driver, daemon=True).start()
    work()
