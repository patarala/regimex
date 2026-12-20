"""Computation limits cover metadata, late output and process descendants."""

import ctypes
import errno
import json
import os
import resource
import signal
import subprocess
import sys
import time
from contextlib import nullcontext, suppress
from os import stat_result
from pathlib import Path
from subprocess import Popen
from types import SimpleNamespace
from typing import Any, cast

import pytest

import regimex.computation_worker as computation_worker
from regimex import process_lifetime
from regimex.computation_worker import (
    ChildLimits,
    ComputationCancelled,
    ComputationFailure,
    supervise_child,
)
from regimex.data_catalog import NoValidationDirections
from regimex.process_lifetime import child_exit_waiter, child_finished, stop_child_group
from regimex.resource_limits import ResourceBudgetExceeded, ThreadBudgetExceeded, TimeBudgetExceeded

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux child supervision")


def test_worker_defers_catalog_and_scientific_imports_until_task_selection() -> None:
    script = """
import sys
import regimex.computation_worker
assert "regimex.data_catalog" not in sys.modules
import regimex.application.admin_computation
for module in ("numpy", "torch", "sklearn", "regimex.application.training",
               "regimex.application.training_progress", "regimex.market"):
    assert module not in sys.modules, module
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_training_child_starts_at_fit_threads_and_budgets_cpu_for_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OMP_THREAD_LIMIT", "2")
    limits = ChildLimits(15, 1024**3, 1024**2, 2, initial_threads=1)
    computation_worker.write_child_request({}, tmp_path, limits)
    environment = computation_worker.child_environment(tmp_path, limits)
    assert environment["OMP_THREAD_LIMIT"] == "2"
    assert {
        environment[key] for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    } == {"1"}
    script = """
import os, resource, sys
from pathlib import Path
from types import SimpleNamespace
from regimex.computation_worker import _child_main
root = Path(sys.argv[1])
def compute(payload, directory):
    return {"cpu_seconds": resource.getrlimit(resource.RLIMIT_CPU)[0]}
sys.modules["regimex.application.model_probe"] = SimpleNamespace(compute=compute)
request = root / "child-request.json"
sys.exit(_child_main(request, root, os.getppid(), 1024**3, 15, 1024**2, "model_probe"))
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], env=environment, check=True)
    inherited, _ = resource.getrlimit(resource.RLIMIT_CPU)
    expected = 30 if inherited == resource.RLIM_INFINITY else min(inherited, 30)
    assert json.loads((tmp_path / "child-result.json").read_bytes()) == {"cpu_seconds": expected}

    monkeypatch.setenv("OMP_THREAD_LIMIT", "1")
    with pytest.raises(ThreadBudgetExceeded) as caught:
        computation_worker.child_environment(tmp_path, limits)
    failure = computation_worker.resource_failure(caught.value)
    assert failure is not None and failure.code == "capacity_limit" and not failure.retryable


def test_finished_leader_stays_waitable_until_group_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    calls: list[int] = []
    real_killpg = os.killpg

    def signal_owned_group(pgid: int, signum: int) -> None:
        assert pgid == child.pid
        status = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        assert status is not None and status.si_pid == child.pid
        assert child.returncode is None
        calls.append(signum)
        real_killpg(pgid, signum)

    try:
        deadline = time.monotonic() + 5
        while not child_finished(child):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        monkeypatch.setattr(os, "killpg", signal_owned_group)
        stop_child_group(child)
        assert child.returncode == 0
        assert signal.SIGTERM in calls and signal.SIGKILL in calls
        with pytest.raises(ChildProcessError):
            os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG)
    finally:
        # Only reap our known child; never signal a PGID after it has been reaped.
        child.wait(timeout=5)


def test_exit_notification_does_not_reap_the_leader(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        os.close(os.pidfd_open(os.getpid()))
    except AttributeError, OSError:
        pytest.skip("pidfd_open is unavailable")

    def unexpected_sleep(seconds: float) -> None:
        pytest.fail(f"worker slept for a full {seconds}s polling interval")

    with Popen([sys.executable, "-c", "pass"]) as child:
        monkeypatch.setattr(process_lifetime, "time", SimpleNamespace(sleep=unexpected_sleep))
        with child_exit_waiter(child) as wait:
            wait(5)
        assert child_finished(child)
        assert child.returncode is None
        assert child.wait(timeout=5) == 0


@pytest.mark.parametrize("unsupported", [False, True])
def test_exit_checks_still_run_without_pidfd(
    monkeypatch: pytest.MonkeyPatch, unsupported: bool
) -> None:
    def denied(pid: int) -> int:
        raise PermissionError

    if unsupported:
        monkeypatch.delattr(os, "pidfd_open", raising=False)
    else:
        monkeypatch.setattr(os, "pidfd_open", denied, raising=False)
    delays: list[float] = []
    monkeypatch.setattr(process_lifetime, "time", SimpleNamespace(sleep=delays.append))
    with Popen([sys.executable, "-c", "pass"]) as child, child_exit_waiter(child) as wait:
        wait(0.05)
    assert delays == [0.05]


def test_fast_child_completes_with_one_second_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = subprocess.Popen

    def fast_child(*args: Any, **kwargs: Any) -> Popen[bytes]:
        return cast(
            Popen[bytes],
            launch(
                [
                    sys.executable,
                    "-c",
                    "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('{}')",
                    str(tmp_path / "child-result.json"),
                ],
                **kwargs,
            ),
        )

    monkeypatch.setattr(subprocess, "Popen", fast_child)
    assert (
        supervise_child(
            {}, tmp_path, limits=ChildLimits(1, 1024**3, 4096, 1), heartbeat=lambda: None
        )
        == {}
    )


def test_temporary_files_in_the_child_count_toward_its_own_scratch_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "job"
    scratch.mkdir()
    inherited = tmp_path / "parent-temp"
    inherited.mkdir()
    monkeypatch.setenv("TMPDIR", str(inherited))
    script = """
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys
with NamedTemporaryFile(delete=False) as temporary:
    temporary.write(b'x' * 8192)
(Path(sys.argv[1]) / 'child-result.json').write_text('{}')
"""
    real_launch = subprocess.Popen

    def child(*args: Any, **kwargs: Any) -> Popen[bytes]:
        return cast(
            Popen[bytes], real_launch([sys.executable, "-c", script, str(scratch)], **kwargs)
        )

    monkeypatch.setattr(subprocess, "Popen", child)
    with pytest.raises(ComputationFailure, match="scratch"):
        supervise_child(
            {}, scratch, limits=ChildLimits(5, 1024**3, 4096, 1), heartbeat=lambda: None
        )
    assert list(inherited.iterdir()) == []
    assert any(p.stat().st_size == 8192 for p in scratch.iterdir())


@pytest.mark.parametrize("leader_outcome", ["success", "cancelled"])
@pytest.mark.parametrize("descendant_stop", ["graceful", "forced", "oversized"])
def test_supervisor_stops_its_descendants_after_leader_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    leader_outcome: str,
    descendant_stop: str,
) -> None:
    # Adopt this fixture's orphan so the test can reap it instead of leaving a
    # zombie for the host's init. Restore the original process setting afterward.
    libc = ctypes.CDLL(None, use_errno=True)
    previous_subreaper = ctypes.c_int()
    assert libc.prctl(37, ctypes.byref(previous_subreaper), 0, 0, 0) == 0
    assert libc.prctl(36, 1, 0, 0, 0) == 0
    script = """
import os
import signal
import sys
import time
from pathlib import Path
root = Path(sys.argv[1])
if os.fork() == 0:
    def graceful_stop(signum, frame):
        time.sleep(0.1)
        if sys.argv[3] == 'oversized':
            (root / 'late-output').write_bytes(b'x' * 8192)
        (root / 'graceful-stop').touch()
        sys.exit(0)
    signal.signal(signal.SIGTERM, signal.SIG_IGN if sys.argv[3] == 'forced' else graceful_stop)
    (root / 'descendant.tmp').write_text(str(os.getpid()))
    (root / 'descendant.tmp').rename(root / 'descendant.pid')
    while True:
        time.sleep(0.01)
while not (root / 'descendant.pid').exists():
    time.sleep(0.01)
if sys.argv[2] == 'success':
    (root / 'child-result.json').write_text('{}')
    sys.exit(0)
while True:
    time.sleep(0.01)
"""
    original_launch = subprocess.Popen
    children: list[Popen[bytes]] = []
    descendant: int | None = None
    unrelated = original_launch(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )

    def launch(*args: Any, **kwargs: Any) -> Popen[bytes]:
        child = cast(
            Popen[bytes],
            original_launch(
                [sys.executable, "-c", script, str(tmp_path), leader_outcome, descendant_stop],
                **kwargs,
            ),
        )
        children.append(child)
        return child

    def heartbeat() -> None:
        nonlocal descendant
        ready = tmp_path / "descendant.pid"
        deadline = time.monotonic() + 5
        while not ready.exists():
            assert time.monotonic() < deadline, "fixture descendant did not start"
            time.sleep(0.01)
        descendant = int(ready.read_text())
        if leader_outcome == "cancelled":
            raise ComputationCancelled()

    try:
        monkeypatch.setattr(subprocess, "Popen", launch)
        limits = ChildLimits(10, 1024**3, 4096, 1)
        if leader_outcome == "cancelled":
            with pytest.raises(ComputationCancelled):
                supervise_child({}, tmp_path, limits=limits, heartbeat=heartbeat)
        elif descendant_stop == "oversized":
            with pytest.raises(ComputationFailure) as error:
                supervise_child({}, tmp_path, limits=limits, heartbeat=heartbeat)
            assert error.value.failure.code == "capacity_limit"
            assert "scratch" in str(error.value)
        else:
            assert supervise_child({}, tmp_path, limits=limits, heartbeat=heartbeat) == {}
        assert len(children) == 1 and children[0].poll() is not None
        assert descendant is not None
        # KILL delivery is asynchronous; wait only for this known descendant.
        deadline = time.monotonic() + 5
        while True:
            reaped, status = os.waitpid(descendant, os.WNOHANG)
            if reaped == descendant:
                descendant = None
                break
            assert time.monotonic() < deadline, "computation descendant survived supervision"
            time.sleep(0.01)
        if descendant_stop != "forced":
            assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
            assert (tmp_path / "graceful-stop").exists()
        else:
            assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL
        assert unrelated.poll() is None
    finally:
        for child in (*children, unrelated):
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=5)
        if descendant is not None:
            os.waitpid(descendant, 0)
        assert libc.prctl(36, previous_subreaper.value, 0, 0, 0) == 0


@pytest.mark.parametrize(
    ("failure", "expected_code", "reason", "retryable"),
    [
        (ResourceBudgetExceeded("private allocation details"), "capacity_limit", "resource", False),
        (TimeBudgetExceeded("private timing details"), "capacity_limit", "time limit", False),
        (MemoryError("private allocation details"), "capacity_limit", "memory", False),
        (OSError(errno.ENOMEM, "private allocation"), "capacity_limit", "memory", False),
        (OSError(errno.ENOSPC, "private path"), "capacity_limit", "disk space", False),
        (OSError(errno.EDQUOT, "private quota"), "capacity_limit", "disk space", False),
        (OSError(errno.EFBIG, "private path"), "capacity_limit", "file size", False),
        (ValueError("private validation details"), "invalid_data", "validation", False),
        (NoValidationDirections(), "invalid_data", "observed direction", False),
        (ImportError("private module path"), "unsupported_configuration", "backend", False),
        (
            OSError(errno.EIO, "private provider credentials"),
            "infrastructure_failure",
            "service",
            True,
        ),
    ],
)
def test_budget_failures_remain_distinct_from_invalid_inputs(
    failure: Exception, expected_code: str, reason: str, retryable: bool
) -> None:
    result = computation_worker._failure_from_exception(failure)
    assert result.code == expected_code
    assert result.retryable == retryable
    assert reason in result.message
    assert "private" not in result.message


def test_memory_failure_wrapped_by_dynamic_loader_is_not_a_missing_backend() -> None:
    error = ImportError("private library path: failed to map segment from shared object")
    outer = RuntimeError("private import details")
    outer.__cause__ = error
    failure = computation_worker._failure_from_exception(outer)
    assert failure.code == "capacity_limit" and not failure.retryable
    assert "memory" in failure.message and "private" not in failure.message


def test_worker_limits_fit_within_the_inherited_service_limits() -> None:
    script = """
import resource
from regimex.computation_worker import set_child_file_and_memory_limits, set_child_limit
resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 2048))
resource.setrlimit(resource.RLIMIT_CPU, (2, 4))
set_child_file_and_memory_limits(2**30, 4096)
set_child_limit(resource.RLIMIT_CPU, 30, 31)
assert resource.getrlimit(resource.RLIMIT_FSIZE) == (1024, 2048)
assert resource.getrlimit(resource.RLIMIT_CPU) == (2, 4)
"""
    subprocess.run([sys.executable, "-c", script], timeout=10, check=True)


@pytest.mark.parametrize(
    ("requested", "inherited"),
    [(96 * 1024**2, resource.RLIM_INFINITY), (1024**3, 112 * 1024**2)],
)
def test_worker_checks_effective_address_space_before_importing_native_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requested: int, inherited: int
) -> None:
    original = resource.getrlimit

    def getlimit(kind: int) -> tuple[int, int]:
        if kind == resource.RLIMIT_AS:
            return inherited, resource.RLIM_INFINITY
        return original(kind)

    monkeypatch.setattr(resource, "getrlimit", getlimit)
    with pytest.raises(ComputationFailure, match="128 MiB") as error:
        computation_worker.child_environment(tmp_path, ChildLimits(10, requested, 4096, 1))
    assert error.value.failure.code == "capacity_limit"
    assert not error.value.failure.retryable


def test_worker_accepts_the_exact_address_space_minimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    limit = 128 * 1024**2
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (limit, resource.RLIM_INFINITY))
    computation_worker.child_environment(tmp_path, ChildLimits(10, limit, 4096, 1))


def test_unexplained_worker_exit_does_not_imply_memory_exhaustion(tmp_path: Path) -> None:
    with pytest.raises(ComputationFailure) as error:
        computation_worker.read_child_result(tmp_path, 1)
    assert error.value.failure.code == "infrastructure_failure"


def test_real_address_space_limit_stops_allocations_after_worker_startup(tmp_path: Path) -> None:
    script = """
import mmap, os, sys
from pathlib import Path
from types import SimpleNamespace
from regimex.computation_worker import _child_main
root = Path(sys.argv[1])
def compute(payload, directory):
    with mmap.mmap(-1, 2**30):
        return {}
sys.modules["regimex.application.model_probe"] = SimpleNamespace(compute=compute)
request = root / "child-request.json"
sys.exit(_child_main(request, root, os.getppid(), 2**30, 15, 4096, "model_probe"))
"""
    limits = ChildLimits(15, 2**30, 4096, 1)
    computation_worker.write_child_request({}, tmp_path, limits)
    child = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env=computation_worker.child_environment(tmp_path, limits),
        timeout=20,
    )
    with pytest.raises(ComputationFailure, match="memory") as error:
        computation_worker.read_child_result(tmp_path, child.returncode)
    assert error.value.failure.code == "capacity_limit"
    assert not (tmp_path / "child-result.json").exists()


@pytest.mark.parametrize("reason", [MemoryError(), OSError(errno.ENOMEM, "private device")])
def test_memory_exhaustion_while_recording_a_failure_keeps_the_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: Exception
) -> None:
    def full(path: Path, data: bytes) -> int:
        raise reason

    monkeypatch.setattr(Path, "write_bytes", full)
    code = computation_worker.record_child_failure(tmp_path, ValueError("private"), analysis=True)
    with pytest.raises(ComputationFailure, match="memory") as error:
        computation_worker.read_child_result(tmp_path, code)
    assert error.value.failure.code == "capacity_limit"
    assert "private" not in error.value.failure.message


def test_full_scratch_disk_can_report_failure_without_a_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(path: Path, data: bytes) -> int:
        raise OSError(errno.ENOSPC, "private device")

    monkeypatch.setattr(Path, "write_bytes", full)
    code = computation_worker.record_child_failure(tmp_path, ValueError("private"), analysis=True)
    with pytest.raises(ComputationFailure, match="insufficient storage") as failure:
        computation_worker.read_child_result(tmp_path, code)
    assert failure.value.failure.code == "capacity_limit"


@pytest.mark.parametrize(
    ("exit_code", "reason"),
    [(72, "memory"), (-signal.SIGXCPU, "CPU time"), (-signal.SIGKILL, "may have been")],
)
def test_child_exit_retains_the_known_reason_without_guessing_why_it_was_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int, reason: str
) -> None:
    original_launch = subprocess.Popen

    def launch(*args: Any, **kwargs: Any) -> Popen[bytes]:
        script = """
import os
import sys
from pathlib import Path
(Path(sys.argv[2]) / 'child-failure.json').write_bytes(b'{\"code\":')
print('private worker details', flush=True)
code = int(sys.argv[1])
if code < 0:
    os.kill(os.getpid(), -code)
sys.exit(code)
"""
        return cast(
            Popen[bytes],
            original_launch(
                [sys.executable, "-c", script, str(exit_code), str(tmp_path)], **kwargs
            ),
        )

    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(ComputationFailure) as error:
        supervise_child(
            {}, tmp_path, limits=ChildLimits(5, 1024**3, 4096, 1), heartbeat=lambda: None
        )
    assert error.value.failure.code == "capacity_limit"
    assert reason in error.value.failure.message
    assert "private" not in error.value.failure.message


def test_scratch_check_propagates_directory_read_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nested = tmp_path / "weights"
    nested.mkdir()
    (nested / "data").write_bytes(b"x" * 256)
    scan = os.scandir

    def fail_read(path: str | Path) -> Any:
        if Path(path) == nested:
            raise OSError(errno.EIO, "cannot read scratch directory")
        return scan(path)

    monkeypatch.setattr(os, "scandir", fail_read)
    with pytest.raises(OSError, match="cannot read scratch directory"):
        computation_worker.check_child_limits(tmp_path, ChildLimits(10, 1024**3, 32, 1), 0)


@pytest.mark.parametrize("output_kind", ["file", "directory"])
def test_child_output_can_be_renamed_during_a_live_scratch_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output_kind: str
) -> None:
    script = """
import sys
import time
from pathlib import Path
root = Path(sys.argv[1])
pending = root / 'pending-output'
if sys.argv[2] == 'directory':
    pending.mkdir()
    (pending / 'data').write_bytes(b'x' * 128)
else:
    pending.write_bytes(b'x' * 128)
while not (root / 'continue').exists():
    time.sleep(0.001)
pending.rename(root / 'output')
(root / 'child-result.json').write_text('{}')
"""
    original_launch = subprocess.Popen
    original_lstat = Path.lstat
    children: list[Popen[bytes]] = []
    renamed = False

    def launch(*args: Any, **kwargs: Any) -> Popen[bytes]:
        child = cast(
            Popen[bytes],
            original_launch([sys.executable, "-c", script, str(tmp_path), output_kind], **kwargs),
        )
        children.append(child)
        return child

    def rename_before_measurement(path: Path) -> stat_result:
        nonlocal renamed
        if path == tmp_path / "pending-output" and not renamed:
            renamed = True
            (tmp_path / "continue").touch()
            deadline = time.monotonic() + 5
            while (
                os.waitid(os.P_PID, children[0].pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None
            ):
                assert time.monotonic() < deadline, "fixture child did not exit"
                time.sleep(0.001)
            # The supervisor owns reaping; preserve its leader PID here.
        return original_lstat(path)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(Path, "lstat", rename_before_measurement)
    assert (
        supervise_child(
            {},
            tmp_path,
            limits=ChildLimits(5, 1024**3, 4096, 1),
            heartbeat=lambda: None,
        )
        == {}
    )
    assert renamed and len(children) == 1 and children[0].returncode == 0
    output = tmp_path / "output"
    assert (output / "data" if output_kind == "directory" else output).read_bytes() == b"x" * 128


def test_request_metadata_cannot_start_a_child_over_the_scratch_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_launch(*args: object, **kwargs: object) -> None:
        pytest.fail("over-budget request started a computation process")

    monkeypatch.setattr(subprocess, "Popen", forbidden_launch)
    with pytest.raises(ComputationFailure, match="request metadata") as error:
        supervise_child(
            {"payload": "x" * 4096},
            tmp_path,
            limits=ChildLimits(5, 1024**3, 4096, 1),
            heartbeat=lambda: None,
        )
    assert error.value.failure.code == "capacity_limit"
    assert not (tmp_path / "child-request.json").exists()


@pytest.mark.parametrize("limit", ["scratch", "wall_time", "within_budget"])
def test_completed_child_still_has_to_meet_aggregate_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    # Release a real subprocess after the supervisor's last running-child check,
    # then wait for its successful exit before the next poll. This makes the
    # between-polls completion deterministic without mocking process state.
    script = """
import sys
import time
from pathlib import Path
root = Path(sys.argv[1])
while not (root / 'continue').exists():
    time.sleep(0.001)
for index in range(2):
    (root / f'output-{index}').write_bytes(b'x' * int(sys.argv[2]))
(root / 'child-result.json').write_text('{}')
"""
    original_launch = subprocess.Popen
    original_monotonic = time.monotonic
    children: list[Popen[bytes]] = []
    elapsed = 0.0

    def launch(*args: Any, **kwargs: Any) -> Popen[bytes]:
        child = cast(
            Popen[bytes],
            original_launch(
                [
                    sys.executable,
                    "-c",
                    script,
                    str(tmp_path),
                    "2048" if limit == "scratch" else "0",
                ],
                **kwargs,
            ),
        )
        children.append(child)
        return child

    def finish_between_polls(seconds: float) -> None:
        nonlocal elapsed
        (tmp_path / "continue").touch()
        deadline = original_monotonic() + 5
        while os.waitid(os.P_PID, children[0].pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
            assert original_monotonic() < deadline, "fixture child did not exit"
        # The supervisor owns reaping; waiting here must preserve its leader PID.
        if limit == "wall_time":
            elapsed = 10.0

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(
        computation_worker, "child_exit_waiter", lambda _: nullcontext(finish_between_polls)
    )
    monkeypatch.setattr(
        computation_worker,
        "time",
        SimpleNamespace(monotonic=lambda: original_monotonic() + elapsed),
    )
    limits = ChildLimits(5, 1024**3, 4096, 1)
    if limit == "within_budget":
        assert supervise_child({}, tmp_path, limits=limits, heartbeat=lambda: None) == {}
    else:
        with pytest.raises(ComputationFailure) as error:
            supervise_child({}, tmp_path, limits=limits, heartbeat=lambda: None)
        assert error.value.failure.code == "capacity_limit"
        assert ("scratch" if limit == "scratch" else "time limit") in str(error.value)
    assert len(children) == 1 and children[0].returncode == 0


def test_over_budget_scratch_stops_before_scanning_more_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nested = tmp_path / "weights"
    nested.mkdir()
    (tmp_path / "partial").write_bytes(b"x" * 100)
    scan = os.scandir

    def stop_after_budget(path: str | Path) -> Any:
        assert Path(path) != nested, "quota was already exceeded at the root"
        return scan(path)

    monkeypatch.setattr(os, "scandir", stop_after_budget)
    with pytest.raises(ComputationFailure, match="scratch"):
        computation_worker.check_child_limits(tmp_path, ChildLimits(10, 1024**3, 10, 1), 0)


def test_partial_failure_record_is_reported_as_a_worker_failure(tmp_path: Path) -> None:
    (tmp_path / "child-failure.json").write_bytes(b'{"code":')
    with pytest.raises(ComputationFailure) as failure:
        computation_worker.read_child_result(tmp_path, computation_worker._FAILURE_RECORDED)
    assert failure.value.failure.code == "infrastructure_failure"


@pytest.mark.parametrize("data", [b'{"stage":1,"stage":2}', b'{"value":1e309}', b'{"value":NaN}'])
def test_child_results_require_unambiguous_json(tmp_path: Path, data: bytes) -> None:
    (tmp_path / "child-result.json").write_bytes(data)
    with pytest.raises(ValueError):
        computation_worker.read_child_result(tmp_path, 0)


def test_child_does_not_read_special_files_or_stale_manifests(tmp_path: Path) -> None:
    target = tmp_path / "child-result.json"
    os.mkfifo(target)
    with pytest.raises(ValueError, match="regular"):
        computation_worker.read_child_result(tmp_path, 0)
    with pytest.raises(ValueError, match="terminal"):
        computation_worker.write_child_request({}, tmp_path, ChildLimits(1, 1000, 1000, 1))
    target.unlink()
    target.symlink_to(tmp_path / "other")
    with pytest.raises(ValueError, match="regular"):
        computation_worker.read_child_result(tmp_path, 0)
    target.unlink()
    request = computation_worker.write_child_request(
        {"first": True}, tmp_path, ChildLimits(1, 1000, 1000, 1)
    )
    with pytest.raises(FileExistsError):
        computation_worker.write_child_request({}, tmp_path, ChildLimits(1, 1000, 1000, 1))
    assert computation_worker.read_child_request(request, 1000) == {"first": True}


def test_child_failure_with_ambiguous_retry_policy_is_not_trusted(tmp_path: Path) -> None:
    (tmp_path / "child-failure.json").write_text(
        '{"code":"source_failure","message":"provider","retryable":true,"retryable":false}'
    )
    with pytest.raises(ComputationFailure) as failure:
        computation_worker.read_child_result(tmp_path, computation_worker._FAILURE_RECORDED)
    assert failure.value.failure.code == "infrastructure_failure"


def test_wrapped_disk_failure_and_explicitly_suppressed_context() -> None:
    disk = OSError(errno.ENOSPC, "private volume")
    grouped = ExceptionGroup("failed to publish", [disk])
    assert computation_worker._failure_from_exception(grouped).code == "capacity_limit"
    validation = ValueError("invalid input")
    validation.__context__ = MemoryError()
    validation.__suppress_context__ = True
    assert computation_worker._failure_from_exception(validation).code == "invalid_data"
