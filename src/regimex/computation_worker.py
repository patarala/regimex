"""Isolate computation from credentials, commits and serving workers."""

import argparse
import errno
import math
import os
import resource
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import JsonValue, TypeAdapter

from regimex.contracts import MAX_INPUT_BYTES
from regimex.infrastructure.object_store import ObjectCapacityError
from regimex.json_input import decode_json
from regimex.model_errors import NoValidationDirections, RegistryError
from regimex.operations import OperationFailure
from regimex.process_lifetime import (
    bind_to_parent,
    child_exit_waiter,
    child_finished,
    stop_child_group,
)
from regimex.resource_limits import (
    MIN_WORKER_MEMORY_BYTES,
    WORKER_MEMORY_REQUIREMENT,
    ResourceBudgetExceeded,
    ThreadBudgetExceeded,
    TimeBudgetExceeded,
    require_thread_budget,
)
from regimex.storage import json_bytes, open_binary_input
from regimex.storage_contracts import StorageBusy, StorageQuotaExceeded

_JSON_OBJECT = TypeAdapter(dict[str, JsonValue])
_FAILURE_RECORDED = 65
MEMORY_EXHAUSTED_EXIT = 72
_FAILURE_STORAGE_EXHAUSTED = 73


def _causes(error: Exception) -> Iterator[BaseException]:
    pending: list[BaseException] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        cause = current.__cause__
        if cause is None and not current.__suppress_context__:
            cause = current.__context__
        if cause is not None:
            pending.append(cause)


def resource_failure(error: Exception) -> OperationFailure | None:
    """Classify temporary resource contention and exhausted budgets."""
    for cause in _causes(error):
        failure = _resource_failure(cause)
        if failure is not None:
            return failure
    return None


def _resource_failure(error: BaseException) -> OperationFailure | None:
    if isinstance(error, StorageBusy):
        return OperationFailure(
            code="infrastructure_failure", message=error.message, retryable=True
        )
    if isinstance(error, StorageQuotaExceeded):
        return OperationFailure(code="capacity_limit", message=error.message)
    if isinstance(error, TimeBudgetExceeded):
        return OperationFailure(
            code="capacity_limit", message="The computation exceeded its time limit."
        )
    if isinstance(error, ThreadBudgetExceeded):
        return OperationFailure(
            code="capacity_limit",
            message="The worker's OpenMP settings cannot provide the requested CPU thread count.",
        )
    if (
        isinstance(error, MemoryError)
        or (isinstance(error, OSError) and error.errno == errno.ENOMEM)
        or (
            isinstance(error, ImportError)
            and "failed to map segment from shared object" in str(error)
        )
    ):
        return OperationFailure(
            code="capacity_limit",
            message="The worker did not have enough memory to compute a result.",
        )
    if isinstance(error, OSError) and error.errno in {errno.ENOSPC, errno.EDQUOT}:
        return OperationFailure(
            code="capacity_limit", message="The worker ran out of available disk space."
        )
    if isinstance(error, OSError) and error.errno == errno.EFBIG:
        return OperationFailure(
            code="capacity_limit",
            message="A computation output exceeded the worker's file size limit.",
        )
    if isinstance(error, ObjectCapacityError):
        return OperationFailure(
            code="capacity_limit",
            message="A model, input or result exceeded the configured storage capacity.",
        )
    if isinstance(error, ResourceBudgetExceeded):
        return OperationFailure(
            code="capacity_limit",
            message="The computation exceeded its configured resource limit.",
        )
    return None


def _failure_from_exception(error: Exception) -> OperationFailure:
    """Keep resource exhaustion separate from malformed data and unsafe details."""
    resource_error = resource_failure(error)
    if resource_error is not None:
        return resource_error
    if isinstance(error, (RegistryError, ImportError)):
        return OperationFailure(
            code="unsupported_configuration",
            message="The worker cannot load the requested model backend or its dependencies.",
        )
    if isinstance(error, NoValidationDirections):
        return OperationFailure(code="invalid_data", message=str(error))
    if isinstance(error, ValueError):
        return OperationFailure(
            code="invalid_data",
            message="The computation inputs or saved model failed validation.",
        )
    return OperationFailure(
        code="infrastructure_failure",
        message="The computation stopped because of a service error.",
        retryable=isinstance(error, OSError),
    )


def _failure_from_exit(returncode: int) -> OperationFailure:
    """A killed process cannot report its own failure; do not guess at an OOM kill."""
    messages = {
        MEMORY_EXHAUSTED_EXIT: "The worker did not have enough memory to compute a result.",
        _FAILURE_STORAGE_EXHAUSTED: "The worker had insufficient storage to record its failure.",
        -signal.SIGXCPU: "The computation exceeded its CPU time limit.",
        -signal.SIGXFSZ: "A computation output exceeded the worker's file size limit.",
        -signal.SIGKILL: (
            "The computation process was forcibly stopped. "
            "A worker resource limit may have been reached."
        ),
    }
    if returncode in messages:
        return OperationFailure(code="capacity_limit", message=messages[returncode])
    return OperationFailure(
        code="infrastructure_failure",
        message="The computation process stopped unexpectedly before producing a result.",
    )


class ComputationFailure(RuntimeError):
    def __init__(self, failure: OperationFailure) -> None:
        super().__init__(failure.message)
        self.failure = failure


class ComputationCancelled(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ChildLimits:
    seconds: int
    memory_bytes: int
    scratch_bytes: int
    threads: int
    initial_threads: int | None = None

    def __post_init__(self) -> None:
        if any(
            type(value) is not int or value < 1
            for value in (
                self.seconds,
                self.memory_bytes,
                self.scratch_bytes,
                self.threads,
            )
        ):
            raise ValueError("child computation limits must be positive integers")
        if self.initial_threads is not None and (
            type(self.initial_threads) is not int or not 1 <= self.initial_threads <= self.threads
        ):
            raise ValueError("initial thread count must fit the child's thread limit")


def _scratch_size(root: Path, limit: int) -> int:
    total = 0
    directories = [root]
    while directories:
        directory = directories.pop()
        try:
            entries = os.scandir(directory)
        except FileNotFoundError:
            if directory == root:
                raise
            # The child can rename an output directory after we measure it.
            continue
        with entries:
            for entry in entries:
                path = Path(entry.path)
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    total += info.st_size
                    if total > limit:
                        return total
                elif stat.S_ISDIR(info.st_mode):
                    directories.append(path)
                else:
                    raise ValueError(
                        "computation scratch may contain only regular files and directories"
                    )
    return total


def write_child_request(payload: dict[str, JsonValue], root: Path, limits: ChildLimits) -> Path:
    if sys.platform != "linux":
        raise ComputationFailure(
            OperationFailure(
                code="unsupported_configuration", message="Isolated computation requires Linux."
            )
        )
    if any((root / name).exists() for name in ("child-result.json", "child-failure.json")):
        raise ValueError("the computation directory already contains a terminal record")
    request_data = json_bytes(payload)
    remaining = limits.scratch_bytes - len(request_data)
    if remaining < 0 or _scratch_size(root, remaining) > remaining:
        raise ComputationFailure(
            OperationFailure(
                code="capacity_limit",
                message="Materialized inputs and request metadata exceed the scratch budget.",
            )
        )
    request = root / "child-request.json"
    with request.open("xb") as stream:
        stream.write(request_data)
    return request


def child_environment(root: Path, limits: ChildLimits) -> dict[str, str]:
    require_thread_budget(limits.threads)
    # Native libraries can exit during import without raising a Python exception.
    # The child preserves a lower inherited soft limit when setting RLIMIT_AS.
    inherited, _ = resource.getrlimit(resource.RLIMIT_AS)
    if limits.memory_bytes < MIN_WORKER_MEMORY_BYTES or (
        inherited != resource.RLIM_INFINITY and inherited < MIN_WORKER_MEMORY_BYTES
    ):
        raise ComputationFailure(
            OperationFailure(code="capacity_limit", message=WORKER_MEMORY_REQUIREMENT)
        )
    environment = {
        key: value
        for key, value in os.environ.items()
        if key
        in {
            "PATH",
            "LANG",
            "LC_ALL",
            "LC_CTYPE",
            "PYTHONPATH",
            "PYTHONUTF8",
        }
    }
    environment.update(
        {
            name: str(limits.initial_threads or limits.threads)
            for name in (
                "OMP_NUM_THREADS",
                "BLIS_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        }
    )
    # Training and verification share one process but can request different thread counts.
    environment["OMP_THREAD_LIMIT"] = str(limits.threads)
    # Include files created by codecs and scientific libraries in this job's scratch accounting.
    environment["TMPDIR"] = str(root.resolve())
    return environment


def check_child_limits(root: Path, limits: ChildLimits, elapsed: float) -> None:
    if elapsed > limits.seconds:
        raise ComputationFailure(
            OperationFailure(
                code="capacity_limit",
                message="The computation exceeded its time limit.",
            )
        )
    if _scratch_size(root, limits.scratch_bytes) > limits.scratch_bytes:
        raise ComputationFailure(
            OperationFailure(
                code="capacity_limit",
                message="The computation exceeded its temporary storage (scratch) limit.",
            )
        )


def _read_record(path: Path, limit: int) -> dict[str, JsonValue]:
    try:
        stream = open_binary_input(path)
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.EISDIR, errno.ENOTDIR}:
            raise ValueError("computation record must be a regular file") from exc
        raise
    with stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("computation record must be a regular file")
        if info.st_size > limit:
            raise ValueError("computation record exceeds its size limit")
        data = stream.read(info.st_size + 1)
    if len(data) != info.st_size:
        raise ValueError("computation record changed during reading")
    return _JSON_OBJECT.validate_python(decode_json(data), strict=True)


def read_child_request(path: Path, scratch_bytes: int) -> dict[str, JsonValue]:
    return _read_record(path, scratch_bytes)


def read_child_result(root: Path, returncode: int) -> dict[str, JsonValue]:
    if returncode != 0:
        failure_path = root / "child-failure.json"
        if returncode == _FAILURE_RECORDED:
            try:
                raise ComputationFailure(
                    OperationFailure.model_validate(_read_record(failure_path, 8192))
                )
            except OSError, ValueError:
                # The worker may lose its scratch volume or its recorded error.
                pass
        raise ComputationFailure(_failure_from_exit(returncode))
    try:
        return _read_record(root / "child-result.json", MAX_INPUT_BYTES)
    except FileNotFoundError:
        raise ValueError("computation did not write a result manifest") from None


def supervise_child(
    payload: dict[str, JsonValue],
    root: Path,
    *,
    limits: ChildLimits,
    heartbeat: Callable[[], None],
    task: Literal["administration", "analysis", "model_probe"] = "administration",
) -> dict[str, JsonValue]:
    """Run one fresh child and terminate it before returning on any parent failure.

    Memory is an address-space limit, rather than a claim about container RSS.
    Scratch accounting includes materialized inputs and output files. The child
    inherits a small allowlist of environment settings and never receives service
    credentials; installed backends remain trusted Python code, not a sandbox.
    """
    request = write_child_request(payload, root, limits)
    environment = child_environment(root, limits)
    command = [
        sys.executable,
        "-m",
        "regimex.computation_worker",
        "--task",
        task,
        "--child",
        str(request),
        "--root",
        str(root),
        "--parent",
        str(os.getpid()),
        "--memory",
        str(limits.memory_bytes),
        "--seconds",
        str(limits.seconds),
        "--scratch",
        str(limits.scratch_bytes),
    ]
    started = time.monotonic()

    with (root / "child-output.log").open("wb") as log:
        child = subprocess.Popen(
            command,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            with child_exit_waiter(child) as wait:
                while not child_finished(child):
                    heartbeat()
                    elapsed = time.monotonic() - started
                    check_child_limits(root, limits, elapsed)
                    wait(min(0.1, limits.seconds - elapsed))
                finished = time.monotonic()
        finally:
            stop_child_group(child)
        heartbeat()
        # Descendants can finish writing after their leader exits. Stop the
        # whole group before the final budget scan and output validation.
        # Per-file RLIMIT_FSIZE does not bound the aggregate scratch size.
        check_child_limits(root, limits, finished - started)
        assert child.returncode is not None
        return read_child_result(root, child.returncode)


def record_child_failure(root: Path, exc: Exception, *, analysis: bool) -> int:
    try:
        failure = _failure_from_exception(exc)
        if analysis and failure.code == "invalid_data":
            failure = OperationFailure(
                code="incompatible_artifact",
                message="The saved experiment or model failed integrity and compatibility checks.",
            )
        (root / "child-failure.json").write_bytes(json_bytes(failure.model_dump(mode="json")))
    except MemoryError:
        return MEMORY_EXHAUSTED_EXIT
    except OSError as write_error:
        if write_error.errno == errno.ENOMEM:
            return MEMORY_EXHAUSTED_EXIT
        if write_error.errno in {errno.ENOSPC, errno.EDQUOT, errno.EFBIG}:
            return _FAILURE_STORAGE_EXHAUSTED
        raise
    return _FAILURE_RECORDED


def set_child_limit(kind: int, soft: int, hard: int) -> None:
    inherited_soft, inherited_hard = resource.getrlimit(kind)
    if inherited_hard != resource.RLIM_INFINITY:
        hard = min(hard, inherited_hard)
    if inherited_soft != resource.RLIM_INFINITY:
        soft = min(soft, inherited_soft)
    resource.setrlimit(kind, (min(soft, hard), hard))


def set_child_file_and_memory_limits(memory: int, scratch: int) -> None:
    set_child_limit(resource.RLIMIT_AS, memory, memory)
    set_child_limit(resource.RLIMIT_FSIZE, scratch, scratch)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _child_main(
    request: Path,
    root: Path,
    parent: int,
    memory: int,
    seconds: int,
    scratch: int,
    task: Literal["administration", "analysis", "model_probe"] = "administration",
) -> int:
    if not bind_to_parent(parent):
        return 70
    try:
        set_child_file_and_memory_limits(memory, scratch)
        cpu_seconds = math.ceil(seconds) * int(os.environ.get("OMP_THREAD_LIMIT", "1"))
        set_child_limit(resource.RLIMIT_CPU, cpu_seconds, cpu_seconds + 1)
        ready = root / "child-process.tmp"
        ready.write_bytes(json_bytes({"pid": os.getpid(), "parent": parent}))
        ready.rename(root / "child-process.json")
        compute: Callable[[dict[str, JsonValue], Path], dict[str, JsonValue]]
        if task == "analysis":
            from regimex.application.analysis_computation import compute
        elif task == "model_probe":
            from regimex.application.model_probe import compute
        else:
            from regimex.application.admin_computation import compute

        data = read_child_request(request, scratch)
        result = compute(data, root)
        (root / "child-result.json").write_bytes(json_bytes(result))
        return 0
    except MemoryError:
        os._exit(MEMORY_EXHAUSTED_EXIT)
    except Exception as exc:
        return record_child_failure(root, exc, analysis=task == "analysis")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--memory", type=int, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--scratch", type=int, required=True)
    parser.add_argument(
        "--task", choices=("administration", "analysis", "model_probe"), default="administration"
    )
    args = parser.parse_args()
    return _child_main(
        args.child, args.root, args.parent, args.memory, args.seconds, args.scratch, args.task
    )


if __name__ == "__main__":
    raise SystemExit(main())
