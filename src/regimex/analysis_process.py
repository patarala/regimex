"""One resident prediction process for a single-slot analysis worker."""

import argparse
import json
import math
import os
import resource
import select
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from pydantic import JsonValue

from regimex.computation_worker import (
    MEMORY_EXHAUSTED_EXIT,
    ChildLimits,
    check_child_limits,
    child_environment,
    read_child_request,
    read_child_result,
    record_child_failure,
    set_child_file_and_memory_limits,
    write_child_request,
)
from regimex.process_lifetime import (
    bind_to_parent,
    child_finished,
    has_group_members,
    stop_child_group,
)
from regimex.storage import json_bytes

# Reclaim native allocations periodically, even if a worker always serves the same version.
_MAX_JOBS = 32
_IDLE_SECONDS = 60
_MAX_CONTROL_BYTES = 8192


@dataclass
class _Session:
    process: subprocess.Popen[bytes]
    channel: socket.socket
    identity: tuple[str, str, int, int, int]
    completed: int = 0
    last_used: float = 0.0


def _start_session(
    root: Path, limits: ChildLimits, identity: tuple[str, str, int, int, int]
) -> _Session:
    channel, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "regimex.analysis_process",
                str(peer.fileno()),
                str(os.getpid()),
                str(limits.memory_bytes),
                str(limits.scratch_bytes),
            ],
            env=child_environment(root, limits),
            pass_fds=(peer.fileno(),),
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except BaseException:
        channel.close()
        raise
    finally:
        peer.close()
    return _Session(child, channel, identity)


class AnalysisProcess:
    """An analysis queue worker has one slot and calls run sequentially."""

    def __init__(self) -> None:
        self.session: _Session | None = None

    def close(self) -> None:
        session, self.session = self.session, None
        if session is not None:
            try:
                session.channel.close()
            finally:
                stop_child_group(session.process)

    def run(
        self,
        payload: dict[str, JsonValue],
        root: Path,
        *,
        bundle_sha256: str,
        policy_sha256: str,
        limits: ChildLimits,
        heartbeat: Callable[[], None],
    ) -> dict[str, JsonValue]:
        started = time.monotonic()
        write_child_request(payload, root, limits)
        identity = (
            bundle_sha256,
            policy_sha256,
            limits.memory_bytes,
            limits.scratch_bytes,
            limits.threads,
        )
        session = self.session
        if session and (
            session.identity != identity
            or started - session.last_used >= _IDLE_SECONDS
            or child_finished(session.process)
        ):
            self.close()
            session = None

        if session is None:
            self.session = session = _start_session(root, limits, identity)

        try:
            token = uuid4().hex
            command = json_bytes([str(root.resolve()), limits.seconds, token])
            if len(command) > _MAX_CONTROL_BYTES:
                raise OSError("the analysis work directory path exceeds the control message limit")
            session.channel.sendall(command)
            # A long-lived worker can receive a socket outside select()'s descriptor range.
            replies = select.poll()
            replies.register(session.channel, select.POLLIN)
            while True:
                heartbeat()
                check_child_limits(root, limits, time.monotonic() - started)
                if child_finished(session.process):
                    self.close()
                    assert session.process.returncode is not None
                    if session.process.returncode == 0:
                        raise OSError("analysis process exited without acknowledging the job")
                    return read_child_result(root, session.process.returncode)
                if replies.poll(100):
                    reply = session.channel.recv(_MAX_CONTROL_BYTES)
                    if reply == token.encode():
                        break
                    if reply:
                        raise OSError("analysis process acknowledged a different job")
                    # The child closes its socket just before exiting on a computation error.
                    time.sleep(0.01)
            session.completed += 1
            session.last_used = time.monotonic()
            if session.completed >= _MAX_JOBS or has_group_members(session.process.pid):
                # Stop any descendants before accepting the files they could still be writing.
                self.close()
            heartbeat()
            check_child_limits(root, limits, time.monotonic() - started)
            return read_child_result(root, 0)
        except BaseException:
            self.close()
            raise


def _serve(channel: socket.socket, parent: int, memory: int, scratch: int) -> int:
    if not bind_to_parent(parent):
        return 70
    set_child_file_and_memory_limits(memory, scratch)
    inherited_cpu, hard_cpu = resource.getrlimit(resource.RLIMIT_CPU)
    threads = int(os.environ["OMP_NUM_THREADS"])
    # The parent recycles first. The child also releases memory if the queue stays idle.
    channel.settimeout(_IDLE_SECONDS + 5)
    resident = None
    while True:
        try:
            packet = channel.recv(_MAX_CONTROL_BYTES)
        except TimeoutError:
            return 0
        if not packet:
            return 0
        location, seconds, token = json.loads(packet)
        root = Path(location)
        try:
            soft_cpu = math.ceil(time.process_time()) + seconds * threads
            if inherited_cpu != resource.RLIM_INFINITY:
                soft_cpu = min(soft_cpu, inherited_cpu)
            resource.setrlimit(resource.RLIMIT_CPU, (soft_cpu, hard_cpu))
            os.environ["TMPDIR"] = location
            tempfile.tempdir = location
            ready = root / "child-process.tmp"
            ready.write_bytes(json_bytes({"pid": os.getpid(), "parent": parent}))
            ready.rename(root / "child-process.json")
            from regimex.application.analysis_computation import ResidentPredictor, compute

            if resident is None:
                resident = ResidentPredictor()
            result = compute(
                read_child_request(root / "child-request.json", scratch),
                root,
                resident=resident,
            )
            (root / "child-result.json").write_bytes(json_bytes(result))
            channel.sendall(token.encode())
        except MemoryError:
            os._exit(MEMORY_EXHAUSTED_EXIT)
        except Exception as exc:
            return record_child_failure(root, exc, analysis=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("channel_fd", "parent", "memory", "scratch"):
        parser.add_argument(argument, type=int)
    args = parser.parse_args()
    with socket.socket(fileno=args.channel_fd) as control:
        try:
            raise SystemExit(_serve(control, args.parent, args.memory, args.scratch))
        except MemoryError:
            os._exit(MEMORY_EXHAUSTED_EXIT)
