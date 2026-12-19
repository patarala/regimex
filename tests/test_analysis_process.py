"""Supervisor protocol and recycling, independent of a particular scientific backend."""

import fcntl
import resource
import socket
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from subprocess import Popen
from typing import Any, cast

import pytest

from regimex import analysis_process
from regimex.analysis_process import AnalysisProcess
from regimex.computation_worker import ChildLimits


@pytest.fixture
def echo_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    script = """
import json, os, socket, sys
from pathlib import Path

channel = socket.socket(fileno=int(sys.argv[1]))
previous = None
while packet := channel.recv(8192):
    location, _, token = json.loads(packet)
    root = Path(location)
    request = json.loads((root / "child-request.json").read_bytes())
    (root / "child-result.json").write_text(json.dumps({"pid": os.getpid()}))
    channel.sendall((previous if request["stale"] else token).encode())
    previous = token
"""
    launch = subprocess.Popen

    def fake_backend(command: list[str], **kwargs: Any) -> Popen[bytes]:
        return cast(
            Popen[bytes],
            launch([sys.executable, "-c", script, command[3]], **kwargs),
        )

    monkeypatch.setattr(subprocess, "Popen", fake_backend)


@pytest.mark.usefixtures("echo_backend")
def test_recycle_after_model_or_policy_change_and_reject_a_stale_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(analysis_process, "_MAX_JOBS", 2)
    with closing(AnalysisProcess()) as process:

        def run(bundle: str, policy: str, *, stale: bool = False) -> int:
            root = tmp_path / str(len(list(tmp_path.iterdir())))
            root.mkdir()
            result = process.run(
                {"stale": stale},
                root,
                bundle_sha256=bundle,
                policy_sha256=policy,
                limits=ChildLimits(10, 1024**3, 1024**2, 1),
                heartbeat=lambda: None,
            )
            assert isinstance(result["pid"], int)
            return result["pid"]

        first = run("a", "1")
        replacement = run("b", "1")
        policy_change = run("b", "2")
        assert len({first, replacement, policy_change}) == 3
        assert run("b", "2") == policy_change
        assert process.session is None
        restarted = run("b", "2")
        assert restarted != policy_change
        with pytest.raises(OSError, match="different job"):
            run("b", "2", stale=True)
        assert process.session is None
        assert run("b", "2") != restarted


@pytest.mark.usefixtures("echo_backend")
def test_resident_worker_accepts_a_high_numbered_control_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if resource.getrlimit(resource.RLIMIT_NOFILE)[0] <= 1024:
        pytest.skip("requires a descriptor outside the select() range")
    pair = socket.socketpair

    def high_channel(family: int, kind: int) -> tuple[socket.socket, socket.socket]:
        parent, peer = pair(family, kind)
        with parent:
            fd = fcntl.fcntl(parent, fcntl.F_DUPFD_CLOEXEC, 1024)
        return socket.socket(fileno=fd), peer

    monkeypatch.setattr(socket, "socketpair", high_channel)
    with closing(AnalysisProcess()) as process:
        reply = process.run(
            {"stale": False},
            tmp_path,
            bundle_sha256="model",
            policy_sha256="policy",
            limits=ChildLimits(10, 1024**3, 1024**2, 1),
            heartbeat=lambda: None,
        )
        assert process.session is not None
        assert reply["pid"] == process.session.process.pid
