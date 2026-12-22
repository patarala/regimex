"""Registry promotion checks for the images deployed together by Compose."""

import json
import runpy
import subprocess
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/release_images.py"
PREFIX = "registry.example.org/team/regimex"
ROLES = ("api", "cpu", "ops")
AMD64 = dict.fromkeys(ROLES, "sha256:" + "a" * 64)
ARM64 = dict.fromkeys(ROLES, "sha256:" + "b" * 64)
INDEX = "sha256:" + "c" * 64
MISSING_MANIFEST = (
    "ERROR: failed to copy: httpReadSeeker: failed open: content at "
    f"https://registry.example.org/v2/team/regimex-api/manifests/{INDEX} not found: not found"
)


@pytest.mark.parametrize(
    ("failure", "retry"),
    [
        ("unknown blob", True),
        ("blob unknown to registry", True),
        ("unexpected status: 503 Service Unavailable", True),
        ("read tcp: connection reset by peer", True),
        ("denied: permission denied", False),
        ("unauthorized: authentication required", False),
        ("manifest invalid", False),
        pytest.param(MISSING_MANIFEST, False, id="missing-manifest-during-push"),
        pytest.param(
            f"ERROR: {PREFIX}-cpu:candidate-45-1-arm64: not found",
            False,
            id="missing-tag-during-push",
        ),
    ],
)
def test_stage_retries_only_the_failed_platform_push(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failure: str, retry: bool
) -> None:
    stage = runpy.run_path(str(SCRIPT))["stage"]
    pushes: list[str] = []
    delays: list[float] = []
    tag = "candidate-45-1-arm64"
    targets = [f"{PREFIX}-{role}:{tag}" for role in ROLES]

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        target = command[-1]
        if command[1] == "tag":
            return subprocess.CompletedProcess(command, 0)
        assert command[1:4] == ["push", "--platform", "linux/arm64"]
        pushes.append(target)
        if len(pushes) == 2:
            return subprocess.CompletedProcess(command, 1, "layer: Pushed\n", failure)
        return subprocess.CompletedProcess(command, 0, f"{tag}: digest: {INDEX} size: 2203\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("time.sleep", delays.append)
    monkeypatch.setitem(stage.__globals__, "descriptor", lambda target: {"digest": INDEX})
    if retry:
        assert stage(PREFIX, tag, "arm64") == dict.fromkeys(ROLES, INDEX)
        assert pushes == [targets[0], targets[1], targets[1], targets[2]]
        assert len(delays) == 1 and delays[0] > 0
    else:
        with pytest.raises(subprocess.CalledProcessError):
            stage(PREFIX, tag, "arm64")
        assert pushes == targets[:2] and not delays
    output = capsys.readouterr()
    assert not output.out and failure in output.err


@pytest.mark.parametrize("missing", ["manifest", "tag"])
@pytest.mark.parametrize("observed", [INDEX, ARM64["api"]], ids=["published", "replaced"])
def test_delayed_visibility_retries_only_inspect_and_still_verifies_receipt(
    monkeypatch: pytest.MonkeyPatch, missing: str, observed: str
) -> None:
    stage = runpy.run_path(str(SCRIPT))["stage"]
    tag = "candidate-45-1-amd64"
    operations: list[str] = []
    delays: list[float] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        operations.append(command[1])
        if command[1] == "tag":
            return subprocess.CompletedProcess(command, 0)
        if command[1] == "push":
            return subprocess.CompletedProcess(command, 0, f"{tag}: digest: {INDEX} size: 2203", "")
        assert command[1:4] == ["buildx", "imagetools", "inspect"]
        if operations.count("buildx") == 1:
            error = (
                MISSING_MANIFEST if missing == "manifest" else f"ERROR: {command[-1]}: not found\n"
            )
            return subprocess.CompletedProcess(command, 1, "", error)
        return subprocess.CompletedProcess(command, 0, json.dumps({"digest": observed}), "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("time.sleep", delays.append)
    if observed == INDEX:
        assert stage(PREFIX, tag, "amd64") == dict.fromkeys(ROLES, INDEX)
        assert operations[4:] == ["tag", "push", "buildx"] * 2
    else:
        with pytest.raises(ValueError, match="pushed image digest"):
            stage(PREFIX, tag, "amd64")
        assert len(operations) == 4
    assert operations[:4] == ["tag", "push", "buildx", "buildx"]
    assert len(delays) == 1 and delays[0] > 0


@pytest.mark.parametrize(
    ("error", "retries"),
    [
        ("error: TLS handshake timeout", 2),
        pytest.param(MISSING_MANIFEST, 2, id="missing-manifest"),
        pytest.param(f"ERROR: {PREFIX}-api:v1: not found", 2, id="missing-tag"),
        pytest.param(f"ERROR: {PREFIX}-api:v2: not found", 0, id="other-tag"),
        pytest.param(f"ERROR: {PREFIX}-api:v1: denied", 0, id="access-denied"),
    ],
)
def test_inspect_retries_only_transient_errors_within_budget(
    monkeypatch: pytest.MonkeyPatch,
    error: str,
    retries: int,
) -> None:
    descriptor = runpy.run_path(str(SCRIPT))["descriptor"]
    calls: list[list[str]] = []
    delays: list[float] = []

    def fail(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 1, "", error)

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr("time.sleep", delays.append)
    with pytest.raises(subprocess.CalledProcessError):
        descriptor(f"{PREFIX}-api:v1")
    assert calls == [calls[0]] * (1 + retries)
    assert len(delays) == retries
    if retries:
        assert 0 < delays[0] < delays[1]


@pytest.mark.parametrize("receipt", ["", f"tag: digest: {INDEX} size: 123"])
def test_staging_rejects_missing_or_replaced_push_receipts(
    monkeypatch: pytest.MonkeyPatch, receipt: str
) -> None:
    stage = runpy.run_path(str(SCRIPT))["stage"]

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 0, receipt, "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setitem(stage.__globals__, "descriptor", lambda target: {"digest": AMD64["api"]})
    with pytest.raises(ValueError, match="digest"):
        stage(PREFIX, "tag", "amd64")


@pytest.mark.parametrize("fault", [None, "missing", "extra", "substituted", "swapped", "retagged"])
def test_publish_promotes_only_checked_platforms(
    monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    publish = runpy.run_path(str(SCRIPT))["publish"]
    created: dict[str, tuple[str, ...]] = {}

    def tag_index(target: str, *references: str) -> None:
        created[target] = references

    def descriptor(target: str) -> dict[str, Any]:
        if target.endswith(":v1.2.3"):
            return {"digest": AMD64["api"] if fault == "retagged" else INDEX}
        children = [
            {"platform": {"os": "linux", "architecture": arch}, "digest": value}
            for arch, value in (("amd64", AMD64["ops"]), ("arm64", ARM64["ops"]))
        ]
        if "-ops:" in target:
            if fault == "missing":
                children.pop()
            elif fault == "extra":
                children.append(children[0])
            elif fault == "substituted":
                children[1]["digest"] = INDEX
            elif fault == "swapped":
                children[1]["platform"] = children[0]["platform"]
        return {"digest": INDEX, "manifests": children}

    monkeypatch.setitem(publish.__globals__, "tag_index", tag_index)
    monkeypatch.setitem(publish.__globals__, "descriptor", descriptor)
    if fault:
        with pytest.raises(ValueError):
            publish(PREFIX, "v1.2.3", AMD64, ARM64)
        if fault != "retagged":
            assert not any(key.endswith(":v1.2.3") for key in created)
        return
    images = publish(PREFIX, "v1.2.3", AMD64, ARM64)
    assert images == {
        "REGIMEX_API_IMAGE": f"{PREFIX}-api@{INDEX}",
        "REGIMEX_WORKER_IMAGE": f"{PREFIX}-cpu@{INDEX}",
        "REGIMEX_OPS_IMAGE": f"{PREFIX}-ops@{INDEX}",
    }
    for role in ROLES:
        repo = f"{PREFIX}-{role}"
        assert (f"{repo}@{AMD64[role]}", f"{repo}@{ARM64[role]}") in created.values()
        assert created[f"{repo}:v1.2.3"] == (f"{repo}@{INDEX}",)
