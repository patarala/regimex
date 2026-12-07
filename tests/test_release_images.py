"""Registry promotion checks for the images deployed together by Compose."""

import runpy
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/release_images.py"
PREFIX = "registry.example.org/team/regimex"
ROLES = ("api", "cpu", "ops")
AMD64 = dict.fromkeys(ROLES, "sha256:" + "a" * 64)
ARM64 = dict.fromkeys(ROLES, "sha256:" + "b" * 64)
INDEX = "sha256:" + "c" * 64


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
