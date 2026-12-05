"""Check install boundaries and the GitHub token and action references used by CI."""

import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
WORKFLOWS = sorted(
    path for path in (ROOT / ".github/workflows").iterdir() if path.suffix in {".yml", ".yaml"}
)


def test_checkout_keeps_runtime_and_release_data_out_of_git() -> None:
    if not (ROOT / ".git").exists():
        pytest.skip("Only a Git checkout has a staging index and its own ignore rules")
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "var", "release"], cwd=ROOT)
    assert not tracked, "The Git index contains local runtime data or generated release files"
    probes = ["var/credentials/admin.token", "release/models/example/manifest.json"]
    ignored = subprocess.check_output(
        ["git", "check-ignore", "--no-index", "--", *probes], cwd=ROOT, text=True
    )
    assert ignored.splitlines() == probes


def test_locked_extras_keep_training_plotting_and_test_dependencies_optional(
    tmp_path: Path,
) -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    required = {
        "ml": {"numpy", "scikit-learn", "threadpoolctl", "torch"},
        "viz": {"numpy", "plotly"},
    }
    assert required.keys() <= extras.keys()
    special = required["ml"] | required["viz"] | {"playwright", "pytest"}
    for group in ("", *extras):
        # An extra may provide a package indirectly. Export each locked environment
        # without installing it or letting default development groups supply missing tools.
        command = [
            "uv",
            "export",
            "--frozen",
            "--offline",
            "--cache-dir",
            str(tmp_path),
            "--no-default-groups",
            "--no-emit-project",
            "--format",
            "pylock.toml",
        ]
        if group:
            command.extend(["--extra", group])
        exported = subprocess.check_output(command, cwd=ROOT, text=True)
        names = {package["name"] for package in tomllib.loads(exported)["packages"]}
        assert names & special == required.get(group, set()), group or "core"


def test_pytorch_resolves_from_an_explicit_cpu_index() -> None:
    uv = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["uv"]
    cpu_indices = {
        index["name"]
        for index in uv["index"]
        if index["url"].rstrip("/") == CPU_INDEX and index.get("explicit") is True
    }
    sources = uv["sources"]["torch"]
    if isinstance(sources, dict):
        sources = [sources]
    assert sources and all(source.get("index") in cpu_indices for source in sources)
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    registries = {
        package["source"].get("registry", "").rstrip("/")
        for package in lock["package"]
        if package["name"] == "torch"
    }
    assert registries == {CPU_INDEX}


@pytest.fixture(params=WORKFLOWS, ids=lambda path: path.name)
def workflow(request: pytest.FixtureRequest) -> dict[str, Any]:
    path: Path = request.param
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_ci_token_permissions_are_read_only(workflow: dict[str, Any]) -> None:
    scopes = {
        name: job.get("permissions", workflow.get("permissions"))
        for name, job in workflow["jobs"].items()
    }
    if "permissions" in workflow:
        scopes["workflow default"] = workflow["permissions"]
    for name, permissions in scopes.items():
        assert permissions == "read-all" or (
            isinstance(permissions, dict) and set(permissions.values()) <= {"none", "read"}
        ), name


def test_ci_external_actions_and_reusable_workflows_use_commit_shas(
    workflow: dict[str, Any],
) -> None:
    for name, job in workflow["jobs"].items():
        for step in (job, *job.get("steps", [])):
            uses = step.get("uses")
            if uses is None or uses.startswith(("./", "docker://")):
                continue
            assert re.fullmatch(r"[^@]+@[0-9a-fA-F]{40}", uses), (name, uses)
