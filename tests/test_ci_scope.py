"""Regression cases for selecting the jobs that gate a pull request or release."""

import ast
import json
import runpy
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ci/select_checks.py"
ALL = {"python", "integration", "container", "proofs", "workflows"}
ROOT = SCRIPT.parents[2]
TREE = "b" * 40


def test_selector_supports_the_runner_python_before_setup() -> None:
    ast.parse(SCRIPT.read_text(), feature_version=(3, 12))


@pytest.fixture
def history(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    repo = "example/regimex"
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    run = {
        "id": 29,
        "run_attempt": 2,
        "path": ".github/workflows/ci.yml",
        "status": "completed",
        "conclusion": "success",
        "head_commit": {"tree_id": TREE},
        "head_branch": f"release/{version}",
        "repository": {"full_name": repo},
        "head_repository": {"full_name": repo},
        "event": "push",
    }
    jobs = [
        {"name": name, "conclusion": "success"}
        for name in (
            "Python checks and packaging",
            "Scientific and PostgreSQL service checks",
            "Compose backup and restore",
            "proofs / proofs",
            "CI result",
            "Select checks and verify documentation",
        )
    ]
    responses: dict[str, Any] = {"workflow_runs": [run], "jobs": jobs}

    def request(cmd: list[str], *, timeout: int) -> bytes:
        assert 0 < timeout <= 20
        assert cmd[:2] == ["gh", "api"]
        if cmd[2] == f"repos/{repo}/actions/workflows/ci.yml/runs?per_page=20":
            return json.dumps({"workflow_runs": responses["workflow_runs"]}).encode()
        assert cmd[2] == f"repos/{repo}/actions/runs/29/attempts/2/jobs"
        return json.dumps({"jobs": responses["jobs"]}).encode()

    monkeypatch.setattr(subprocess, "check_output", request)
    monkeypatch.setenv("GITHUB_REPOSITORY", repo)
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    return responses


def test_verified_release_reuses_only_jobs_and_records_source(
    history: dict[str, Any], tmp_path: Path
) -> None:
    reuse = runpy.run_path(str(SCRIPT))["reuse_checks"]
    assert reuse(TREE, frozenset(ALL)) == {"workflows"}
    assert "/actions/runs/29" in (tmp_path / "summary").read_text()


@pytest.mark.parametrize(
    "change",
    [
        {"event": "pull_request_target"},
        {"status": "in_progress"},
        {"conclusion": "failure"},
        {"head_branch": "main"},
        {"head_branch": "release/0.0.0"},
        {"head_repository": None},
        {"head_repository": {"full_name": "fork/regimex"}},
        {"path": ".github/workflows/other.yml"},
        {"head_commit": {"tree_id": "c" * 40}},
        {"head_commit": None},
    ],
)
def test_unrelated_or_incomplete_ci_is_never_reused(
    history: dict[str, Any], change: dict[str, Any]
) -> None:
    history["workflow_runs"][0].update(change)
    assert runpy.run_path(str(SCRIPT))["reuse_checks"](TREE, frozenset(ALL)) == ALL


def test_new_failure_supersedes_a_success(history: dict[str, Any]) -> None:
    history["workflow_runs"].insert(0, {**history["workflow_runs"][0], "conclusion": "failure"})
    assert runpy.run_path(str(SCRIPT))["reuse_checks"](TREE, frozenset(ALL)) == ALL


def test_manual_run_must_cover_every_selected_job(history: dict[str, Any]) -> None:
    history["workflow_runs"][0]["event"] = "workflow_dispatch"
    history["jobs"][2]["conclusion"] = "skipped"
    reuse = runpy.run_path(str(SCRIPT))["reuse_checks"]
    assert reuse(TREE, frozenset(ALL)) == ALL
    assert reuse(TREE, frozenset({"integration", "python"})) == set()


def test_pull_request_must_have_tested_the_actual_merge_tree(history: dict[str, Any]) -> None:
    history["workflow_runs"][0]["event"] = "pull_request"
    step = {"name": "Verify documentation for tree old", "conclusion": "success"}
    history["jobs"][-1]["steps"] = [step]
    reuse = runpy.run_path(str(SCRIPT))["reuse_checks"]
    assert reuse(TREE, frozenset(ALL)) == ALL
    step["name"] = f"Verify documentation for tree {TREE}"
    assert reuse(TREE, frozenset(ALL)) == {"workflows"}


def test_failed_lookup_preserves_selected_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/regimex")

    def timeout(*args: object, **kwargs: object) -> bytes:
        raise subprocess.TimeoutExpired("gh", 10)

    monkeypatch.setattr(subprocess, "check_output", timeout)
    assert runpy.run_path(str(SCRIPT))["reuse_checks"](TREE, frozenset(ALL)) == ALL


@pytest.mark.parametrize(
    ("paths", "jobs"),
    [
        (["docs/usage.md", "README.md"], set()),
        (["proofs/Bounds.lean"], {"proofs"}),
        (["src/regimex/market.py", "docs/api.md"], {"python", "integration", "container"}),
        (["scripts/check.py", "tests/test_market.py"], {"python", "integration"}),
        (["deploy/init-db.sh"], {"python", "integration", "container"}),
        (["uv.lock"], {"python", "integration", "container"}),
        (["scripts/ci/check.sh"], ALL),
        ([".github/workflows/release.yml"], ALL),
    ],
)
def test_selected_checks_cover_all_changed_inputs(paths: list[str], jobs: set[str]) -> None:
    assert runpy.run_path(str(SCRIPT))["checks_for"](paths) == jobs


@pytest.mark.parametrize(
    ("options", "jobs"),
    [
        (["quick"], {"python", "workflows"}),
        (["full"], ALL),
        (["changed", "--base", "0" * 40], ALL),
    ],
)
def test_explicit_modes_and_missing_diff_base(options: list[str], jobs: set[str]) -> None:
    output = subprocess.check_output([sys.executable, SCRIPT, *options], text=True)
    enabled = {k for line in output.splitlines() for k, v in [line.split("=")] if v == "true"}
    assert enabled == jobs


def test_documentation_checks_links_as_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("markdown_it")
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    (tmp_path / ".gitignore").write_text("local.md\n")
    (tmp_path / "local.md").write_text("# Local only\n")
    (tmp_path / "guide (draft).md").write_text("# First **heading**\n\n## Again\n\n## Again\n")
    (tmp_path / "README.md").write_text(
        "# Home\n\n"
        "See [details][guide] and [again](<guide (draft).md#again-1>).\n\n"
        "[guide]: <guide (draft).md#first-heading>\n\n"
        "`[sample](unavailable.md)`\n\n```md\n[example](absent.md)\n```\n\n"
        "[wrong heading](<guide (draft).md#missing>) and [local](local.md)\n"
    )
    check = runpy.run_path(str(SCRIPT.with_name("check_docs.py")))["check"]
    assert check(tmp_path) == 1
    failures = capsys.readouterr().err.splitlines()
    assert len(failures) == 2
    assert "missing" in failures[0] and "local.md" in failures[1]
