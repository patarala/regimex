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
        "updated_at": "2026-03-03T11:00:00Z",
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
    responses: dict[str, Any] = {"workflow_runs": [run], "jobs": jobs, "requests": []}

    def request(cmd: list[str], *, timeout: int = 0, text: bool = False) -> str | bytes:
        if cmd[0] == "git":
            assert text and cmd == ["git", "rev-parse", "HEAD^{tree}"]
            return TREE
        assert 0 < timeout <= 20
        assert cmd[:2] == ["gh", "api"]
        responses["requests"].append(cmd[2])
        if cmd[2] == f"repos/{repo}/actions/workflows/ci.yml/runs?per_page=20":
            runs = responses["workflow_runs"]
            if responses["requests"].count(cmd[2]) > 1:
                runs = responses.get("latest_runs", runs)
            return json.dumps({"workflow_runs": runs}).encode()
        if cmd[2] == f"repos/{repo}/actions/runs/29":
            return json.dumps(responses.get("rechecked", run)).encode()
        assert cmd[2] == f"repos/{repo}/actions/runs/29/attempts/2/jobs"
        return json.dumps({"jobs": responses["jobs"]}).encode()

    monkeypatch.setattr(subprocess, "check_output", request)
    monkeypatch.setenv("GITHUB_REPOSITORY", repo)
    monkeypatch.setenv("GITHUB_RUN_ID", "31")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    return responses


def test_verified_release_reuses_only_jobs_and_records_source(
    history: dict[str, Any], tmp_path: Path
) -> None:
    history["workflow_runs"].insert(
        0,
        {
            **history["workflow_runs"][0],
            "id": 31,
            "head_branch": "main",
            "status": "in_progress",
            "conclusion": None,
        },
    )
    reuse = runpy.run_path(str(SCRIPT))["reuse_checks"]
    assert reuse(TREE, frozenset(ALL)) == {"workflows"}
    assert "/actions/runs/29/attempts/2" in (tmp_path / "summary").read_text()
    assert history["requests"][-3:] == [
        "repos/example/regimex/actions/runs/29/attempts/2/jobs",
        "repos/example/regimex/actions/runs/29",
        "repos/example/regimex/actions/workflows/ci.yml/runs?per_page=20",
    ]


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
        {"updated_at": "unavailable"},
    ],
)
def test_unrelated_or_incomplete_ci_is_never_reused(
    history: dict[str, Any], change: dict[str, Any]
) -> None:
    history["workflow_runs"][0].update(change)
    assert runpy.run_path(str(SCRIPT))["reuse_checks"](TREE, frozenset(ALL)) == ALL
    assert len(history["requests"]) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"conclusion": "failure"},
        {"head_branch": "main", "conclusion": "failure"},
        {"status": "in_progress", "conclusion": None},
        {"updated_at": "2026-03-03T11:00:00Z", "conclusion": "failure"},
        {"updated_at": "2026-03-03T11:00:00Z"},
    ],
)
def test_updated_attempts_and_ties_block_older_evidence(
    history: dict[str, Any], change: dict[str, Any]
) -> None:
    history["workflow_runs"].append(
        {
            **history["workflow_runs"][0],
            "id": 28,
            "run_attempt": 3,
            "updated_at": "2026-03-03T12:00:00Z",
            **change,
        }
    )
    assert runpy.run_path(str(SCRIPT))["reuse_checks"](TREE, frozenset(ALL)) == ALL
    assert len(history["requests"]) == 1


def test_recent_success_supersedes_a_failure_listed_first(history: dict[str, Any]) -> None:
    history["workflow_runs"].insert(
        0,
        {
            **history["workflow_runs"][0],
            "id": 30,
            "conclusion": "failure",
            "updated_at": "2026-03-03T10:00:00Z",
        },
    )
    assert runpy.run_path(str(SCRIPT))["reuse_checks"](TREE, frozenset(ALL)) == {"workflows"}


@pytest.mark.parametrize(
    "change", [{"id": 28}, {"run_attempt": 3}, {"status": "queued"}, {"conclusion": "failure"}]
)
def test_source_must_still_be_current_after_reading_jobs(
    history: dict[str, Any], change: dict[str, Any], tmp_path: Path
) -> None:
    history["rechecked"] = {**history["workflow_runs"][0], **change}
    assert runpy.run_path(str(SCRIPT))["reuse_checks"](TREE, frozenset(ALL)) == ALL
    assert not (tmp_path / "summary").exists()


@pytest.mark.parametrize(
    ("status", "conclusion"),
    [("queued", None), ("completed", "failure"), ("completed", "success")],
)
def test_newer_run_during_job_lookup_invalidates_existing_evidence(
    history: dict[str, Any], status: str, conclusion: str | None, tmp_path: Path
) -> None:
    initial = history["workflow_runs"][0]
    concurrent = {
        **initial,
        "id": 30,
        "updated_at": "2026-03-03T11:00:40Z",
        "status": status,
        "conclusion": conclusion,
    }
    history["latest_runs"] = [concurrent, initial]
    assert runpy.run_path(str(SCRIPT))["reuse_checks"](TREE, frozenset(ALL)) == ALL
    assert not (tmp_path / "summary").exists()


def test_manual_run_must_cover_every_selected_job(history: dict[str, Any]) -> None:
    history["workflow_runs"][0]["event"] = "workflow_dispatch"
    history["jobs"][2]["conclusion"] = "skipped"
    reuse = runpy.run_path(str(SCRIPT))["reuse_checks"]
    assert reuse(TREE, frozenset(ALL)) == ALL
    assert len(history["requests"]) == 2
    assert reuse(TREE, frozenset({"integration", "python"})) == set()


def test_pull_request_must_have_tested_the_actual_merge_tree(history: dict[str, Any]) -> None:
    history["workflow_runs"][0]["event"] = "pull_request"
    step = {"name": "Verify documentation for tree old", "conclusion": "success"}
    history["jobs"][-1]["steps"] = [step]
    reuse = runpy.run_path(str(SCRIPT))["reuse_checks"]
    assert reuse(TREE, frozenset(ALL)) == ALL
    step["name"] = f"Verify documentation for tree {TREE}"
    assert reuse(TREE, frozenset(ALL)) == {"workflows"}
    history["workflow_runs"][0]["head_commit"] = {"tree_id": "c" * 40}
    assert reuse(TREE, frozenset(ALL)) == ALL


@pytest.mark.parametrize(
    ("attempt", "enabled", "requests"), [("1", {"workflows"}, 4), ("2", ALL, 0)]
)
def test_main_consults_history_only_on_the_first_attempt(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    history: dict[str, Any],
    attempt: str,
    enabled: set[str],
    requests: int,
) -> None:
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "changed"])
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", attempt)
    monkeypatch.setenv("GH_TOKEN", "test")
    runpy.run_path(str(SCRIPT), run_name="__main__")
    lines = capsys.readouterr().out.splitlines()
    assert {line.removesuffix("=true") for line in lines if line.endswith("=true")} == enabled
    assert len(history["requests"]) == requests


def test_failed_lookup_preserves_selected_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/regimex")
    monkeypatch.setenv("GITHUB_RUN_ID", "31")

    def timeout(*args: object, **kwargs: object) -> bytes:
        raise subprocess.TimeoutExpired("gh", 10)

    monkeypatch.setattr(subprocess, "check_output", timeout)
    assert runpy.run_path(str(SCRIPT))["reuse_checks"](TREE, frozenset(ALL)) == ALL


def test_failed_summary_preserves_selected_jobs(
    monkeypatch: pytest.MonkeyPatch, history: dict[str, Any], tmp_path: Path
) -> None:
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path))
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
