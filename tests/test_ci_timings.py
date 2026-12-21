"""Only compare like-for-like release attempts in the optional Actions summary."""

import ast
import json
import runpy
import subprocess
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "ci" / "report_timings.py"


def test_report_uses_tagged_push_and_only_shared_green_jobs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ast.parse(SCRIPT.read_text(), feature_version=(3, 12))
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    monkeypatch.setenv("GITHUB_RUN_ID", "45")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/project")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    sha = "a" * 40
    run = {"head_branch": "release/1.2.3", "head_sha": sha, "id": 29, "run_attempt": 2}
    job = {
        "name": "Scientific and PostgreSQL service checks",
        "conclusion": "success",
        "started_at": "2026-03-04T12:00:00Z",
        "completed_at": "2026-03-04T12:07:00Z",
    }
    api = {
        f"workflows/ci.yml/runs?event=push&status=success&head_sha={sha}": {
            "workflow_runs": [
                {**run, "head_branch": "main", "id": 31},
                {**run, "head_sha": "b" * 40, "id": 30},
                run,
            ]
        },
        "runs/29/attempts/2/jobs": {"jobs": [job, {**job, "name": "Compose backup and restore"}]},
        "runs/45/attempts/1/jobs": {
            "jobs": [
                {**job, "completed_at": "2026-03-04T12:05:45Z"},
                {"name": "Compose backup and restore", "conclusion": "skipped"},
                {**job, "name": "Unknown job"},
            ]
        },
    }

    def check(cmd: list[str], **kwargs: Any) -> str | bytes:
        if cmd[:2] == ["git", "describe"]:
            assert cmd[-1] == "HEAD^"
            return "v1.2.3\n"
        if cmd[:2] == ["git", "rev-parse"]:
            assert cmd[-1] == "v1.2.3^{commit}"
            return sha + "\n"
        assert cmd[:2] == ["gh", "api"]
        return json.dumps(api[cmd[2].removeprefix("repos/owner/project/actions/")]).encode()

    monkeypatch.setattr(subprocess, "check_output", check)
    runpy.run_path(str(SCRIPT), run_name="__main__")
    summary = capsys.readouterr().out
    assert "owner/project/actions/runs/29/attempts/2" in summary
    assert "Scientific and PostgreSQL service checks | 420s | 345s | -75s" in summary
    assert "Compose" not in summary and "Unknown" not in summary
    assert "Elapsed time" not in summary and "Combined job time" not in summary


def test_parallel_checks_measure_time_waiting_and_time_on_runners_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    module = runpy.run_path(str(SCRIPT))
    jobs = [
        {
            "name": name,
            "conclusion": "success",
            "started_at": f"2026-03-04T12:00:0{i}Z",
            "completed_at": f"2026-03-04T12:01:0{i}Z",
        }
        for i, name in enumerate(module["JOBS"].values())
    ]
    times = module["seconds"](list(reversed(jobs)))
    assert times[module["RUNNER_TIME"]] == 60 * len(jobs)
    assert times[module["ELAPSED"]] == 60 + len(jobs) - 1
    with pytest.raises(ValueError, match="timing"):
        module["seconds"]([*jobs, jobs[0]])
