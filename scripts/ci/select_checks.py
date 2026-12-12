"""Select CI jobs from tracked changes to a checkout."""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

JOBS = {
    "python": "Python checks and packaging",
    "integration": "Scientific and PostgreSQL service checks",
    "container": "Compose backup and restore",
    "proofs": "proofs / proofs",
}
ALL = frozenset({*JOBS, "workflows"})


def checks_for(paths: Iterable[str]) -> set[str]:
    checks: set[str] = set()
    for path in paths:
        if path in {"README.md", "AGENTS.md"} or (
            path.startswith("docs/") and path.endswith(".md")
        ):
            continue
        if path.startswith("proofs/"):
            checks.add("proofs")
        elif path.startswith((".github/", "scripts/ci/")):
            return set(ALL)
        else:
            checks.update(("python", "integration"))
            if path.startswith(
                ("src/", "deploy/", "tests/support/", "compose.", "Dockerfile")
            ) or path in {".dockerignore", ".python-version", "pyproject.toml", "uv.lock"}:
                checks.add("container")
    return checks


def select(mode: str, base: str) -> frozenset[str]:
    if mode == "quick":
        return frozenset({"python", "workflows"})
    # A first push or a force-push may have no reachable base. Test everything then.
    elif (
        mode == "changed"
        and base
        and subprocess.run(
            ["git", "cat-file", "-e", f"{base}^{{commit}}"], stderr=subprocess.DEVNULL
        ).returncode
        == 0
    ):
        names = subprocess.check_output(
            ["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD", "--"]
        )
        return frozenset(checks_for(os.fsdecode(path) for path in names.split(b"\0") if path))
    return ALL


def api(path: str) -> dict[str, Any]:
    data = subprocess.check_output(
        ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/{path}"], timeout=10
    )
    return dict(json.loads(data))


def latest_run(tree: str) -> dict[str, Any] | None:
    """Find an unambiguous success, accounting for reruns of older workflow runs."""
    repo = os.environ["GITHUB_REPOSITORY"]
    current = int(os.environ["GITHUB_RUN_ID"])
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    matches: list[tuple[datetime, dict[str, Any]]] = []
    runs = api("workflows/ci.yml/runs?per_page=20")["workflow_runs"]
    for run in runs:
        if (
            run["id"] == current
            or run["path"] != ".github/workflows/ci.yml"
            or run["repository"]["full_name"] != repo
            or not run["head_repository"]
            or run["head_repository"]["full_name"] != repo
            or not run["head_commit"]
            or run["head_commit"]["tree_id"] != tree
        ):
            continue
        event = run["event"]
        if event == "push":
            if run["head_branch"] not in {"main", f"release/{version}"}:
                continue
        elif event not in {"workflow_dispatch", "pull_request"}:
            continue
        if run["status"] != "completed":
            return None
        # A green main push may have reused checks. A failed one rules out older evidence.
        if event == "push" and run["head_branch"] == "main" and run["conclusion"] == "success":
            continue
        updated = datetime.fromisoformat(run["updated_at"])
        if updated.tzinfo is None:
            return None
        matches.append((updated, run))

    matches.sort(key=lambda match: match[0], reverse=True)
    if not matches or (len(matches) > 1 and matches[0][0] == matches[1][0]):
        return None
    newest = matches[0][1]
    return newest if newest["conclusion"] == "success" else None


def verified_run(tree: str, required: frozenset[str]) -> tuple[int, int] | None:
    """Require every requested job to have passed in the same attempt."""
    run = latest_run(tree)
    if run is None:
        return None
    run_id = int(run["id"])
    attempt = int(run["run_attempt"])
    jobs = api(f"runs/{run_id}/attempts/{attempt}/jobs")["jobs"]
    passed = {job["name"]: job for job in jobs if job["conclusion"] == "success"}
    if not {"CI result", *(JOBS[key] for key in required)} <= passed.keys():
        return None
    # A PR's head can differ from the merge commit actually checked out on the runner.
    if run["event"] == "pull_request":
        selection = passed["Select checks and verify documentation"]
        if not any(
            step["name"] == f"Verify documentation for tree {tree}"
            and step["conclusion"] == "success"
            for step in selection["steps"]
        ):
            return None
    # The attempt-specific jobs endpoint still returns old jobs after a rerun starts.
    current = api(f"runs/{run_id}")
    if any(current[key] != run[key] for key in ("id", "run_attempt", "status", "conclusion")):
        return None
    # Another run on the same tree can start or finish while we read these jobs.
    # Its jobs haven't been verified, even if its own conclusion is green.
    latest = latest_run(tree)
    if latest is None or latest["id"] != run_id or latest["run_attempt"] != attempt:
        return None
    return run_id, attempt


def reuse_checks(tree: str, checks: frozenset[str]) -> frozenset[str]:
    required = checks.intersection(JOBS)
    if not required:
        return checks
    try:
        source = verified_run(tree, required)
        if source is None:
            return checks
        run_id, attempt = source
        repo = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
        link = f"{repo}/actions/runs/{run_id}/attempts/{attempt}"
        with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
            print(
                f"Reusing [run {run_id}, attempt {attempt}]({link}) for tree `{tree}`"
                f" ({', '.join(sorted(required))}).",
                file=summary,
            )
    except (OSError, subprocess.SubprocessError, LookupError, TypeError, ValueError) as error:
        print(f"Cannot reuse CI results ({type(error).__name__}). Running checks.", file=sys.stderr)
        return checks
    return checks - required


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("changed", "quick", "full"))
    parser.add_argument("--base", default="")
    args = parser.parse_args()
    checks = select(args.mode, args.base)
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], text=True).strip()
    if (
        args.mode == "changed"
        and os.environ.get("GITHUB_EVENT_NAME") == "push"
        and os.environ.get("GITHUB_REF") == "refs/heads/main"
        and os.environ.get("GITHUB_RUN_ATTEMPT") == "1"
        and os.environ.get("GH_TOKEN")
    ):
        checks = reuse_checks(tree, checks)
    print(f"tree={tree}")
    for job in sorted(ALL):
        print(f"{job}={str(job in checks).lower()}")


if __name__ == "__main__":
    main()
