"""Select CI jobs from tracked changes to a checkout."""

import argparse
import json
import os
import subprocess
import sys
import tomllib
from collections.abc import Iterable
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


def verified_run(tree: str, required: frozenset[str]) -> int | None:
    """Reuse only a single successful run that covers the entire requested job set."""
    repo = os.environ["GITHUB_REPOSITORY"]
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    runs = api("workflows/ci.yml/runs?per_page=20")["workflow_runs"]
    for run in runs:
        if (
            run["path"] != ".github/workflows/ci.yml"
            or run["repository"]["full_name"] != repo
            or not run["head_repository"]
            or run["head_repository"]["full_name"] != repo
            or not run["head_commit"]
            or run["head_commit"]["tree_id"] != tree
            or not (
                run["event"] in {"workflow_dispatch", "pull_request"}
                or (run["event"] == "push" and run["head_branch"] == f"release/{version}")
            )
        ):
            continue
        # Never reach past a newer failure or an in-progress rerun of the same tree.
        if run["status"] != "completed" or run["conclusion"] != "success":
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
        return run_id
    return None


def reuse_checks(tree: str, checks: frozenset[str]) -> frozenset[str]:
    required = checks.intersection(JOBS)
    if not required:
        return checks
    try:
        run_id = verified_run(tree, required)
    except (OSError, subprocess.SubprocessError, LookupError, TypeError, ValueError) as error:
        print(f"CI history unavailable ({type(error).__name__}). Running checks.", file=sys.stderr)
        return checks
    if run_id is None:
        return checks
    link = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs"
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        print(
            f"Reusing [run {run_id}]({link}/{run_id}) for tree `{tree}`"
            f" ({', '.join(sorted(required))}).",
            file=summary,
        )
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
        and os.environ.get("GH_TOKEN")
    ):
        checks = reuse_checks(tree, checks)
    print(f"tree={tree}")
    for job in sorted(ALL):
        print(f"{job}={str(job in checks).lower()}")


if __name__ == "__main__":
    main()
