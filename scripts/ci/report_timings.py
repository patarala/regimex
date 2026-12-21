"""Report job wall times without changing the release decision or re-running a benchmark."""

import os
import re
import subprocess
from datetime import datetime
from typing import Any

from select_checks import JOBS, api

ELAPSED = "Elapsed time across checks"
RUNNER_TIME = "Combined job time"


def previous_release() -> tuple[str, int, int] | None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], text=True, timeout=5).strip()

    tag = git("describe", "--abbrev=0", "--match", "v[0-9]*", "HEAD^")
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        return None
    sha = git("rev-parse", f"{tag}^{{commit}}")
    branch = f"release/{tag[1:]}"
    runs = api(f"workflows/ci.yml/runs?event=push&status=success&head_sha={sha}")
    for run in runs["workflow_runs"]:
        if run["head_branch"] == branch and run["head_sha"] == sha:
            return tag, int(run["id"]), int(run["run_attempt"])
    return None


def seconds(jobs: list[dict[str, Any]]) -> dict[str, int]:
    times: dict[str, int] = {}
    starts, stops = [], []
    for job in jobs:
        name = job["name"]
        if name not in JOBS.values() or job["conclusion"] != "success":
            continue
        start = datetime.fromisoformat(job["started_at"])
        stop = datetime.fromisoformat(job["completed_at"])
        if start.tzinfo is None or stop.tzinfo is None or start >= stop or name in times:
            raise ValueError(f"Unusable job timing for {name}")
        times[name] = round((stop - start).total_seconds())
        starts.append(start)
        stops.append(stop)
    if len(times) == len(JOBS):
        # A partial rerun may have only the previously failed jobs.
        times[RUNNER_TIME] = sum(times.values())
        times[ELAPSED] = round((max(stops) - min(starts)).total_seconds())
    return times


def report() -> None:
    def durations(run: int, attempt: int) -> dict[str, int]:
        return seconds(api(f"runs/{run}/attempts/{attempt}/jobs")["jobs"])

    previous = previous_release()
    if previous is None:
        print("No successful release-branch CI found for the previous tag.")
        return
    tag, run, attempt = previous
    baseline = durations(run, attempt)
    current = durations(int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"]))
    repo = os.environ["GITHUB_SERVER_URL"] + "/" + os.environ["GITHUB_REPOSITORY"]
    print(f"### Job durations compared with [{tag}]({repo}/actions/runs/{run}/attempts/{attempt})")
    print()
    print("Job | Previous | Current | Change")
    print("---|---:|---:|---:")
    for name in (ELAPSED, RUNNER_TIME, *JOBS.values()):
        if name in baseline and name in current:
            before, after = baseline[name], current[name]
            print(f"{name} | {before}s | {after}s | {after - before:+d}s")
    print()
    print("Only checks completed successfully in both attempts are shown.")
    if ELAPSED in baseline and ELAPSED in current:
        print(
            "Elapsed time runs from the first check's start to the last finish. "
            "Combined time adds each job's duration, including overlaps."
        )


if __name__ == "__main__":
    report()
