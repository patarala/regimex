"""Update selected processes in an existing Compose deployment."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from collections.abc import Sequence

# The API reads analysis reports. Analysis workers read models published by admin workers.
BUILDERS = {
    "api": "api",
    "maintenance-worker": "api",
    "analysis-worker": "analysis-worker",
    "admin-worker": "analysis-worker",
}
COMPOSE = ["docker", "compose", "--profile", "service"]


def run(*args: str) -> None:
    print(shlex.join([*COMPOSE, *args]), flush=True)
    subprocess.run([*COMPOSE, *args], check=True)


def replicas(roles: list[str], *, updated: Sequence[str] = ()) -> dict[str, set[str]]:
    ids = subprocess.check_output([*COMPOSE, "ps", "--all", "--quiet", *roles], text=True).split()
    containers: dict[str, set[str]] = {role: set() for role in roles}
    if ids:
        fields = (
            '{{.Id}} {{index .Config.Labels "com.docker.compose.service"}} '
            '{{index .Config.Labels "com.docker.compose.oneoff"}} {{.State.Status}} '
            "{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}"
        )
        states = subprocess.check_output(["docker", "inspect", "--format", fields, *ids], text=True)
        for state in states.splitlines():
            identity, role, oneoff, status, health = state.split()
            if oneoff.lower() == "true":
                continue
            if role in updated and (status != "running" or health != "healthy"):
                raise ValueError(
                    f"Updated {role} is no longer healthy. Check the deployment first."
                )
            if status not in {"running", "restarting"}:
                raise ValueError(f"{role} has a {status} container. Check the deployment first.")
            containers[role].add(identity)
    for role in roles:
        if not containers[role]:
            raise ValueError(f"No running {role} in this Compose project.")
    return containers


def update(roles: list[str]) -> None:
    selected = [role for role in BUILDERS if role in roles]
    previous = replicas(selected)

    def check_deployment(updated: Sequence[str], replacing: str | None = None) -> None:
        current = replicas(selected, updated=updated)
        if any(len(current[role]) != len(previous[role]) for role in selected):
            raise ValueError(
                "Replica counts changed during the update. Repeat with the current scale."
            )

        if any(current[role] != previous[role] for role in selected if role != replacing):
            raise ValueError(
                "A container was replaced concurrently. Check the deployment before continuing."
            )
        previous.update(current)

    builders = dict.fromkeys(BUILDERS[role] for role in selected)
    run("build", *builders)
    for role in selected:
        run("run", "--rm", "--no-deps", "-T", role, "service", "health", "--component", "database")
    check_deployment(())
    for index, role in enumerate(selected):
        run(
            "up",
            "--no-deps",
            "--no-build",
            "--pull",
            "never",
            "--wait",
            "--wait-timeout",
            "180",
            "--scale",
            f"{role}={len(previous[role])}",
            role,
        )
        check_deployment(selected[: index + 1], replacing=role)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=BUILDERS, help="Service roles to update")
    try:
        update(parser.parse_args().roles)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Component update stopped: {exc}")
