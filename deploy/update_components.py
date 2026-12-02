"""Update selected processes in an existing Compose deployment."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from haproxy_rollout import Balancer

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


def update(roles: list[str], balancer: Balancer | None = None) -> None:
    selected = [role for role in BUILDERS if role in roles]
    if balancer is not None:
        if "api" not in selected:
            raise ValueError("The HAProxy option requires the api role.")
        selected.insert(0, "api-standby")
    previous = replicas(selected)
    if "api" in selected and balancer is None:
        services = subprocess.check_output(
            [*COMPOSE, "--profile", "standby", "ps", "--all", "--services"], text=True
        ).splitlines()
        if "api-standby" in services:
            raise ValueError(
                "This project has two API listeners. Set REGIMEX_HAPROXY_SOCKET "
                "or pass --haproxy-socket."
            )
    if balancer is not None:
        published = {}
        for role in ("api", "api-standby"):
            if len(previous[role]) != 1:
                raise ValueError(f"Expected a single published listener for {role}.")
            address = subprocess.check_output([*COMPOSE, "port", role, "8000"], text=True).strip()
            published[role] = address
        balancer.verify_listeners(published)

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

    builders = dict.fromkeys(BUILDERS.get(role, "api") for role in selected)
    run("build", *builders)
    for role in selected:
        run("run", "--rm", "--no-deps", "-T", role, "service", "health", "--component", "database")
    check_deployment(())

    def replace(role: str, index: int) -> None:
        if balancer is not None and role in {"api", "api-standby"}:
            check_deployment(selected[:index])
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

    for index, role in enumerate(selected):
        if balancer is not None and role in {"api", "api-standby"}:
            balancer.replace(role, partial(replace, role, index))
        else:
            replace(role, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=BUILDERS, help="Service roles to update")
    parser.add_argument(
        "--haproxy-socket", type=Path, help="Roll both API listeners behind HAProxy"
    )
    parser.add_argument("--drain-timeout", type=int, default=180, help="Seconds per balancer wait")
    args = parser.parse_args()
    if args.drain_timeout <= 0:
        parser.error("--drain-timeout must be positive")
    try:
        from haproxy_rollout import Balancer

        socket_path = args.haproxy_socket
        if socket_path is None and "api" in args.roles and os.environ.get("REGIMEX_HAPROXY_SOCKET"):
            socket_path = Path(os.environ["REGIMEX_HAPROXY_SOCKET"])
        balancer = Balancer(socket_path, args.drain_timeout) if socket_path is not None else None
        with balancer.lock() if balancer is not None else nullcontext():
            update(args.roles, balancer)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Component update stopped: {exc}")
