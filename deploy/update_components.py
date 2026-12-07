"""Update selected processes in an existing Compose deployment."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal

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
ImageSource = Literal["build", "local", "registry"]


def run(*args: str, project: bytes | None = None) -> None:
    compose = [*COMPOSE, "-f", "-"] if project is not None else COMPOSE
    command = [*compose, *args]
    print(shlex.join(command), flush=True)
    subprocess.run(command, input=project, check=True)


def probe_project(roles: list[str], *, image_source: ImageSource) -> tuple[bytes, dict[str, str]]:
    resolved = subprocess.check_output([*COMPOSE, "config", "--format", "json", *roles])
    # Compose's renderer escapes dollars everywhere. Its reader only expands
    # values, so restore literal keys (including label and environment names).
    project = json.loads(
        resolved,
        object_hook=lambda fields: {key.replace("$$", "$"): value for key, value in fields.items()},
    )
    images: dict[tuple[str, str | None], str] = {}
    identities: dict[str, str] = {}
    for role in roles:
        service = project["services"][role]
        image = service.get("image")
        if not image and image_source == "build":
            image = f"{project['name']}-{role}"
        if not image:
            raise ValueError(f"{role} requires an explicit Compose image to use a prebuilt image.")
        platform = service.get("platform") or os.environ.get("DOCKER_DEFAULT_PLATFORM")
        if (image, platform) not in images:
            args = ["--platform", platform] if platform else []
            if image_source == "registry":
                # Pull the resolved reference directly. A service build recipe must
                # never turn a failed registry fetch into a local build or fallback.
                pull_command = ["docker", "image", "pull", *args, image]
                print(shlex.join(pull_command), flush=True)
                subprocess.run(pull_command, check=True)
            identity = subprocess.check_output(
                ["docker", "image", "inspect", *args, "--format", "{{.Id}}", image],
                text=True,
            ).strip()
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", identity):
                raise ValueError(f"Docker did not return an image ID for {role}.")
            images[image, platform] = identity
        identities[role] = service["image"] = images[image, platform]
        # Compose run can build an unavailable image even with --pull never.
        # Its --no-deps probe must have no build recipe for the selected role.
        service.pop("build", None)
    return json.dumps(project).encode(), identities


def replicas(roles: list[str], *, updated: dict[str, str] | None = None) -> dict[str, set[str]]:
    ids = subprocess.check_output([*COMPOSE, "ps", "--all", "--quiet", *roles], text=True).split()
    containers: dict[str, set[str]] = {role: set() for role in roles}
    if ids:
        fields = (
            '{{.Id}} {{index .Config.Labels "com.docker.compose.service"}} '
            '{{index .Config.Labels "com.docker.compose.oneoff"}} {{.State.Status}} '
            "{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}} {{.Image}}"
        )
        states = subprocess.check_output(["docker", "inspect", "--format", fields, *ids], text=True)
        for state in states.splitlines():
            identity, role, oneoff, status, health, image = state.split()
            if oneoff.lower() == "true":
                continue
            if updated and role in updated and image != updated[role]:
                raise ValueError(f"{role} is running a different image from its schema probe.")
            if updated and role in updated and (status != "running" or health != "healthy"):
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


def update(
    roles: list[str], balancer: Balancer | None = None, *, image_source: ImageSource = "build"
) -> None:
    selected = [role for role in BUILDERS if role in roles]

    def check_listeners(draining: str | None = None) -> None:
        if balancer is None:
            return
        published = {}
        for role in ("api", "api-standby"):
            if len(previous[role]) != 1:
                raise ValueError(f"Expected a single published listener for {role}.")
            published[role] = subprocess.check_output([*COMPOSE, "port", role, "8000"], text=True)
        balancer.verify_listeners(published, draining=draining)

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
    check_listeners()

    def check_deployment(updated: Sequence[str], replacing: str | None = None) -> None:
        current = replicas(selected, updated={role: probed_images[role] for role in updated})
        if any(len(current[role]) != len(previous[role]) for role in selected):
            raise ValueError(
                "Replica counts changed during the update. Repeat with the current scale."
            )

        if any(current[role] != previous[role] for role in selected if role != replacing):
            raise ValueError(
                "A container was replaced concurrently. Check the deployment before continuing."
            )
        previous.update(current)

    if image_source == "build":
        builders = dict.fromkeys(BUILDERS.get(role, "api") for role in selected)
        run("build", *builders)
    project, probed_images = probe_project(selected, image_source=image_source)
    for role in selected:
        run(
            "run",
            "--rm",
            "--no-deps",
            "--pull",
            "never",
            "-T",
            role,
            "service",
            "health",
            "--component",
            "database",
            project=project,
        )
    check_deployment(())

    def replace(role: str, index: int) -> None:
        if index or balancer is not None:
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
        if role in {"api", "api-standby"}:
            check_listeners(draining=role)

    for index, role in enumerate(selected):
        if balancer is not None and role in {"api", "api-standby"}:
            balancer.replace(role, partial(replace, role, index))
        else:
            replace(role, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=BUILDERS, help="Service roles to update")
    images = parser.add_mutually_exclusive_group()
    images.add_argument(
        "--no-build",
        action="store_const",
        const="local",
        dest="image_source",
        help="Use the selected services' existing local images",
    )
    images.add_argument(
        "--pull",
        action="store_const",
        const="registry",
        dest="image_source",
        help="Pull the selected services' images from the registry before probing them",
    )
    parser.set_defaults(image_source="build")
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
            update(args.roles, balancer, image_source=args.image_source)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Component update stopped: {exc}")
