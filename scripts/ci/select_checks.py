"""Select CI jobs from tracked changes to a checkout."""

import argparse
import os
import subprocess
from collections.abc import Iterable

ALL = frozenset({"python", "integration", "container", "proofs", "workflows"})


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("changed", "quick", "full"))
    parser.add_argument("--base", default="")
    args = parser.parse_args()
    checks = ALL
    if args.mode == "quick":
        checks = frozenset({"python", "workflows"})
    # A first push or a force-push may have no reachable base. Test everything then.
    elif (
        args.mode == "changed"
        and args.base
        and subprocess.run(
            ["git", "cat-file", "-e", f"{args.base}^{{commit}}"], stderr=subprocess.DEVNULL
        ).returncode
        == 0
    ):
        names = subprocess.check_output(
            ["git", "diff", "--no-renames", "--name-only", "-z", args.base, "HEAD", "--"]
        )
        checks = frozenset(checks_for(os.fsdecode(path) for path in names.split(b"\0") if path))
    for job in sorted(ALL):
        print(f"{job}={str(job in checks).lower()}")


if __name__ == "__main__":
    main()
