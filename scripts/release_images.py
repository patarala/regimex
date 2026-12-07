"""Publish the native images exercised by the Compose smoke test as one release."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from typing import Any

IMAGE_VARIABLES = {
    "api": "REGIMEX_API_IMAGE",
    "cpu": "REGIMEX_WORKER_IMAGE",
    "ops": "REGIMEX_OPS_IMAGE",
}


def digest(value: str) -> str:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ValueError(f"Invalid image manifest digest {value!r}")
    return value


def descriptor(reference: str) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads(
        subprocess.check_output(
            [
                "docker",
                "buildx",
                "imagetools",
                "inspect",
                "--format",
                "{{json .Manifest}}",
                reference,
            ]
        )
    )
    return manifest


def stage(prefix: str, tag: str, architecture: str) -> dict[str, str]:
    refs = {}
    for role in IMAGE_VARIABLES:
        target = f"{prefix}-{role}:{tag}"
        subprocess.run(["docker", "tag", f"regimex-{role}:{tag}", target], check=True)
        subprocess.run(
            ["docker", "push", "--platform", f"linux/{architecture}", target],
            check=True,
            stdout=sys.stderr,
        )
        refs[role] = digest(descriptor(target)["digest"])
    return refs


def tag_index(target: str, *references: str) -> None:
    subprocess.run(
        ["docker", "buildx", "imagetools", "create", "--tag", target, *references],
        check=True,
        stdout=sys.stderr,
    )


def publish(prefix: str, tag: str, amd64: dict[str, str], arm64: dict[str, str]) -> dict[str, str]:
    images = {}
    for role, variable in IMAGE_VARIABLES.items():
        repo = f"{prefix}-{role}"
        platforms = {"amd64": digest(amd64[role]), "arm64": digest(arm64[role])}
        key = hashlib.sha256(" ".join(platforms.values()).encode("ascii")).hexdigest()
        candidate = f"{repo}:candidate-{key}"
        tag_index(candidate, *(f"{repo}@{d}" for d in platforms.values()))
        index = descriptor(candidate)
        expected = sorted(("linux", arch, d) for arch, d in platforms.items())
        actual = sorted(
            (m["platform"]["os"], m["platform"]["architecture"], m["digest"])
            for m in index["manifests"]
        )
        if actual != expected:
            raise ValueError(f"{candidate} does not contain both tested images")
        images[variable] = f"{repo}@{digest(index['digest'])}"

    # Verify all candidates before exposing version tags. The release asset is
    # published only after every tag resolves to its already verified index.
    for reference in images.values():
        repo, verified_digest = reference.split("@")
        target = f"{repo}:{tag}"
        tag_index(target, reference)
        if descriptor(target)["digest"] != verified_digest:
            raise ValueError(f"{target} does not resolve to the verified index")
    return images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    native = commands.add_parser(
        "stage", help="Upload single-platform images after their smoke test"
    )
    release = commands.add_parser(
        "publish", help="Publish indexes and print a Compose environment file"
    )
    for command in (native, release):
        command.add_argument(
            "prefix", help="Registry and repository prefix, e.g. ghcr.io/owner/regimex"
        )
        command.add_argument("tag")
    native.add_argument("architecture", choices=["amd64", "arm64"])
    release.add_argument("amd64", help="JSON manifest digests from the amd64 runner")
    release.add_argument("arm64", help="JSON manifest digests from the arm64 runner")
    args = parser.parse_args()
    if args.command == "stage":
        print(json.dumps(stage(args.prefix, args.tag, args.architecture)))
    else:
        images = publish(args.prefix, args.tag, json.loads(args.amd64), json.loads(args.arm64))
        for key, reference in images.items():
            print(f"{key}={reference}")


if __name__ == "__main__":
    main()
