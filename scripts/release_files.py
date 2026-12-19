"""Capture tracked release inputs and verify optional assets without loading weights into RAM."""

from __future__ import annotations

import hashlib
import io
import ntpath
import os
import re
import stat
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import NamedTuple

SOURCE_DIRECTORIES = {".github", "deploy", "docs", "proofs", "schemas", "scripts", "src", "tests"}
SOURCE_FILES = {
    ".dockerignore",
    ".editorconfig",
    ".gitignore",
    ".pre-commit-config.yaml",
    ".python-version",
    "AGENTS.md",
    "Dockerfile",
    "LICENSE",
    "LICENSE.md",
    "README.md",
    "compose.yaml",
    "compose.s3.yaml",
    "compose.cluster.yaml",
    "pyproject.toml",
    "uv.lock",
}
ASSET_SUFFIXES = {
    "comparison": {".html", ".css", ".js", ".json", ".md"},
    "documents": {".docx", ".pdf", ".json", ".md"},
    "evaluation": {".json", ".npy", ".md"},
    "examples": {".html", ".css", ".js", ".json", ".md"},
    "models": {".json", ".npy", ".npz", ".pt", ".md"},
}


def git(root: Path, *arguments: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *arguments], text=True)


def git_blob_id(data: bytes, algorithm: str) -> str:
    checksum = hashlib.new(algorithm, f"blob {len(data)}\0".encode("ascii"))
    checksum.update(data)
    return checksum.hexdigest()


@contextmanager
def open_release_file(path: Path) -> Iterator[io.BufferedReader]:
    """Bind the type check to the file descriptor used for hashing and copying."""
    flags = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    with open(path, "rb", opener=lambda name, mode: os.open(name, mode | flags)) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not os.path.samestat(info, path.lstat()):
            raise ValueError(f"Release input must be a regular file: {path.name}")
        yield stream


class ReleaseAsset(NamedTuple):
    path: Path
    size: int
    digest: str

    def metadata(self, limit: int) -> bytes:
        if self.size > limit:
            raise ValueError(f"Oversized release metadata: {self.path.name}")
        with open_release_file(self.path) as stream:
            data = stream.read(self.size + 1)
        if len(data) != self.size or hashlib.sha256(data).hexdigest() != self.digest:
            raise ValueError(f"Asset changed during release assembly: {self.path.name}")
        return data


def sha256(data: bytes | ReleaseAsset) -> str:
    return data.digest if isinstance(data, ReleaseAsset) else hashlib.sha256(data).hexdigest()


def safe_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or path.as_posix() != name
        or any(part in {".", ".."} or ntpath.isreserved(part) for part in path.parts)
        or any(ord(character) < 32 or character in "\\:" for character in name)
    ):
        raise ValueError(f"Unsafe bundle path: {name!r}")
    return path


def regular_file(root: Path, name: str) -> Path:
    if root.is_symlink():
        raise ValueError("Symbolic links are not allowed for an input directory.")
    path = root
    for part in safe_path(name).parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"Symbolic links are not allowed: {name}")
    if not path.is_file():
        raise ValueError(f"Required file is missing or not regular: {name}")
    return path


def source_snapshot(
    root: Path, commit: str, *, allow_dirty: bool
) -> tuple[dict[str, bytes], dict[str, int]]:
    if Path(git(root, "rev-parse", "--show-toplevel").strip()) != root:
        raise ValueError("The source directory must be the Git repository root.")
    dirty = bool(git(root, "status", "--porcelain", "--untracked-files=no"))
    if dirty and not allow_dirty:
        raise ValueError(
            "Commit tracked changes before building, or use --allow-dirty for a preview."
        )
    files: dict[str, bytes] = {}
    modes: dict[str, int] = {}
    deleted = set(git(root, "ls-files", "--deleted", "-z").split("\0")) if allow_dirty else set()
    working_modes = (
        allow_dirty
        and git(root, "config", "--type=bool", "--default=true", "core.filemode").strip() == "true"
    )
    for entry in git(root, "ls-files", "--stage", "-z").split("\0"):
        if not entry:
            continue
        metadata, name = entry.split("\t", 1)
        mode, _object_id, stage = metadata.split()
        path = safe_path(name)
        if stage != "0" or mode not in {"100644", "100755"}:
            raise ValueError(f"Unsupported unmerged file, submodule or symbolic link: {name}")
        if path.parts[0] not in SOURCE_DIRECTORIES and name not in SOURCE_FILES:
            raise ValueError(f"Tracked file is outside the source allowlist: {name}")
        if any(part.startswith(".") for part in path.parts[1:]) or "__pycache__" in path.parts:
            raise ValueError(f"Hidden source files and caches are not allowed: {name}")
        if name in deleted:
            continue
        file = regular_file(root, name)
        with open_release_file(file) as stream:
            files[name] = stream.read()
            working_mode = os.fstat(stream.fileno()).st_mode
        executable = bool(working_mode & stat.S_IXUSR) if working_modes else mode == "100755"
        modes[name] = 0o755 if executable else 0o644
    if not allow_dirty:
        # Compare the checkout with Git's immutable tree without materializing another
        # complete copy of the source archive. Git blob IDs include the byte length.
        algorithm = git(root, "rev-parse", "--show-object-format").strip()
        changed = "Source changed while capturing the release. Retry after committing."
        entries = git(root, "ls-tree", "-r", "-z", commit).split("\0")
        seen = set()
        for entry in filter(None, entries):
            metadata, name = entry.split("\t", 1)
            mode, kind, object_id = metadata.split()
            if kind != "blob" or name not in files or mode != f"100{modes[name]:03o}":
                raise ValueError(changed)
            data = files[name]
            if git_blob_id(data, algorithm) != object_id:
                # Git can check out committed LF text as CRLF. Ship the committed bytes.
                lf = data.replace(b"\r\n", b"\n")
                if lf == data or git_blob_id(lf, algorithm) != object_id:
                    raise ValueError(changed)
                files[name] = lf
            seen.add(name)
        if seen != files.keys():
            raise ValueError(changed)
    return files, modes


def asset_snapshot(root: Path) -> dict[str, ReleaseAsset]:
    with open_release_file(regular_file(root, "SHA256SUMS")) as checksum_file:
        checksums = checksum_file.read()
    files = {"SHA256SUMS": ReleaseAsset(root / "SHA256SUMS", len(checksums), sha256(checksums))}
    for line in checksums.decode("utf-8").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  (.+)", line)
        if match is None:
            raise ValueError("Asset SHA256SUMS requires SHA-256, two spaces and a relative path.")
        expected, name = match.groups()
        path = safe_path(name)
        allowed = (
            name in {"README.md", "verification.json", "evaluation/reproduce.py"}
            or (path.name == "SHA256SUMS" and path.parts[0] in ASSET_SUFFIXES)
            or path.suffix in ASSET_SUFFIXES.get(path.parts[0], set())
        )
        if not allowed or any(part.startswith(".") for part in path.parts):
            raise ValueError(f"Asset file is outside the asset allowlist: {name}")
        if name in files:
            raise ValueError(f"Duplicate checksum path: {name}")
        source = regular_file(root, name)
        with open_release_file(source) as stream:
            size = os.fstat(stream.fileno()).st_size
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Asset checksum mismatch: {name}")
        files[name] = ReleaseAsset(source, size, expected)
    if len(files) == 1:
        raise ValueError("Asset SHA256SUMS contains no files.")
    from regimex.json_input import decode_json
    from regimex.model_bundles import MAX_BUNDLE_MANIFEST_BYTES, ModelBundle

    declared = set()
    versions = set()
    index = {}
    for name, manifest in files.items():
        path = PurePosixPath(name)
        if path.parts[0] != "models" or path.name != "manifest.json":
            continue
        model = ModelBundle.from_manifest_bytes(manifest.metadata(MAX_BUNDLE_MANIFEST_BYTES))
        if model.model_version_id in versions:
            raise ValueError(f"Duplicate model version in release assets: {model.model_version_id}")
        versions.add(model.model_version_id)
        index[str(path.parent.relative_to("models"))] = {
            "manifest_sha256": manifest.digest,
            "model_version_id": model.model_version_id,
            "members_sha256": {member.path: member.sha256 for member in model.members},
        }
        for member in model.members:
            key = str(path.parent / safe_path(member.path))
            if key in declared:
                raise ValueError(f"Duplicate model member: {key}")
            declared.add(key)
            payload = files.get(key)
            if (
                payload is None
                or payload.size != member.size_bytes
                or sha256(payload) != member.sha256
            ):
                raise ValueError(f"Missing or mismatched release model member: {key}")
    for name in files:
        path = PurePosixPath(name)
        if (
            path.parts[0] == "models"
            and path.suffix in {".npy", ".npz", ".pt"}
            and name not in declared
        ):
            raise ValueError(f"Model binary is missing a release manifest entry: {name}")
    if "models/index.json" in files:
        catalog = decode_json(files["models/index.json"].metadata(16 * 1024**2))
        if catalog != {"version": "release-model-index/1.0", "models": index}:
            raise ValueError("The release model index differs from the included bundles.")
    return files
