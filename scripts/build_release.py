"""Build a source, wheel and optional asset bundle without reading runtime data."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import ntpath
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

SOURCE_DIRECTORIES = {".github", "deploy", "docs", "schemas", "scripts", "src", "tests"}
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


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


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
        files[name] = file.read_bytes()
        executable = bool(file.stat().st_mode & stat.S_IXUSR) if working_modes else mode == "100755"
        modes[name] = 0o755 if executable else 0o644
    if not allow_dirty:
        archive = subprocess.check_output(
            ["git", "-C", str(root), "-c", "tar.umask=0000", "archive", commit]
        )
        # Bind the file set and executable bits as well as the contents to the captured commit.
        changed = "Source changed while capturing the release. Retry after committing."
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            members = {member.name: member for member in source if not member.isdir()}
            if members.keys() != files.keys():
                raise ValueError(changed)
            for name, member in members.items():
                if not member.isfile() or bool(member.mode & 0o111) != bool(modes[name] & 0o111):
                    raise ValueError(changed)
                reader = source.extractfile(member)
                if reader is None or reader.read() != files[name]:
                    raise ValueError(changed)
    return files, modes


def asset_snapshot(root: Path) -> dict[str, bytes]:
    checksums = regular_file(root, "SHA256SUMS").read_bytes()
    files = {"SHA256SUMS": checksums}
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
        content = regular_file(root, name).read_bytes()
        if sha256(content) != expected:
            raise ValueError(f"Asset checksum mismatch: {name}")
        files[name] = content
    if len(files) == 1:
        raise ValueError("Asset SHA256SUMS contains no files.")
    declared = set()
    for name in files:
        path = PurePosixPath(name)
        if path.parts[0] != "models" or path.name != "manifest.json":
            continue
        model = json.loads(files[name])
        members = model.get("members") if isinstance(model, dict) else None
        if not isinstance(members, list) or not members:
            raise ValueError(f"No model members declared in {name}")
        for member in members:
            if not isinstance(member, dict) or not isinstance(member.get("path"), str):
                raise ValueError(f"Invalid model member in {name}")
            key = str(path.parent / safe_path(member["path"]))
            if key in declared:
                raise ValueError(f"Duplicate model member: {key}")
            declared.add(key)
            payload = files.get(key)
            if (
                payload is None
                or len(payload) != member.get("size_bytes")
                or sha256(payload) != member.get("sha256")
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
    return files


def write_snapshot(root: Path, files: dict[str, bytes], modes: dict[str, int]) -> None:
    for name, content in files.items():
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        destination.chmod(modes.get(name, 0o644))


def build_distributions(root: Path, timestamp: int) -> dict[str, bytes]:
    output = root / "dist"
    subprocess.run(
        [
            "uv",
            "build",
            "--no-build-isolation",
            "--python",
            sys.executable,
            "--no-create-gitignore",
            "--out-dir",
            str(output),
            str(root),
        ],
        check=True,
        env={**os.environ, "SOURCE_DATE_EPOCH": str(timestamp)},
    )
    wheels = list(output.glob("*.whl"))
    sdists = list(output.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError("The build must produce exactly one wheel and one source distribution.")
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    distribution = f"{project['name']}-{project['version']}"

    def check_identity(data: bytes) -> None:
        metadata = BytesHeaderParser().parsebytes(data)
        if any(metadata.get_all(key) != [project[key.lower()]] for key in ("Name", "Version")):
            raise ValueError("Distribution identity differs from the release configuration.")

    package_files = {
        path.relative_to(root).as_posix(): path
        for path in (root / "src" / "regimex").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    with ZipFile(wheels[0]) as wheel:
        if len(set(wheel.namelist())) != len(wheel.infolist()):
            raise ValueError("The wheel contains duplicate entries.")
        if not wheels[0].name.startswith(distribution + "-"):
            raise ValueError("Wheel filename differs from the release identity.")
        for member in wheel.infolist():
            path = safe_path(member.filename.removesuffix("/"))
            if member.is_dir():
                continue
            if path.parts[0] == "regimex" and f"src/{path}" not in package_files:
                raise ValueError(f"Unexpected installed package resource: {path}")
            if path.parts[0] not in {"regimex", distribution + ".dist-info"}:
                raise ValueError(f"Unexpected top-level wheel member: {path}")
        check_identity(wheel.read(f"{distribution}.dist-info/METADATA"))
        for name, path in package_files.items():
            if wheel.read(name.removeprefix("src/")) != path.read_bytes():
                raise ValueError(f"Wheel resource differs from source: {name}")
    prefix = sdists[0].name.removesuffix(".tar.gz")
    if prefix != distribution:
        raise ValueError("Source distribution filename differs from the release identity.")
    package_files["pyproject.toml"] = root / "pyproject.toml"
    with tarfile.open(sdists[0]) as sdist:
        seen: set[str] = set()
        has_metadata = False
        for member in sdist:
            if member.name in seen:
                raise ValueError("The source distribution contains duplicate entries.")
            seen.add(member.name)
            if not (member.isdir() or member.isfile()):
                raise ValueError("The source distribution contains a non-regular member.")
            name = safe_path(member.name)
            if name.parts[0] != prefix:
                raise ValueError("Unexpected root directory in the source distribution.")
            if member.isfile():
                relative = name.relative_to(prefix).as_posix()
                expected = package_files.pop(relative, None)
                if expected is not None:
                    stream = sdist.extractfile(member)
                    if stream is None or stream.read() != expected.read_bytes():
                        raise ValueError(f"Source distribution differs from source: {relative}")
                elif name.parts[1:3] == ("src", "regimex"):
                    raise ValueError(f"Unexpected source distribution resource: {relative}")
                elif relative == "PKG-INFO":
                    stream = sdist.extractfile(member)
                    assert stream is not None
                    check_identity(stream.read())
                    has_metadata = True
                else:
                    original = root / relative
                    stream = sdist.extractfile(member)
                    if (
                        not original.is_file()
                        or stream is None
                        or stream.read() != original.read_bytes()
                    ):
                        raise ValueError(
                            f"Unexpected or changed source distribution file: {relative}"
                        )
        if package_files:
            raise ValueError(f"Missing source distribution resource: {min(package_files)}")
        if not has_metadata:
            raise ValueError("Source distribution is missing its package metadata.")
    return {f"dist/{path.name}": path.read_bytes() for path in (*wheels, *sdists)}


def write_archive(
    target: Path, prefix: str, files: dict[str, bytes], modes: dict[str, int], timestamp: int
) -> None:
    # ZIP records use a 7-bit year offset from 1980.
    first = datetime(1980, 1, 1, tzinfo=UTC).timestamp()
    last = datetime(2107, 12, 31, 23, 59, 58, tzinfo=UTC).timestamp()
    date = datetime.fromtimestamp(min(max(timestamp, first), last), UTC)
    paths: dict[str, str] = {}
    for name in files:
        path = safe_path(name)
        for part in (*path.parents, path):
            spelling = part.as_posix()
            key = unicodedata.normalize("NFC", spelling).casefold()
            if paths.setdefault(key, spelling) != spelling or (part != path and spelling in files):
                raise ValueError(f"Archive paths collide on extraction: {spelling!r}")
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo(f"{prefix}/{name}", date.timetuple()[:6])
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | modes.get(name, 0o644)) << 16
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, content, compresslevel=9)


def check_output_file(path: Path) -> None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISREG(mode):
        raise ValueError(f"Release output must be a regular file: {path}")


@contextmanager
def publication_lock(target: Path) -> Iterator[Callable[[], None]]:
    """Serialize the final renames and provide a directory sync where supported."""
    if sys.platform == "win32":
        import msvcrt

        lock_path = target.with_name(f".{target.name}.lock")
        check_output_file(lock_path)
        with lock_path.open("a+b") as lock:
            # Windows permits locking a byte beyond EOF, even when the file is empty.
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield lambda: None
            finally:
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            yield lambda: os.fsync(directory)
        finally:
            os.close(directory)


def publish_archive(archive: Path, target: Path) -> None:
    checksum_target = target.with_name(target.name + ".sha256")
    checksum = archive.with_name(checksum_target.name)
    with archive.open("r+b") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        os.fsync(stream.fileno())
    with checksum.open("x", encoding="ascii", newline="\n") as sidecar:
        sidecar.write(f"{digest}  {target.name}\n")
        sidecar.flush()
        os.fsync(sidecar.fileno())
    with publication_lock(target) as sync_directory:
        check_output_file(target)
        check_output_file(checksum_target)
        # Readers use the checksum as the publication marker. Invalidate it before switching ZIPs.
        checksum_target.unlink(missing_ok=True)
        sync_directory()
        archive.replace(target)
        sync_directory()
        checksum.replace(checksum_target)
        sync_directory()


def build_release(root: Path, output: Path, assets: Path | None, *, allow_dirty: bool) -> Path:
    commit = git(root, "rev-parse", "HEAD").strip()
    source, modes = source_snapshot(root, commit, allow_dirty=allow_dirty)
    configuration = tomllib.loads(source["pyproject.toml"].decode("utf-8"))
    version = configuration["project"]["version"]
    if not isinstance(version, str) or re.fullmatch(r"[0-9][A-Za-z0-9.+-]*", version) is None:
        raise ValueError("The project version is not a safe release filename.")
    timestamp = int(git(root, "show", "-s", "--format=%ct", commit))
    source_hashes = {name: sha256(content) for name, content in sorted(source.items())}
    imported = asset_snapshot(assets) if assets is not None else {}
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"regimex-{version}"
    target = output / f"{prefix}.zip"
    # All packages use this immutable snapshot, even if the working tree changes later.
    with tempfile.TemporaryDirectory(prefix="regimex-release-") as temporary:
        staging = Path(temporary) / prefix
        write_snapshot(staging, source, modes)
        distributions = build_distributions(staging, timestamp)
        files = {
            **source,
            **distributions,
            **{f"release/{name}": content for name, content in imported.items()},
        }
        files["BUILD.json"] = json_bytes(
            {
                "schema_version": "1",
                "version": version,
                "source": {
                    "commit": commit,
                    "working_tree_preview": allow_dirty,
                    "files": source_hashes,
                    "sha256": sha256(
                        json.dumps(source_hashes, sort_keys=True, separators=(",", ":")).encode()
                    ),
                },
                "checks": {
                    "package_build": "passed",
                    "wheel_resources": "passed",
                    "sdist_resources": "passed",
                },
                "assets": {
                    "included": bool(imported),
                    "files": {name: sha256(content) for name, content in sorted(imported.items())},
                    "evidence_scope": (
                        "Imported reports, documents and verification describe the assets. "
                        "They do not certify this source revision; no training or tests were rerun."
                    ),
                },
            }
        )
        files["SHA256SUMS"] = "".join(
            f"{sha256(content)}  {name}\n" for name, content in sorted(files.items())
        ).encode()
        with tempfile.TemporaryDirectory(dir=output, prefix=f".{prefix}-") as directory:
            pending = Path(directory) / target.name
            pending.touch(mode=0o600)
            write_archive(pending, prefix, files, modes, timestamp)
            publish_archive(pending, target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output-dir", type=Path, help="Output directory (default: release/build)."
    )
    parser.add_argument("--assets", type=Path, help="Asset directory containing SHA256SUMS.")
    parser.add_argument("--allow-dirty", action="store_true", help="Build a working-tree preview.")
    args = parser.parse_args()
    root = args.source.resolve()
    output = args.output_dir.resolve() if args.output_dir else root / "release" / "build"
    assets = args.assets.absolute() if args.assets else None
    if shutil.which("uv") is None:
        parser.error("uv must be available on PATH.")
    try:
        target = build_release(root, output, assets, allow_dirty=args.allow_dirty)
    except (
        OSError,
        ValueError,
        KeyError,
        BadZipFile,
        tarfile.TarError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"Release build failed: {error}", file=sys.stderr)
        return 1
    print(f"Built {target}")
    print(f"Verify with: cd {shlex.quote(str(output))} && sha256sum -c {target.name}.sha256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
