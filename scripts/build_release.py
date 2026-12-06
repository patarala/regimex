"""Build a source, wheel and optional asset bundle without reading runtime data."""

from __future__ import annotations

import argparse
import base64
import configparser
import csv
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
from typing import BinaryIO, NamedTuple
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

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
def open_release_file(path: Path) -> Iterator[BinaryIO]:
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


def write_snapshot(root: Path, files: dict[str, bytes], modes: dict[str, int]) -> None:
    for name, content in files.items():
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        destination.chmod(modes.get(name, 0o644))


def verify_install_metadata(data: bytes, project: dict) -> None:
    from packaging.markers import Marker
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet

    metadata = BytesHeaderParser().parsebytes(data)
    versions = metadata.get_all("Requires-Python", [])
    if len(versions) != 1 or SpecifierSet(versions[0]) != SpecifierSet(project["requires-python"]):
        raise ValueError("Distribution Python requirement differs from pyproject.toml.")
    extras = project.get("optional-dependencies", {})
    if set(metadata.get_all("Provides-Extra", [])) != set(extras):
        raise ValueError("Distribution extras differ from pyproject.toml.")
    dependencies = {Requirement(value) for value in project.get("dependencies", [])}
    for extra, values in extras.items():
        for value in values:
            requirement = Requirement(value)
            marker = f'extra == "{extra}"'
            requirement.marker = Marker(
                f"({requirement.marker}) and {marker}" if requirement.marker else marker
            )
            dependencies.add(requirement)
    if {Requirement(value) for value in metadata.get_all("Requires-Dist", [])} != dependencies:
        raise ValueError("Distribution dependencies differ from pyproject.toml.")


def verify_project_page(data: bytes, project: dict, root: Path) -> None:
    """Check what installers and package indexes display for this distribution."""
    metadata = BytesHeaderParser().parsebytes(data)
    if "description" in project and metadata.get_all("Summary") != [project["description"]]:
        raise ValueError("Distribution summary differs from pyproject.toml.")
    if isinstance(project.get("license"), str):
        from packaging.licenses import canonicalize_license_expression

        expressions = metadata.get_all("License-Expression", [])
        if len(expressions) != 1 or canonicalize_license_expression(
            expressions[0]
        ) != canonicalize_license_expression(project["license"]):
            raise ValueError("Distribution license expression differs from pyproject.toml.")
    readme = project.get("readme")
    if isinstance(readme, str):
        expected = (root / readme).read_text(encoding="utf-8").rstrip("\n")
        body = metadata.get_payload(decode=True) or b""
        if body.decode("utf-8").replace("\r\n", "\n").rstrip("\n") != expected:
            raise ValueError("Distribution description differs from its source README.")


def verify_wheel(wheel: ZipFile, distribution: str, project: dict, root: Path) -> None:
    prefix = f"{distribution}.dist-info/"
    descriptor = BytesHeaderParser().parsebytes(wheel.read(prefix + "WHEEL"))
    if (
        descriptor.get_all("Wheel-Version") != ["1.0"]
        or descriptor.get_all("Root-Is-Purelib") != ["true"]
        or descriptor.get_all("Tag") != ["py3-none-any"]
        or Path(wheel.filename).name != f"{distribution}-py3-none-any.whl"
    ):
        raise ValueError("Expected a platform-independent Python 3 wheel.")
    entries = dict(project.get("entry-points", {}))
    for field, group in (("scripts", "console_scripts"), ("gui-scripts", "gui_scripts")):
        if project.get(field):
            entries[group] = project[field]
    advertised = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    advertised.optionxform = str
    if prefix + "entry_points.txt" in wheel.namelist():
        advertised.read_string(wheel.read(prefix + "entry_points.txt").decode())
    if {section: dict(advertised[section]) for section in advertised.sections()} != entries:
        raise ValueError(
            "Wheel entry points differ from the commands or plugins in pyproject.toml."
        )
    for pattern in project.get("license-files", []):
        for path in root.glob(pattern):
            if (
                wheel.read(prefix + "licenses/" + path.relative_to(root).as_posix())
                != path.read_bytes()
            ):
                raise ValueError("Wheel license differs from the source license.")
    record = prefix + "RECORD"
    expected_names = {item.filename for item in wheel.infolist() if not item.is_dir()}
    with io.TextIOWrapper(wheel.open(record), encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream, strict=True):
            if len(row) != 3 or row[0] not in expected_names:
                raise ValueError("Wheel RECORD has an unknown or duplicate entry.")
            name, digest, size = row
            expected_names.remove(name)
            if name == record:
                if digest or size:
                    raise ValueError("Wheel RECORD must leave its own hash and size empty.")
                continue
            with wheel.open(name) as installed:
                checksum = hashlib.file_digest(installed, "sha256").digest()
            calculated = base64.urlsafe_b64encode(checksum).rstrip(b"=")
            if digest != "sha256=" + calculated.decode() or size != str(
                wheel.getinfo(name).file_size
            ):
                raise ValueError(f"Wheel RECORD does not verify installed file: {name}")
    if expected_names:
        raise ValueError(f"Wheel RECORD omits an installed file: {min(expected_names)}")


def build_distributions(root: Path, timestamp: int) -> dict[str, bytes]:
    output = root / "dist"
    subprocess.run(
        ["uv", "lock", "--check", "--offline", "--no-cache", "--python", sys.executable],
        cwd=root,
        check=True,
    )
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
        # uv unpacks the sdist before building its wheel. Keep that second build
        # inside the same VCS boundary as the first.
        env={
            **os.environ,
            "SOURCE_DATE_EPOCH": str(timestamp),
            "TMPDIR": str(root.parent),
            "TMP": str(root.parent),
            "TEMP": str(root.parent),
            "UV_CACHE_DIR": str(root.parent / "uv-cache"),
        },
    )
    wheels = list(output.glob("*.whl"))
    sdists = list(output.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError("The build must produce exactly one wheel and one source distribution.")
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = config["project"]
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
            kind = stat.S_IFMT(member.external_attr >> 16)
            if kind not in {0, stat.S_IFDIR if member.is_dir() else stat.S_IFREG}:
                raise ValueError(f"Unexpected wheel member type: {path}")
            if member.is_dir():
                continue
            if path.parts[0] == "regimex" and f"src/{path}" not in package_files:
                raise ValueError(f"Unexpected installed package resource: {path}")
            if path.parts[0] not in {"regimex", distribution + ".dist-info"}:
                raise ValueError(f"Unexpected top-level wheel member: {path}")
        wheel_metadata = wheel.read(f"{distribution}.dist-info/METADATA")
        check_identity(wheel_metadata)
        for name, path in package_files.items():
            if wheel.read(name.removeprefix("src/")) != path.read_bytes():
                raise ValueError(f"Wheel resource differs from source: {name}")
    prefix = sdists[0].name.removesuffix(".tar.gz")
    if prefix != distribution:
        raise ValueError("Source distribution filename differs from the release identity.")
    package_files["pyproject.toml"] = root / "pyproject.toml"
    # Hatch's release configuration explicitly ships operator tools and offline resources.
    # Check absence as well as altered bytes when a configured path is omitted by the builder.
    required_paths = set()
    include = (
        config.get("tool", {})
        .get("hatch", {})
        .get("build", {})
        .get("targets", {})
        .get("sdist", {})
        .get("include", [])
    )
    for pattern in include:
        for item in root.glob(pattern.lstrip("/")):
            paths = item.rglob("*") if item.is_dir() else (item,)
            required_paths.update(
                path.relative_to(root).as_posix() for path in paths if path.is_file()
            )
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
                if name.parts[1:2] == ("dist",):
                    raise ValueError("The source distribution contains generated build artifacts.")
                required_paths.discard(relative)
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
                    sdist_metadata = stream.read()
                    check_identity(sdist_metadata)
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
        if required_paths:
            raise ValueError(f"Missing configured source distribution file: {min(required_paths)}")
    for metadata in (sdist_metadata, wheel_metadata):
        verify_install_metadata(metadata, project)
        verify_project_page(metadata, project, root)
    with ZipFile(wheels[0]) as wheel:
        verify_wheel(wheel, distribution, project, root)
    return {f"dist/{path.name}": path.read_bytes() for path in (*wheels, *sdists)}


def write_archive(
    target: Path,
    prefix: str,
    files: dict[str, bytes | ReleaseAsset],
    modes: dict[str, int],
    timestamp: int,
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
            if isinstance(content, ReleaseAsset):
                # Models and prediction arrays can be larger than RAM. Recheck the
                # bytes actually compressed in case the supplied pack changed since inspection.
                info.file_size = content.size
                info.compress_level = 9
                checksum = hashlib.sha256()
                with open_release_file(content.path) as stream, archive.open(info, "w") as member:
                    remaining = content.size
                    while remaining and (chunk := stream.read(min(remaining, 1024 * 1024))):
                        checksum.update(chunk)
                        member.write(chunk)
                        remaining -= len(chunk)
                    if remaining or stream.read(1):
                        raise ValueError(f"Asset changed during release assembly: {name}")
                if info.file_size != content.size or checksum.hexdigest() != content.digest:
                    raise ValueError(f"Asset changed during release assembly: {name}")
            else:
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
        workspace = Path(temporary)
        # Hatch searches ancestors for both ignore files and force-includes them in the sdist.
        # Stop discovery outside the snapshot even when TMPDIR is inside another checkout.
        for boundary in (".git", ".hg"):
            (workspace / boundary).mkdir()
        staging = workspace / prefix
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
        csv.Error,
        configparser.Error,
        subprocess.CalledProcessError,
    ) as error:
        print(f"Release build failed: {error}", file=sys.stderr)
        return 1
    print(f"Built {target}")
    print(f"Verify with: cd {shlex.quote(str(output))} && sha256sum -c {target.name}.sha256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
