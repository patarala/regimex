"""Build a source, wheel and optional asset bundle without reading runtime data."""

from __future__ import annotations

import argparse
import configparser
import csv
import hashlib
import json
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
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

from release_files import (
    ReleaseAsset,
    asset_snapshot,
    git,
    open_release_file,
    safe_path,
    sha256,
    source_snapshot,
)
from release_packages import build_distributions


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def write_snapshot(root: Path, files: dict[str, bytes], modes: dict[str, int]) -> None:
    for name, content in files.items():
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        destination.chmod(modes.get(name, 0o644))


def write_archive(
    target: Path,
    prefix: str,
    files: Mapping[str, bytes | ReleaseAsset],
    modes: Mapping[str, int],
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
        distributions = build_distributions(staging, timestamp, source)
        files: dict[str, bytes | ReleaseAsset] = {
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
