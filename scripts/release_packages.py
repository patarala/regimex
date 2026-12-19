"""Build Python distributions and verify their bytes against a captured checkout."""

import base64
import configparser
import csv
import hashlib
import io
import os
import stat
import subprocess
import sys
import tarfile
import tomllib
from collections.abc import Mapping, Sequence
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath
from typing import Required, TypedDict
from zipfile import ZipFile

from release_files import open_release_file, safe_path

type Source = Mapping[str, bytes]
Project = TypedDict(
    "Project",
    {
        "name": Required[str],
        "version": Required[str],
        "requires-python": Required[str],
        "dependencies": list[str],
        "optional-dependencies": dict[str, list[str]],
        "description": str,
        "readme": str,
        "license": str,
        "license-files": list[str],
        "entry-points": dict[str, dict[str, str]],
        "scripts": dict[str, str],
        "gui-scripts": dict[str, str],
    },
    total=False,
)


class EntryPoints(configparser.ConfigParser):
    def optionxform(self, optionstr: str) -> str:
        # Plugin names are case-sensitive, even though standard INI keys are not.
        return optionstr


def verify_install_metadata(data: bytes, project: Project) -> None:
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


def verify_project_page(data: bytes, project: Project, source: Source) -> None:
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
        expected = source[readme].decode("utf-8").replace("\r\n", "\n").rstrip("\n")
        body = metadata.get_payload(decode=True)
        if not isinstance(body, bytes):
            raise ValueError("Distribution description must be UTF-8 text.")
        if body.decode("utf-8").replace("\r\n", "\n").rstrip("\n") != expected:
            raise ValueError("Distribution description differs from its source README.")


def verify_wheel(wheel: ZipFile, distribution: str, project: Project, source: Source) -> None:
    prefix = f"{distribution}.dist-info/"
    descriptor = BytesHeaderParser().parsebytes(wheel.read(prefix + "WHEEL"))
    if (
        descriptor.get_all("Wheel-Version") != ["1.0"]
        or descriptor.get_all("Root-Is-Purelib") != ["true"]
        or descriptor.get_all("Tag") != ["py3-none-any"]
    ):
        raise ValueError("Expected a platform-independent Python 3 wheel.")
    entries = dict(project.get("entry-points", {}))
    if project.get("scripts"):
        entries["console_scripts"] = project["scripts"]
    if project.get("gui-scripts"):
        entries["gui_scripts"] = project["gui-scripts"]
    advertised = EntryPoints(interpolation=None, delimiters=("=",))
    if prefix + "entry_points.txt" in wheel.namelist():
        advertised.read_string(wheel.read(prefix + "entry_points.txt").decode())
    if (
        advertised.defaults()
        or {section: dict(advertised[section]) for section in advertised.sections()} != entries
    ):
        raise ValueError(
            "Wheel entry points differ from the commands or plugins in pyproject.toml."
        )
    for pattern in project.get("license-files", []):
        matches = [name for name in source if PurePosixPath(name).full_match(pattern)]
        if not matches:
            raise ValueError(f"No source license matches {pattern!r}.")
        for name in matches:
            if wheel.read(prefix + "licenses/" + name) != source[name]:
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
            checksum = hashlib.sha256(wheel.read(name)).digest()
            calculated = base64.urlsafe_b64encode(checksum).rstrip(b"=")
            if digest != "sha256=" + calculated.decode() or size != str(
                wheel.getinfo(name).file_size
            ):
                raise ValueError(f"Wheel RECORD does not verify installed file: {name}")
    if expected_names:
        raise ValueError(f"Wheel RECORD omits an installed file: {min(expected_names)}")


def _build(root: Path, timestamp: int) -> Path:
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
    return output


def _read_artifact(directory: Path, suffix: str, expected: str) -> bytes:
    matches = list(directory.glob(f"*{suffix}"))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one distribution ending in {suffix}.")
    artifact = matches[0]
    if artifact.name != expected or directory.is_symlink():
        raise ValueError(f"Distribution path differs from the release identity: {artifact.name}")
    with open_release_file(artifact) as stream:
        return stream.read()


def _check_identity(data: bytes, project: Project) -> None:
    metadata = BytesHeaderParser().parsebytes(data)
    if metadata.get_all("Name") != [project["name"]] or metadata.get_all("Version") != [
        project["version"]
    ]:
        raise ValueError("Distribution identity differs from the release configuration.")


def _check_wheel_contents(
    wheel: ZipFile, distribution: str, source: Source, package_files: set[str]
) -> bytes:
    if len(set(wheel.namelist())) != len(wheel.infolist()):
        raise ValueError("The wheel contains duplicate entries.")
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
    for name in sorted(package_files):
        if wheel.read(name.removeprefix("src/")) != source[name]:
            raise ValueError(f"Wheel resource differs from source: {name}")
    return wheel.read(f"{distribution}.dist-info/METADATA")


def _configured_sources(source: Source, include: Sequence[str]) -> set[str]:
    # Hatch includes files below a matching directory as well as direct matches.
    paths = {pattern.lstrip("/") for pattern in include}
    globs = {pattern for pattern in paths if any(char in pattern for char in "*?[")}
    prefixes = tuple(path + "/" for path in paths - globs)
    required = {name for name in source if name in paths or name.startswith(prefixes)}
    if not globs:
        return required
    for name in source.keys() - required:
        path = PurePosixPath(name)
        if any(item.full_match(pattern) for item in (path, *path.parents) for pattern in globs):
            required.add(name)
    return required


def _check_sdist(
    data: bytes,
    distribution: str,
    project: Project,
    source: Source,
    package_files: set[str],
    include: Sequence[str],
) -> bytes:
    required = package_files | {"pyproject.toml"}
    configured = _configured_sources(source, include)
    seen: set[str] = set()
    metadata = None
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as sdist:
        for member in sdist:
            if member.name in seen:
                raise ValueError("The source distribution contains duplicate entries.")
            seen.add(member.name)
            if not (member.isdir() or member.isfile()):
                raise ValueError("The source distribution contains a non-regular member.")
            name = safe_path(member.name)
            if name.parts[0] != distribution:
                raise ValueError("Unexpected root directory in the source distribution.")
            if member.isdir():
                continue
            relative = name.relative_to(distribution).as_posix()
            stream = sdist.extractfile(member)
            if stream is None:
                raise ValueError(f"Missing file in source distribution: {relative}")
            with stream:
                if relative == "PKG-INFO":
                    metadata = stream.read()
                    _check_identity(metadata, project)
                    continue
                if name.parts[1:2] == ("dist",):
                    raise ValueError("The source distribution contains generated build artifacts.")
                if name.parts[1:3] == ("src", "regimex") and relative not in package_files:
                    raise ValueError(f"Unexpected source distribution resource: {relative}")
                original = source.get(relative)
                if original is None or member.size != len(original) or stream.read() != original:
                    if relative in required:
                        raise ValueError(f"Source distribution differs from source: {relative}")
                    raise ValueError(f"Unexpected or changed source distribution file: {relative}")
                required.discard(relative)
                configured.discard(relative)
    if required:
        raise ValueError(f"Missing source distribution resource: {min(required)}")
    if metadata is None:
        raise ValueError("Source distribution is missing its package metadata.")
    if configured:
        raise ValueError(f"Missing configured source distribution file: {min(configured)}")
    return metadata


def build_distributions(root: Path, timestamp: int, source: Source) -> dict[str, bytes]:
    config = tomllib.loads(source["pyproject.toml"].decode("utf-8"))
    project: Project = config["project"]
    distribution = f"{project['name']}-{project['version']}"
    package_files = {name for name in source if name.startswith("src/regimex/")}
    targets = config.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {})
    include = targets.get("sdist", {}).get("include", [])
    output = _build(root, timestamp)

    # Verify and return the same bytes. Build hooks can change files under the staging root.
    wheel_name = f"{distribution}-py3-none-any.whl"
    sdist_name = f"{distribution}.tar.gz"
    wheel_bytes = _read_artifact(output, ".whl", wheel_name)
    sdist_bytes = _read_artifact(output, ".tar.gz", sdist_name)
    with ZipFile(io.BytesIO(wheel_bytes)) as wheel:
        wheel_metadata = _check_wheel_contents(wheel, distribution, source, package_files)
        _check_identity(wheel_metadata, project)
        sdist_metadata = _check_sdist(
            sdist_bytes, distribution, project, source, package_files, include
        )
        for metadata in (sdist_metadata, wheel_metadata):
            verify_install_metadata(metadata, project)
            verify_project_page(metadata, project, source)
        verify_wheel(wheel, distribution, project, source)
    return {f"dist/{wheel_name}": wheel_bytes, f"dist/{sdist_name}": sdist_bytes}
