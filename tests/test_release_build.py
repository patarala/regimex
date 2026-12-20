"""Release assembly must bind source identity and keep unrelated local data out."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

BUILDER = Path(__file__).resolve().parents[1] / "scripts" / "build_release.py"


@pytest.fixture(autouse=True)
def release_scripts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(BUILDER.parent))


def captured_files(root: Path) -> dict[str, bytes]:
    from release_files import source_snapshot

    return source_snapshot(root, "HEAD", allow_dirty=False)[0]


def run(*arguments: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(arguments, cwd=cwd, text=True, capture_output=True, check=True)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "source"
    package = root / "src" / "regimex"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('"""Release test package."""\n')
    (package / "__main__.py").write_text('print("installed-release-ok")\n')
    (package / "web").mkdir()
    (package / "web" / "index.html").write_text("<h1>Bundled resource</h1>\n")
    (root / "README.md").write_text("# Release test\n")
    (root / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["hatchling==1.32.4"]\n'
        'build-backend = "hatchling.build"\n'
        '[project]\nname = "regimex"\nversion = "1.2.3"\n'
        'readme = "README.md"\nrequires-python = ">=3.14"\n'
        '[tool.hatch.build.targets.wheel]\npackages = ["src/regimex"]\n'
    )
    run("uv", "lock", "--offline", "--no-cache", "--python", sys.executable, cwd=root)
    run("git", "init", "-q", cwd=root)
    run("git", "add", ".", cwd=root)
    run(
        "git",
        "-c",
        "user.name=Release test",
        "-c",
        "user.email=release-test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "Fixture",
        cwd=root,
    )
    return root


def build(source: Path, output: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(BUILDER),
            "--source",
            str(source),
            "--output-dir",
            str(output),
            *arguments,
        ],
        cwd=source,
        env={**os.environ, "UV_OFFLINE": "true", "UV_CACHE_DIR": str(output.parent / "uv-cache")},
        text=True,
        capture_output=True,
    )


def asset_pack(root: Path, files: dict[str, bytes]) -> Path:
    root.mkdir()
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (root / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items())
    )
    return root


def test_release_builds_installable_packages_with_stable_hashes(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (source / ".env").write_text("PRIVATE_VALUE=must-not-be-shipped\n")
    (source / "untracked.json").write_text('{"private": true}\n')
    output = tmp_path / "output"
    result = build(source, output)
    assert result.returncode == 0, result.stderr
    archive_path = output / "regimex-1.2.3.zip"
    original = archive_path.read_bytes()
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        assert all(
            ".env" not in name and "untracked" not in name and "/.git/" not in name
            for name in names
        )
        prefix = "regimex-1.2.3/"
        manifest = json.loads(archive.read(prefix + "BUILD.json"))
        assert (
            manifest["source"]["commit"]
            == run("git", "rev-parse", "HEAD", cwd=source).stdout.strip()
        )
        assert manifest["source"]["working_tree_preview"] is False
        assert manifest["assets"]["included"] is False
        assert manifest["checks"]["sdist_resources"] == "passed"
        checksums = archive.read(prefix + "SHA256SUMS").decode().splitlines()
        for line in checksums:
            digest, name = line.split("  ", 1)
            assert hashlib.sha256(archive.read(prefix + name)).hexdigest() == digest
        wheel_name = next(name for name in names if name.endswith(".whl"))
        wheel = output / Path(wheel_name).name
        wheel.write_bytes(archive.read(wheel_name))
    assert (
        (output / "regimex-1.2.3.zip.sha256")
        .read_text()
        .startswith(hashlib.sha256(original).hexdigest())
    )
    environment = tmp_path / "installed"
    run(sys.executable, "-m", "venv", "--without-pip", str(environment), cwd=tmp_path)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(
        "uv",
        "pip",
        "install",
        "--offline",
        "--no-cache",
        "--python",
        str(python),
        "--no-deps",
        str(wheel),
        cwd=tmp_path,
    )
    # A caller's checkout can shadow the installed wheel even in a fresh venv.
    with monkeypatch.context() as environment_vars:
        environment_vars.setenv("PYTHONPATH", str(BUILDER.parents[1] / "src"))
        installed = run(str(python), "-I", "-m", "regimex", cwd=tmp_path)
    assert installed.stdout.strip() == "installed-release-ok"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (tmp_path / ".gitignore").write_text("*.py\n")
    (tmp_path / ".hgignore").write_text("syntax: glob\n*.html\n")
    for variable in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.setenv(variable, str(scratch))
    repeated = build(source, output)
    assert repeated.returncode == 0, repeated.stderr
    assert archive_path.read_bytes() == original


@pytest.mark.parametrize("modified", ["src/regimex/__main__.py", "README.md"])
def test_staging_changes_cannot_redefine_the_captured_source(
    source: Path, tmp_path: Path, modified: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import build_release

    stage = build_release.write_snapshot

    def change(root: Path, files: dict[str, bytes], modes: dict[str, int]) -> None:
        stage(root, files, modes)
        (root / modified).write_bytes(b"# Different from the captured commit\n")

    monkeypatch.setattr(build_release, "write_snapshot", change)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=r"differs from source|changed source distribution"):
        build_release.build_release(source, output, None, allow_dirty=False)
    assert not list(output.glob("*.zip*"))


def test_returned_distributions_are_the_exact_bytes_that_passed_verification(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import release_packages

    verify = release_packages.verify_wheel
    checked: dict[str, bytes] = {}

    def replace_after_verification(
        wheel: ZipFile,
        distribution: str,
        project: release_packages.Project,
        inputs: release_packages.Source,
    ) -> None:
        verify(wheel, distribution, project, inputs)
        for path in (source / "dist").iterdir():
            checked["dist/" + path.name] = path.read_bytes()
            path.write_bytes(b"later build")

    monkeypatch.setattr(release_packages, "verify_wheel", replace_after_verification)
    result = release_packages.build_distributions(source, 1700000000, captured_files(source))
    assert len(checked) == 2 and result == checked


def test_dirty_source_requires_explicit_preview(source: Path, tmp_path: Path) -> None:
    (source / "README.md").write_text("# Changed source\n")
    output = tmp_path / "output"
    result = build(source, output)
    assert result.returncode != 0
    assert "Commit tracked changes" in result.stderr
    assert not output.exists()
    preview = build(source, output, "--allow-dirty")
    assert preview.returncode == 0, preview.stderr
    with ZipFile(output / "regimex-1.2.3.zip") as archive:
        manifest = json.loads(archive.read("regimex-1.2.3/BUILD.json"))
        assert manifest["source"]["working_tree_preview"] is True
        assert archive.read("regimex-1.2.3/README.md") == b"# Changed source\n"


def test_release_rejects_a_version_missing_from_the_lockfile(source: Path, tmp_path: Path) -> None:
    project = source / "pyproject.toml"
    project.write_text(project.read_text().replace('version = "1.2.3"', 'version = "1.2.4"'))
    output = tmp_path / "output"
    result = build(source, output, "--allow-dirty")
    assert result.returncode != 0
    assert "uv.lock" in result.stderr
    assert not (output / "regimex-1.2.4.zip").exists()


@pytest.mark.parametrize("collision", ["zip", "sha256"])
def test_release_rejects_output_directories_before_changing_either_file(
    source: Path, tmp_path: Path, collision: str
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    archive = output / "regimex-1.2.3.zip"
    checksum = output / "regimex-1.2.3.zip.sha256"
    invalid, previous = (archive, checksum) if collision == "zip" else (checksum, archive)
    invalid.mkdir()
    previous.write_bytes(b"previous release")
    result = build(source, output)
    assert result.returncode and "Release output must be a regular file" in result.stderr
    assert invalid.is_dir() and previous.read_bytes() == b"previous release"


def test_checksum_staging_failure_preserves_published_pair(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    archive = stage / "release.zip"
    archive.write_bytes(b"replacement")
    (stage / "release.zip.sha256").mkdir()
    target = tmp_path / "release.zip"
    target.write_bytes(b"previous")
    checksum = tmp_path / "release.zip.sha256"
    expected = f"{hashlib.sha256(b'previous').hexdigest()}  release.zip\n"
    checksum.write_text(expected)

    from build_release import publish_archive as publish

    with pytest.raises(OSError):
        publish(archive, target)
    assert target.read_bytes() == b"previous"
    assert checksum.read_text() == expected


def test_concurrent_publication_recovers_after_an_interrupted_replacement(tmp_path: Path) -> None:
    target = tmp_path / "release.zip"
    checksum = tmp_path / "release.zip.sha256"
    target.write_bytes(b"old")
    checksum.write_text(hashlib.sha256(b"old").hexdigest() + "  release.zip\n")
    for name in ("first", "second"):
        stage = tmp_path / name
        stage.mkdir()
        (stage / target.name).write_bytes(name.encode())

    worker = """
import os, sys
from pathlib import Path
builder, target, name = sys.argv[1:]
target = Path(target)
sys.path.insert(0, str(Path(builder).parent))
from build_release import publish_archive as publish
if name == "first":
    replace = Path.replace
    def pause_after_zip(path, destination):
        result = replace(path, destination)
        if destination == target:
            print("ZIP replaced", flush=True)
            sys.stdin.readline()
            os._exit(23)
        return result
    Path.replace = pause_after_zip
else:
    print("publishing", flush=True)
publish(target.parent / name / target.name, target)
"""
    command = [sys.executable, "-c", worker, str(BUILDER), str(target)]
    with subprocess.Popen(
        [*command, "first"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as first:
        try:
            assert first.stdout and first.stdout.readline().strip() == "ZIP replaced"
            assert target.read_bytes() == b"first" and not checksum.exists()
            with subprocess.Popen(
                [*command, "second"], stdout=subprocess.PIPE, text=True
            ) as second:
                try:
                    assert second.stdout and second.stdout.readline().strip() == "publishing"
                    with pytest.raises(subprocess.TimeoutExpired):
                        second.wait(timeout=0.3)
                    assert first.stdin
                    first.stdin.close()
                    assert first.wait(timeout=10) == 23
                    assert second.wait(timeout=10) == 0
                finally:
                    second.kill()
        finally:
            first.kill()
    assert target.read_bytes() == b"second"
    assert checksum.read_text() == hashlib.sha256(b"second").hexdigest() + "  release.zip\n"


@pytest.mark.parametrize("change", ["remove", "make-executable", "change-content"])
def test_release_rejects_checkout_changed_since_commit_capture(source: Path, change: str) -> None:
    commit = run("git", "rev-parse", "HEAD", cwd=source).stdout.strip()
    path = "src/regimex/web/index.html"
    if change == "remove":
        run("git", "rm", path, cwd=source)
    elif change == "change-content":
        (source / path).write_bytes(b"Changed after selecting the revision")
        run("git", "add", path, cwd=source)
    else:
        (source / path).chmod(0o755)
        run("git", "add", "--chmod=+x", path, cwd=source)
    run(
        "git",
        "-c",
        "user.name=Release test",
        "-c",
        "user.email=release-test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        change,
        cwd=source,
    )
    from release_files import source_snapshot as snapshot

    with pytest.raises(ValueError, match="Source changed"):
        snapshot(source, commit, allow_dirty=False)


def test_clean_crlf_checkout_builds_the_same_release(source: Path, tmp_path: Path) -> None:
    checkout = tmp_path / "crlf"
    run(
        "git",
        "clone",
        "--quiet",
        "--config",
        "core.autocrlf=true",
        str(source),
        str(checkout),
        cwd=tmp_path,
    )
    assert b"\r\n" in (checkout / "README.md").read_bytes()
    assert not run("git", "status", "--porcelain", cwd=checkout).stdout

    archives = []
    for root in (source, checkout):
        output = tmp_path / (root.name + "-build")
        result = build(root, output)
        assert result.returncode == 0, result.stderr
        archives.append((output / "regimex-1.2.3.zip").read_bytes())
    assert archives[0] == archives[1]


def test_assets_are_verified_and_old_evidence_is_identified(source: Path, tmp_path: Path) -> None:
    assets = asset_pack(
        tmp_path / "assets",
        {"documents/guide.docx": b"editable-document", "verification.json": b'{"source": "old"}'},
    )
    (assets / "private.key").write_text("unlisted private data")
    output = tmp_path / "output"
    result = build(source, output, "--assets", str(assets))
    assert result.returncode == 0, result.stderr
    with ZipFile(output / "regimex-1.2.3.zip") as archive:
        assert not any("private.key" in name for name in archive.namelist())
        assert archive.read("regimex-1.2.3/release/documents/guide.docx") == b"editable-document"
        manifest = json.loads(archive.read("regimex-1.2.3/BUILD.json"))
        assert "do not certify this source revision" in manifest["assets"]["evidence_scope"]
    prior = (output / "regimex-1.2.3.zip").read_bytes()
    (assets / "documents" / "guide.docx").write_bytes(b"changed-document")
    failed = build(source, output, "--assets", str(assets))
    assert failed.returncode != 0
    assert "Asset checksum mismatch" in failed.stderr
    assert (output / "regimex-1.2.3.zip").read_bytes() == prior


@pytest.mark.parametrize(
    "name",
    [
        "../private.json",
        "/tmp/private.json",
        ".",
        "models/../../private.json",
        ".env",
        "documents/private.key",
    ],
)
def test_unsafe_asset_entries_fail_before_build(source: Path, tmp_path: Path, name: str) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "SHA256SUMS").write_text(f"{'0' * 64}  {name}\n")
    output = tmp_path / "output"
    result = build(source, output, "--assets", str(assets))
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert not output.exists()


def test_asset_symlinks_and_missing_files_are_rejected(source: Path, tmp_path: Path) -> None:
    assets = asset_pack(tmp_path / "assets", {"models/model.json": b"{}"})
    model = assets / "models" / "model.json"
    model.unlink()
    output = tmp_path / "output"
    missing = build(source, output, "--assets", str(assets))
    assert missing.returncode != 0
    assert "missing or not regular" in missing.stderr
    outside = tmp_path / "private.json"
    outside.write_bytes(b"{}")
    model.symlink_to(outside)
    linked = build(source, output, "--assets", str(assets))
    assert linked.returncode != 0
    assert "Symbolic links are not allowed" in linked.stderr
    assert not output.exists()


def test_linked_asset_directory_is_rejected(source: Path, tmp_path: Path) -> None:
    assets = asset_pack(tmp_path / "assets", {"models/model.json": b"{}"})
    linked_assets = tmp_path / "linked-assets"
    linked_assets.symlink_to(assets, target_is_directory=True)
    result = build(source, tmp_path / "output", "--assets", str(linked_assets))
    assert result.returncode != 0
    assert "Symbolic links are not allowed" in result.stderr


def test_working_tree_preview_captures_deletions_and_executable_changes(source: Path) -> None:
    (source / "src/regimex/__main__.py").unlink()
    module = source / "src/regimex/__init__.py"
    module.chmod(0o755)
    from release_files import source_snapshot as capture

    files, modes = capture(source, "HEAD", allow_dirty=True)
    assert "src/regimex/__main__.py" not in files
    assert modes["src/regimex/__init__.py"] == 0o755
    run("git", "config", "core.filemode", "false", cwd=source)
    _, modes = capture(source, "HEAD", allow_dirty=True)
    assert modes["src/regimex/__init__.py"] == 0o644


def test_release_paths_extract_consistently_across_platforms(tmp_path: Path) -> None:
    from build_release import write_archive as build_archive

    target = tmp_path / "archive.zip"
    for names in (
        ["docs/CON.json"],
        ["docs/Notes.md", "docs/notes.md"],
        ["models/A", "models/A/file"],
    ):
        with pytest.raises(ValueError):
            build_archive(target, "product", dict.fromkeys(names, b""), {}, 0)
        assert not target.exists()


def test_sdist_skips_runtime_data_during_file_discovery(tmp_path: Path) -> None:
    import tarfile
    from unittest.mock import patch

    from hatchling.builders.sdist import SdistBuilder

    root = tmp_path / "source"
    module = "src/regimex/__init__.py"
    (root / module).parent.mkdir(parents=True)
    for name in ("pyproject.toml", ".gitignore", "README.md", "LICENSE", module):
        (root / name).write_bytes((BUILDER.parents[1] / name).read_bytes())
    runtime = root / "var"
    runtime.mkdir()
    (runtime / "snapshot.json").write_text("{}")

    with patch("os.scandir", wraps=os.scandir) as scans:
        (path,) = SdistBuilder(str(root)).build(directory=str(tmp_path / "dist"))
    assert runtime not in {Path(call.args[0]) for call in scans.call_args_list}
    with tarfile.open(path) as archive:
        members = {entry.name.partition("/")[2] for entry in archive}
    assert module in members
    assert "var/snapshot.json" not in members


def test_sdist_verification_honors_directory_boundaries_and_patterns() -> None:
    from release_packages import _configured_sources

    required = {"src/regimex/cli.py", "docs/api/intro.md", "examples/a/run/config.json", "LICENSE"}
    files = required | {"src2/module.py", "docs/intro.md", "examples/ab/run/draft", "LICENSE.txt"}
    assert (
        _configured_sources(
            dict.fromkeys(files, b""), ["/src", "/docs/*/*.md", "/examples/?/run", "/LICENSE"]
        )
        == required
    )


def test_release_checks_sdist_contents_independently_of_wheel(
    source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tarfile

    from release_packages import build_distributions

    files = captured_files(source)
    dist = source / "dist"
    dist.mkdir()
    with ZipFile(dist / "regimex-1.2.3-py3-none-any.whl", "w") as archive:
        archive.writestr("regimex-1.2.3.dist-info/METADATA", "Name: regimex\nVersion: 1.2.3\n")
        for path in (source / "src/regimex").rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(source / "src"))
    with tarfile.open(dist / "regimex-1.2.3.tar.gz", "w:gz"):
        pass
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="Missing source distribution resource"):
        build_distributions(source, 1700000000, files)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("wheel_metadata", "Distribution identity"),
        ("wheel_resource", "Unexpected installed package"),
        ("wheel_namespace", "Unexpected top-level wheel"),
        ("sdist_metadata", "Distribution identity"),
        ("sdist_resource", "Unexpected source distribution resource"),
        ("sdist_root", "Unexpected root directory"),
        ("sdist_configuration", "differs from source: pyproject.toml"),
        ("sdist_readme", "changed source distribution file: README.md"),
    ],
)
def test_release_distributions_verify_identity_and_exclusive_package_contents(
    source: Path, monkeypatch: pytest.MonkeyPatch, fault: str, message: str
) -> None:
    import io
    import tarfile

    prefix = "regimex-1.2.3"
    metadata = b"Name: regimex\nVersion: 1.2.3\n"
    altered = metadata.replace(b"1.2.3", b"0.1.0")
    resources = [path for path in (source / "src/regimex").rglob("*") if path.is_file()]
    dist = source / "dist"
    dist.mkdir()
    with ZipFile(dist / f"{prefix}-py3-none-any.whl", "w") as archive:
        archive.writestr(
            f"{prefix}.dist-info/METADATA", altered if fault == "wheel_metadata" else metadata
        )
        for path in resources:
            archive.write(path, path.relative_to(source / "src"))
        if fault in {"wheel_namespace", "wheel_resource"}:
            archive.writestr(
                ("other" if fault == "wheel_namespace" else "regimex") + "/extra.py", b""
            )
    with tarfile.open(dist / f"{prefix}.tar.gz", "w:gz") as archive:
        data = altered if fault == "sdist_metadata" else metadata
        entry = tarfile.TarInfo(f"{prefix}/PKG-INFO")
        entry.size = len(data)
        archive.addfile(entry, io.BytesIO(data))
        for path in resources:
            archive.add(path, f"{prefix}/{path.relative_to(source)}")
        if fault in {"sdist_configuration", "sdist_readme"}:
            name = "pyproject.toml" if fault == "sdist_configuration" else "README.md"
            archive.addfile(tarfile.TarInfo(f"{prefix}/{name}"))
        if fault == "sdist_resource":
            archive.addfile(tarfile.TarInfo(f"{prefix}/src/regimex/extra.py"))
        if fault == "sdist_root":
            entry = tarfile.TarInfo("different-root")
            entry.type = tarfile.DIRTYPE
            archive.addfile(entry)
    from release_packages import build_distributions

    files = captured_files(source)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match=message):
        build_distributions(source, 1700000000, files)


def test_release_assets_require_the_weights_declared_in_the_model(tmp_path: Path) -> None:
    from test_model_bundles import bundle

    model = bundle(tmp_path / "model").model_dump(mode="json")
    files = {}
    for member in model["members"]:
        original = tmp_path / "model" / member["path"]
        member["path"] = member["role"] + (".pt" if member["role"] == "weights" else ".json")
        if member["role"] != "weights":
            files["models/test/" + member["path"]] = original.read_bytes()
    files["models/test/manifest.json"] = json.dumps(model).encode()
    from release_files import asset_snapshot as snapshot

    with pytest.raises(ValueError, match="missing a release manifest entry"):
        snapshot(asset_pack(tmp_path / "orphan", {"models/test/weights.pt": b"real"}))
    for index, content in enumerate(({}, {"models/test/weights.pt": b"else"})):
        assets = asset_pack(tmp_path / str(index), {**files, **content})
        with pytest.raises(ValueError, match="mismatched release model member"):
            snapshot(assets)


def test_wheel_checks_installer_records_plugins_and_licenses(source: Path) -> None:
    import base64
    import csv
    import io

    from release_packages import Project
    from release_packages import verify_wheel as verify

    name = "regimex-1.2.3"
    wheel_path = source / f"{name}-py3-none-any.whl"
    prefix = f"{name}.dist-info/"
    (source / "LICENSE").write_text("intended license")
    project: Project = {
        "name": "regimex",
        "version": "1.2.3",
        "requires-python": ">=3.14",
        "scripts": {"regimex": "regimex.cli:app"},
        "license-files": ["LICENSE"],
    }
    contents = {
        prefix + "WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        prefix + "licenses/LICENSE": b"intended license",
        prefix + "entry_points.txt": b"[console_scripts]\nregimex=regimex.cli:app\n",
        "regimex/__init__.py": b"payload",
    }
    for fault in ("valid", "record", "size", "omission", "plugin", "license", "tag"):
        members = contents.copy()
        if fault == "plugin":
            members[prefix + "entry_points.txt"] = b"[console_scripts]\nregimex=regimex:other"
        if fault == "license":
            members[prefix + "licenses/LICENSE"] = b"old license"
        if fault == "tag":
            members[prefix + "WHEEL"] = contents[prefix + "WHEEL"].replace(b"py3", b"py2")
        record = io.StringIO(newline="")
        writer = csv.writer(record)
        for key, data in members.items():
            entry = not key.startswith(prefix)
            if fault == "omission" and entry:
                continue
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            writer.writerow(
                (
                    key,
                    "sha256=" + ("broken" if fault == "record" and entry else digest),
                    len(data) + int(fault == "size" and entry),
                )
            )
        writer.writerow((prefix + "RECORD", "", ""))
        members[prefix + "RECORD"] = record.getvalue().encode()
        with ZipFile(wheel_path, "w") as archive:
            for key, data in members.items():
                archive.writestr(key, data)
        with ZipFile(wheel_path) as archive:
            if fault == "valid":
                verify(archive, name, project, {"LICENSE": (source / "LICENSE").read_bytes()})
            else:
                with pytest.raises(ValueError):
                    verify(archive, name, project, {"LICENSE": (source / "LICENSE").read_bytes()})


def test_distributions_install_the_configured_python_and_optional_dependencies() -> None:
    from release_packages import Project
    from release_packages import verify_install_metadata as verify

    project: Project = {
        "name": "regimex",
        "version": "1.2.3",
        "requires-python": ">=3.14,<3.15",
        "dependencies": ["example<2,>=1"],
        "optional-dependencies": {"ml": ["torch>=2; sys_platform == 'linux'"]},
    }
    metadata = (
        b"Requires-Python: <3.15,>=3.14\nProvides-Extra: ml\nRequires-Dist: example>=1,<2\n"
        b"Requires-Dist: torch>=2; sys_platform == 'linux' and extra == 'ml'\n"
    )
    verify(metadata, project)
    for old, new in (
        (b">=3.14", b">=3.13"),
        (b"Provides-Extra: ml", b"Provides-Extra: viz"),
        (b"extra == 'ml'", b"extra == 'viz'"),
        (b"example>=1,<2", b"example>=1"),
    ):
        with pytest.raises(ValueError):
            verify(metadata.replace(old, new), project)


def test_large_assets_verify_the_bytes_actually_archived(tmp_path: Path) -> None:
    from build_release import write_archive
    from release_files import asset_snapshot

    root = asset_pack(tmp_path / "assets", {"evaluation/scores.npy": b"old"})
    files = asset_snapshot(root)
    (root / "evaluation/scores.npy").write_bytes(b"new")
    with pytest.raises(ValueError, match="changed during release assembly"):
        write_archive(tmp_path / "release.zip", "product", files, {}, 0)


def test_release_pack_cannot_advertise_models_it_omits(tmp_path: Path) -> None:
    from release_files import asset_snapshot

    root = asset_pack(
        tmp_path / "assets",
        {"models/index.json": b'{"version":"release-model-index/1.0","models":{"ghost":{}}}'},
    )
    with pytest.raises(ValueError, match="model index"):
        asset_snapshot(root)


def test_package_page_and_license_match_the_project(source: Path) -> None:
    from release_packages import Project
    from release_packages import verify_project_page as verify

    project: Project = {
        "name": "regimex",
        "version": "1.2.3",
        "requires-python": ">=3.14",
        "license": "MIT",
        "description": "Fixture",
        "readme": "README.md",
    }
    original = b"Summary: Fixture\nLicense-Expression: MIT\n\n# Release test\n"
    files = captured_files(source)
    verify(original, project, files)
    for before, after in ((b"MIT", b"GPL-3.0-only"), (b"# Release test", b"stale release")):
        with pytest.raises(ValueError):
            verify(original.replace(before, after), project, files)
