"""Check the offline cache and platform boundary of the disposable S3 fixture."""

import hashlib
import io
import platform
import tarfile
from pathlib import Path

import pytest
from support import run_storage_tests as storage


@pytest.mark.parametrize(
    ("machine", "archive"), [("x86_64", "linux_amd64"), ("aarch64", "linux_arm64")]
)
def test_native_provider_matches_the_linux_machine(
    monkeypatch: pytest.MonkeyPatch, machine: str, archive: str
) -> None:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: machine)
    assert storage.native_release().archive == archive
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    with pytest.raises(ValueError, match="requires Linux"):
        storage.native_release()


def test_download_verifies_before_publishing_and_rechecks_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = b"fixture data"
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
        member = tarfile.TarInfo("weed")
        member.size = len(executable)
        bundle.addfile(member, io.BytesIO(executable))
    payload = archive.getvalue()
    release = storage.NativeRelease(
        "linux_amd64", hashlib.sha256(payload).hexdigest(), hashlib.sha256(executable).hexdigest()
    )
    monkeypatch.setattr(storage, "native_release", lambda: release)
    monkeypatch.setattr(storage, "urlopen", lambda *a, **k: io.BytesIO(b"partial"))
    with pytest.raises(ValueError, match="pinned release archive"):
        storage.download_provider(tmp_path)
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(storage, "urlopen", lambda *a, **k: io.BytesIO(payload))
    cached = storage.download_provider(tmp_path)
    assert cached.read_bytes() == executable
    assert cached.stat().st_mode & 0o777 == 0o700
    monkeypatch.setattr(storage, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    assert storage.download_provider(tmp_path) == cached
    cached.write_bytes(b"modified")
    with pytest.raises(ValueError, match="binary differs"):
        storage.download_provider(tmp_path)
