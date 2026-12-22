"""Actual provider invariants and lightweight S3 deployment validation."""

import fcntl
import json
import multiprocessing
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from pathlib import Path
from threading import Event, Thread, current_thread
from types import SimpleNamespace, TracebackType
from typing import TYPE_CHECKING, Any, cast

import pytest
from test_object_store_contract import (
    RawClient,
    cleanup_owned_test_prefix,
    digest,
    s3_configuration,
    source,
)

from regimex.computation_worker import ComputationCancelled
from regimex.infrastructure.object_store import (
    ObjectCapacityError,
    ObjectConflictError,
    ObjectInfo,
    ObjectIntegrityError,
)
from regimex.infrastructure.s3_config import S3Config, S3MultipartUpload
from regimex.infrastructure.s3_object_store import S3ObjectStore
from regimex.infrastructure.s3_recovery import RecoveryS3Transfer
from regimex.infrastructure.s3_transfer import _Client, _ResponseBody
from regimex.resource_limits import TimeBudgetExceeded

if TYPE_CHECKING:
    from regimex.infrastructure.s3_coordination import S3Coordinator


@dataclass(frozen=True)
class Context:
    objects: S3ObjectStore
    client: RawClient

    @property
    def bucket(self) -> str:
        return self.objects.config.bucket

    def key(self, relative: str) -> str:
        return self.objects.config.prefix + "/" + relative


@contextmanager
def _actual_s3(config: S3Config, coordinator: S3Coordinator) -> Iterator[Context]:
    objects = S3ObjectStore(
        config, coordinator=coordinator, max_object_bytes=1024, max_total_bytes=8192
    )
    objects.check()
    try:
        yield Context(objects, cast(RawClient, objects._sdk().client))
    finally:
        cleanup_owned_test_prefix(objects)


@pytest.fixture
def actual_s3(tmp_path: Path, s3_coordinator: S3Coordinator) -> Iterator[Context]:
    with _actual_s3(s3_configuration(tmp_path / "coordination"), s3_coordinator) as context:
        yield context


def plain_config(root: Path, **values: object) -> S3Config:
    configuration: dict[str, object] = {
        "endpoint_url": "https://storage.example.invalid",
        "region": "us-east-1",
        "bucket": "private-bucket",
        "prefix": "regimex",
        "lock_root": root,
    }
    configuration.update(values)
    return S3Config.model_validate(configuration)


def test_readers_share_coordination_but_deletion_waits(
    actual_s3: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = actual_s3.objects
    path = source(tmp_path)
    info = objects.put("concurrent-read", path, expected_sha256=digest(path.read_bytes()))
    reading, release = Event(), Event()
    client = objects._sdk().client
    original_get = client.get_object

    def slow_get(**values: object) -> dict[str, object]:
        if current_thread().name.startswith("slow-reader"):
            reading.set()
            assert release.wait(5)
        return original_get(**values)

    monkeypatch.setattr(client, "get_object", slow_get)
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="slow-reader") as slow,
        ThreadPoolExecutor(max_workers=2) as concurrent,
    ):
        pending = slow.submit(objects.stat, info.key)
        try:
            assert reading.wait(5)
            assert concurrent.submit(objects.stat, info.key).result(timeout=2) == info
            deletion = concurrent.submit(objects.delete, info)
            with pytest.raises(TimeoutError):
                deletion.result(timeout=0.1)
        finally:
            release.set()
        assert pending.result(timeout=5) == info
        deletion.result(timeout=5)
    with pytest.raises(FileNotFoundError):
        objects.stat(info.key)


@pytest.mark.parametrize("operation", ("materialize", "stat"))
def test_cancelled_download_closes_body_and_keeps_generation(
    actual_s3: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    objects = actual_s3.objects
    path = source(tmp_path)
    info = objects.put("cancel-read", path, expected_sha256=digest(path.read_bytes()))
    client = objects._sdk().client
    original_get = client.get_object
    received, closed = Event(), Event()

    class ObservedBody:
        def __init__(self, body: _ResponseBody) -> None:
            self.body = body

        def __enter__(self) -> ObservedBody:
            self.reader = self.body.__enter__()
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            self.close()

        def read1(self, amount: int, *, decode_content: bool = False) -> bytes:
            result = self.reader.read1(amount, decode_content=decode_content)
            received.set()
            return result

        def close(self) -> None:
            self.body.close()
            closed.set()

    def observed_get(**values: object) -> dict[str, object]:
        result = original_get(**values)
        result["Body"] = ObservedBody(cast(_ResponseBody, result["Body"]))
        return result

    def checkpoint() -> None:
        if received.is_set():
            raise TimeBudgetExceeded("fixture transfer deadline")

    destination = tmp_path / "interrupted-copy"
    with monkeypatch.context() as patch:
        patch.setattr(client, "get_object", observed_get)
        with pytest.raises(TimeBudgetExceeded):
            if operation == "stat":
                objects.stat(info.key, checkpoint=checkpoint)
            else:
                objects.materialize(
                    info.key,
                    destination,
                    expected_sha256=info.sha256,
                    expected_size_bytes=info.size_bytes,
                    checkpoint=checkpoint,
                )
    assert closed.is_set()
    assert not destination.exists()
    assert not tuple(tmp_path.rglob(".regimex-temporary-*"))
    assert objects.stat(info.key) == info


def test_lost_coordination_session_keeps_verified_download_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "download"
    payload = b"data"
    info = ObjectInfo(key="saved", version_id="v1", sha256=digest(payload), size_bytes=4)
    lost = True

    @contextmanager
    def session(*args: object, **kwargs: object) -> Iterator[None]:
        yield
        # The coordinator checks the database session after the last byte arrives.
        if lost:
            raise OSError("lost coordination session")
        assert not destination.exists()

    def read(
        client: _Client, key: str, *, write: Callable[[bytes], object], **kwargs: object
    ) -> ObjectInfo:
        write(payload)
        return info

    objects = S3ObjectStore(
        plain_config(tmp_path / "coordination"),
        coordinator=cast("S3Coordinator", SimpleNamespace(session=session)),
        max_object_bytes=4,
        max_total_bytes=4,
    )
    monkeypatch.setattr(objects, "_ready", lambda: None)
    monkeypatch.setattr(objects, "_read", read)

    def download() -> ObjectInfo:
        return objects.materialize(
            info.key,
            destination,
            expected_sha256=info.sha256,
            expected_size_bytes=info.size_bytes,
            expected_version_id=info.version_id,
        )

    with pytest.raises(OSError, match="lost coordination session"):
        download()
    assert not destination.exists()
    assert not tuple(tmp_path.rglob(".regimex-temporary-*"))
    lost = False
    assert download() == info
    assert destination.read_bytes() == payload


def test_progressing_download_cannot_hide_the_attempt_deadline(
    actual_s3: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = actual_s3.objects
    payload = b"x" * 100
    info = objects.put("trickle", source(tmp_path, payload), expected_sha256=digest(payload))
    completed = Event()

    class SlowResponse(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                for byte in payload:
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    time.sleep(0.02)
                completed.set()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowResponse)
    worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    worker.start()
    pool = cast(Any, import_module("urllib3")).PoolManager()
    streaming_body = cast(Any, import_module("botocore.response")).StreamingBody

    def get(**_values: object) -> dict[str, object]:
        response = pool.request(
            "GET",
            f"http://127.0.0.1:{server.server_port}/object",
            preload_content=False,
            timeout=1.0,
            retries=False,
        )
        return {
            "Body": streaming_body(response, len(payload)),
            "VersionId": info.version_id,
            "ContentLength": len(payload),
        }

    started = time.monotonic()

    def checkpoint() -> None:
        if time.monotonic() - started >= 0.2:
            raise TimeBudgetExceeded("fixture operation deadline")

    destination = tmp_path / "trickle-copy"
    try:
        monkeypatch.setattr(objects._sdk().client, "get_object", get)
        with pytest.raises(TimeBudgetExceeded):
            objects.materialize(
                info.key,
                destination,
                expected_sha256=info.sha256,
                expected_size_bytes=info.size_bytes,
                checkpoint=checkpoint,
            )
        assert time.monotonic() - started < 1
        assert not completed.is_set()
        assert not destination.exists()
        assert not tuple(tmp_path.rglob(".regimex-temporary-*"))
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
        pool.clear()


@pytest.mark.parametrize("error", [ComputationCancelled, TimeBudgetExceeded])
def test_sdk_upload_preserves_the_checkpoint_error(
    actual_s3: Context,
    tmp_path: Path,
    error: type[Exception],
) -> None:
    objects = actual_s3.objects
    path = source(tmp_path)
    consuming = Event()

    def sending(**_values: object) -> None:
        consuming.set()

    # Fail only after signing/checksum preparation, when the real HTTP stack
    # consumes the body and may wrap the checkpoint exception as a transport error.
    cast(Any, objects._sdk().client).meta.events.register("before-send.s3.PutObject", sending)

    failure = error("fixture cancelled during SDK body consumption")

    def checkpoint() -> None:
        if consuming.is_set():
            raise failure

    with pytest.raises(error) as caught:
        objects.put(
            "interrupted-upload",
            path,
            expected_sha256=digest(path.read_bytes()),
            checkpoint=checkpoint,
        )
    assert caught.value is failure
    assert consuming.is_set()
    assert not tuple(objects.root.rglob(".regimex-temporary-*"))
    assert objects.inventory() == ()


@pytest.mark.parametrize(
    "endpoint",
    (
        "http://192.0.2.1:8333",
        "http://localhost:8333",
        "https://user:secret@example.invalid",
        "https://example.invalid/path",
        "https://example.invalid?token=secret",
        "https://example.invalid#fragment",
        "file:///tmp/storage",
        "https://example.invalid:0",
    ),
)
def test_unsafe_or_inert_endpoint_settings_rejected(tmp_path: Path, endpoint: str) -> None:
    with pytest.raises(ValueError):
        plain_config(tmp_path, endpoint_url=endpoint, allow_loopback_http=True)


def test_loopback_http_requires_explicit_option(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        plain_config(tmp_path, endpoint_url="http://127.0.0.1:8333")
    config = plain_config(tmp_path, endpoint_url="http://127.0.0.1:8333", allow_loopback_http=True)
    assert config.endpoint_origin == "http://127.0.0.1:8333"
    with pytest.raises(ValueError):
        plain_config(
            tmp_path,
            endpoint_url=config.endpoint_url,
            allow_loopback_http=True,
            ca_bundle=tmp_path / "ca",
        )


@pytest.mark.parametrize(
    "endpoint",
    (
        "https://operator:private-value@example.invalid",
        "https://operator:private-value",
        "https://[private-value]",
        "https://example.invalid?token=private-value",
    ),
)
def test_configuration_errors_hide_secret_bearing_endpoint(tmp_path: Path, endpoint: str) -> None:
    with pytest.raises(ValueError) as caught:
        plain_config(tmp_path, endpoint_url=endpoint)
    assert "private-value" not in str(caught.value)
    assert "private-value" not in repr(caught.value)
    assert endpoint not in str(caught.value)


def test_service_store_requires_postgres_and_rejects_an_old_staging_binding(tmp_path: Path) -> None:
    config = plain_config(tmp_path)
    with pytest.raises(ValueError, match="PostgreSQL"):
        S3ObjectStore(
            config, coordinator=cast("S3Coordinator", None), max_object_bytes=4, max_total_bytes=8
        )
    binding = tmp_path / ".regimex-s3-binding.json"
    previous = json.dumps(
        {
            "endpoint": config.endpoint_origin,
            "region": config.region,
            "bucket": config.bucket,
            "prefix": config.prefix,
            "max_object_bytes": 4,
            "max_total_bytes": 8,
        },
        sort_keys=True,
    ).encode()
    binding.write_bytes(previous)
    with pytest.raises(ValueError, match="different storage settings"):
        RecoveryS3Transfer(config, max_object_bytes=4, max_total_bytes=8)
    assert binding.read_bytes() == previous


@pytest.mark.parametrize("change", ["binding", "lock", "directory"])
def test_recovery_must_not_reinitialize_an_existing_staging_area(
    tmp_path: Path, change: str
) -> None:
    config = plain_config(tmp_path / "restore")
    parent = RecoveryS3Transfer(config, max_object_bytes=4, max_total_bytes=8)
    if change == "directory":
        parent.root.rename(tmp_path / "original")
        parent.root.mkdir()
    elif change == "binding":
        (parent.root / ".regimex-s3-binding.json").unlink()
    else:
        lock = parent.root / ".regimex-lock"
        lock.rename(tmp_path / "original-lock")
        lock.touch(mode=0o600)
    before = set(parent.root.iterdir())
    with pytest.raises(ObjectIntegrityError):
        RecoveryS3Transfer(
            config,
            max_object_bytes=4,
            max_total_bytes=8,
            expected_staging=parent.staging_identity,
        )
    assert set(parent.root.iterdir()) == before


def test_scope_and_coordination_binding_are_nonsecret_and_stable(tmp_path: Path) -> None:
    first = RecoveryS3Transfer(
        plain_config(tmp_path / "one", endpoint_url="https://STORAGE.example.invalid:443/"),
        max_object_bytes=4,
        max_total_bytes=8,
    )
    second = RecoveryS3Transfer(
        plain_config(tmp_path / "one"), max_object_bytes=4, max_total_bytes=8
    )
    assert first.scope_id == second.scope_id
    other_root = RecoveryS3Transfer(
        plain_config(tmp_path / "two"), max_object_bytes=4, max_total_bytes=8
    )
    assert other_root.scope_id == first.scope_id
    assert other_root.staging_identity != first.staging_identity
    different = RecoveryS3Transfer(
        plain_config(tmp_path / "three", prefix="other"), max_object_bytes=4, max_total_bytes=8
    )
    assert different.scope_id != first.scope_id
    with pytest.raises(ValueError, match="different storage settings"):
        RecoveryS3Transfer(plain_config(tmp_path / "one"), max_object_bytes=4, max_total_bytes=9)


def test_replacing_staging_root_preserves_provider_scope_but_invalidates_old_instance(
    tmp_path: Path,
) -> None:
    config = plain_config(tmp_path / "coordination")
    previous = RecoveryS3Transfer(config, max_object_bytes=4, max_total_bytes=8)
    previous.root.rename(tmp_path / "previous-root")
    replacement = RecoveryS3Transfer(config, max_object_bytes=4, max_total_bytes=8)
    assert previous.scope_id == replacement.scope_id
    assert previous.staging_identity != replacement.staging_identity
    with pytest.raises(ObjectIntegrityError, match="directory identity changed"):
        previous.stat("never-read")


def test_coordination_lock_wait_is_bounded_without_network(tmp_path: Path) -> None:
    objects = RecoveryS3Transfer(
        plain_config(tmp_path / "coordination"), max_object_bytes=4, max_total_bytes=8
    )
    with (objects.root / ".regimex-lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="coordination lock"):
            objects.stat("never-read")
        assert 4.5 <= time.monotonic() - started < 10


def test_constructor_is_offline_and_imports_no_sdk_or_science(tmp_path: Path) -> None:
    program = "\n".join(
        (
            "import sys",
            "from pathlib import Path",
            "from regimex.infrastructure.s3_config import S3Config, S3MultipartUpload",
            "from regimex.infrastructure.s3_object_store import S3ObjectStore",
            "from regimex.infrastructure.s3_recovery import RecoveryS3Transfer",
            "config = S3Config(",
            "    endpoint_url='https://unresolvable.invalid', region='us-east-1',",
            "    bucket='private-bucket', prefix='regimex',",
            f"    lock_root=Path({str(tmp_path / 'offline')!r}))",
            "RecoveryS3Transfer(config, max_object_bytes=4, max_total_bytes=8)",
            "S3ObjectStore(config, coordinator=object(), max_object_bytes=4, max_total_bytes=8)",
            "assert not any(name in sys.modules for name in",
            "               ('boto3', 'botocore', 'numpy', 'sklearn', 'torch'))",
        )
    )
    subprocess.run([sys.executable, "-c", program], check=True, capture_output=True, text=True)


def test_stat_streams_actual_bytes_instead_of_metadata(actual_s3: Context) -> None:
    actual_s3.client.put_object(
        Bucket=actual_s3.bucket,
        Key=actual_s3.key("forged"),
        Body=b"actual",
        Metadata={"sha256": "0" * 64},
    )
    info = actual_s3.objects.stat("forged")
    assert info.sha256 == digest(b"actual") and info.size_bytes == 6


def test_restore_empty_target_check_includes_versions_and_multipart(actual_s3: Context) -> None:
    objects = actual_s3.objects
    objects.assert_empty_store()
    actual_s3.client.put_object(Bucket=actual_s3.bucket, Key=actual_s3.key("prior"), Body=b"prior")
    actual_s3.client.delete_object(Bucket=actual_s3.bucket, Key=actual_s3.key("prior"))
    with pytest.raises(ObjectConflictError, match="empty"):
        objects.assert_empty_store()
    cleanup_owned_test_prefix(objects)
    objects.assert_empty_store()
    upload = actual_s3.client.create_multipart_upload(
        Bucket=actual_s3.bucket, Key=actual_s3.key("pending")
    )
    with pytest.raises(ObjectConflictError, match="empty"):
        objects.assert_empty_store()
    actual_s3.client.abort_multipart_upload(
        Bucket=actual_s3.bucket,
        Key=actual_s3.key("pending"),
        UploadId=upload["UploadId"],
    )
    objects.assert_empty_store()


@pytest.mark.parametrize(
    "name", (".regimex-unknown", ".regimex-temporary-" + "1" * 32, "unexpected")
)
def test_restore_empty_target_check_rejects_local_coordination_leftovers(
    actual_s3: Context, name: str
) -> None:
    (actual_s3.objects.root / name).write_bytes(b"not an empty restore target")
    with pytest.raises(ObjectConflictError, match="empty S3 coordination"):
        actual_s3.objects.assert_empty_store()


def _versioning_config(config: S3Config) -> S3Config:
    bucket = os.environ.get("REGIMEX_TEST_S3_VERSIONING_BUCKET") or config.bucket
    if bucket == config.bucket and int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1")) > 1:
        pytest.fail(
            "Set REGIMEX_TEST_S3_VERSIONING_BUCKET to a separate disposable versioned bucket "
            "or run the versioning suspension test serially"
        )
    return S3Config.model_validate({**config.model_dump(), "bucket": bucket})


def test_parallel_versioning_requires_a_separate_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = plain_config(tmp_path)
    monkeypatch.delenv("REGIMEX_TEST_S3_VERSIONING_BUCKET", raising=False)
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "1")
    assert _versioning_config(config) == config
    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "2")
    with pytest.raises(pytest.fail.Exception, match="separate disposable"):
        _versioning_config(config)
    monkeypatch.setenv("REGIMEX_TEST_S3_VERSIONING_BUCKET", config.bucket)
    with pytest.raises(pytest.fail.Exception, match="separate disposable"):
        _versioning_config(config)
    monkeypatch.setenv("REGIMEX_TEST_S3_VERSIONING_BUCKET", "versioning-test")
    assert _versioning_config(config).bucket == "versioning-test"


def test_bucket_versioning_suspension_fails_closed(
    tmp_path: Path, s3_coordinator: S3Coordinator
) -> None:
    config = s3_configuration(tmp_path / "coordination")
    with _actual_s3(_versioning_config(config), s3_coordinator) as target:
        try:
            target.client.put_bucket_versioning(
                Bucket=target.bucket, VersioningConfiguration={"Status": "Suspended"}
            )
            if target.bucket != config.bucket:
                status = target.client.get_bucket_versioning(Bucket=config.bucket)
                assert status["Status"] == "Enabled"
            with pytest.raises(ObjectIntegrityError, match="versioning enabled"):
                target.objects.put(
                    "uncommitted", source(tmp_path), expected_sha256=digest(b"payload")
                )
        finally:
            target.client.put_bucket_versioning(
                Bucket=target.bucket, VersioningConfiguration={"Status": "Enabled"}
            )
        assert target.objects.inventory() == ()


def test_new_key_must_fit_s3_version_inventory(
    tmp_path: Path, s3_coordinator: S3Coordinator
) -> None:
    config = s3_configuration(tmp_path / "coordination").model_copy(
        update={"max_inventory_entries": 2}
    )
    objects = S3ObjectStore(
        config, coordinator=s3_coordinator, max_object_bytes=4, max_total_bytes=8
    )
    upload = source(tmp_path, b"")
    checksum = digest(b"")
    try:
        first = objects.put("first", upload, expected_sha256=checksum)
        # A retained generation occupies the second slot without creating a second key.
        objects._sdk().client.put_object(
            Bucket=config.bucket, Key=f"{config.prefix}/first", Body=b""
        )
        current = objects.stat("first")
        assert current.version_id != first.version_id
        assert objects.put("first", upload, expected_sha256=checksum) == current
        with pytest.raises(ObjectCapacityError, match="entry limit"):
            objects.put("second", upload, expected_sha256=checksum)
        assert {version.version_id for version in objects.inventory()} == {
            first.version_id,
            current.version_id,
        }
        objects.delete_version(first)
        assert objects.put("second", upload, expected_sha256=checksum).key == "second"
    finally:
        cleanup_owned_test_prefix(objects)


def test_retained_old_versions_consume_quota(tmp_path: Path, s3_coordinator: S3Coordinator) -> None:
    config = s3_configuration(tmp_path / "coordination")
    objects = S3ObjectStore(
        config, coordinator=s3_coordinator, max_object_bytes=4, max_total_bytes=8
    )
    objects.check()
    client = objects._sdk().client
    try:
        original = objects.put("same", source(tmp_path, b"four"), expected_sha256=digest(b"four"))
        newer = client.put_object(Bucket=config.bucket, Key=config.prefix + "/same", Body=b"four")
        assert newer["VersionId"] != original.version_id
        with pytest.raises(ObjectCapacityError):
            objects.put("next", source(tmp_path, b"four"), expected_sha256=digest(b"four"))
        assert sum(item.size_bytes for item in objects.inventory()) == 8
        assert objects.stat_version(original.key, original.version_id) == original
        with pytest.raises(ObjectConflictError):
            objects.delete(original)
        objects.delete_version(original)
        accepted = objects.put("next", source(tmp_path, b"four"), expected_sha256=digest(b"four"))
        assert accepted.size_bytes == 4
    finally:
        cleanup_owned_test_prefix(objects)


def test_newer_generation_interleaved_with_exact_delete_survives(
    actual_s3: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects, client = actual_s3.objects, actual_s3.client
    info = objects.put("same", source(tmp_path), expected_sha256=digest(b"payload"))
    original_delete = client.delete_object
    created: list[str] = []

    def interleave(**values: object) -> dict[str, object]:
        response = client.put_object(
            Bucket=actual_s3.bucket, Key=actual_s3.key("same"), Body=b"payload"
        )
        version = response["VersionId"]
        assert isinstance(version, str)
        created.append(version)
        return original_delete(**values)

    with monkeypatch.context() as patch:
        patch.setattr(client, "delete_object", interleave)
        objects.delete(info)
    assert len(created) == 1
    assert objects.stat(info.key).version_id == created[0]
    assert objects.stat(info.key).sha256 == info.sha256


@pytest.mark.parametrize("after_commit", (False, True))
def test_ambiguous_upload_reconciles_without_new_version(
    actual_s3: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after_commit: bool
) -> None:
    client = actual_s3.client
    original_put = client.put_object
    calls = 0

    def interrupted(**values: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if calls == 1:
            if after_commit:
                original_put(**values)
            raise TimeoutError("private transport details")
        return original_put(**values)

    objects = actual_s3.objects
    path = source(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(client, "put_object", interrupted)
        with pytest.raises(OSError):
            objects.put("recovered", path, expected_sha256=digest(b"payload"))
        assert objects.capacity_report()["pending_writes"] == 1
        if after_commit:
            info = objects.put("recovered", path, expected_sha256=digest(b"payload"))
            assert objects.capacity_report()["pending_writes"] == 0
            versions = objects.inventory()
            assert len(versions) == 1 and versions[0].version_id == info.version_id
        else:
            with pytest.raises(ObjectConflictError, match="unconfirmed"):
                objects.put("recovered", path, expected_sha256=digest(b"payload"))
            assert objects.inventory() == ()
            assert objects.capacity_report()["pending_writes"] == 1
    assert calls == 1


@pytest.mark.parametrize("after_commit", [False, True])
def test_restore_never_resends_an_ambiguous_upload(
    actual_s3: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after_commit: bool
) -> None:
    restore = RecoveryS3Transfer(
        actual_s3.objects.config, max_object_bytes=1024, max_total_bytes=8192
    )
    client = restore._sdk().client
    put = client.put_object
    calls = 0

    def interrupted(**values: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if after_commit:
            put(**values)
        raise TimeoutError("lost response")

    monkeypatch.setattr(client, "put_object", interrupted)
    if after_commit:
        restored = restore.put("restored", source(tmp_path), expected_sha256=digest(b"payload"))
        assert actual_s3.objects.stat("restored") == restored
    else:
        with pytest.raises(OSError, match="did not complete"):
            restore.put("restored", source(tmp_path), expected_sha256=digest(b"payload"))
        assert actual_s3.objects.inventory() == ()
    assert calls == 1


@pytest.mark.parametrize("phase", ("read", "close"))
def test_stream_sdk_failure_is_redacted_and_partial_destination_removed(
    actual_s3: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    objects, client = actual_s3.objects, actual_s3.client
    info = objects.put("verified", source(tmp_path), expected_sha256=digest(b"payload"))
    original_get = client.get_object
    error = cast(
        Exception,
        import_module("botocore.exceptions").ReadTimeoutError(
            endpoint_url="https://operator:private-value@example.invalid"
        ),
    )
    closed: list[bool] = []

    class InterruptedBody:
        def __init__(self, body: _ResponseBody) -> None:
            self.body = body
            self.reads = 0

        def __enter__(self) -> InterruptedBody:
            self.reader = self.body.__enter__()
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            self.close()

        def read1(self, amount: int, *, decode_content: bool = False) -> bytes:
            self.reads += 1
            if phase == "read" and self.reads > 1:
                raise error
            return self.reader.read1(
                min(amount, 2) if phase == "read" else amount, decode_content=decode_content
            )

        def close(self) -> None:
            self.body.close()
            closed.append(True)
            if phase == "close":
                raise error

    def interrupted_get(**values: object) -> dict[str, object]:
        response = original_get(**values)
        response["Body"] = InterruptedBody(cast(_ResponseBody, response["Body"]))
        return response

    destination = tmp_path / "partial-download"
    with monkeypatch.context() as patch:
        patch.setattr(client, "get_object", interrupted_get)
        with pytest.raises(OSError, match="interrupted") as caught:
            objects.materialize(
                info.key,
                destination,
                expected_sha256=info.sha256,
                expected_size_bytes=info.size_bytes,
            )
    assert "private-value" not in str(caught.value)
    assert not destination.exists()
    assert not tuple(tmp_path.rglob(".regimex-temporary-*"))
    assert closed == [True]


def test_multipart_cleanup_respects_scope_cutoff_and_identity(actual_s3: Context) -> None:
    client, objects = actual_s3.client, actual_s3.objects
    response = client.create_multipart_upload(
        Bucket=actual_s3.bucket, Key=actual_s3.key("abandoned")
    )
    upload_id = response["UploadId"]
    client.upload_part(
        Bucket=actual_s3.bucket,
        Key=actual_s3.key("abandoned"),
        UploadId=upload_id,
        PartNumber=1,
        Body=b"partial",
    )
    uploads = objects.list_multipart_uploads()
    assert len(uploads) == 1 and uploads[0].key == "abandoned"
    expected = uploads[0]
    with pytest.raises(ObjectConflictError, match="newer"):
        objects.abort_multipart(expected, initiated_before=expected.initiated_at)
    assert objects.list_multipart_uploads() == uploads
    with pytest.raises(ObjectConflictError, match="stale"):
        objects.abort_multipart(
            expected.model_copy(
                update={"initiated_at": expected.initiated_at - timedelta(seconds=1)}
            ),
            initiated_before=datetime.now(UTC),
        )
    assert objects.list_multipart_uploads() == uploads
    objects.abort_multipart(expected, initiated_before=datetime.now(UTC))
    assert objects.list_multipart_uploads() == ()
    assert objects.inventory() == ()


def crash_spooling_process(
    config_json: str, coordinator: S3Coordinator, upload: str, ready: str
) -> None:
    def pause_after_staging() -> None:
        Path(ready).touch()
        while True:
            time.sleep(1)

    objects = S3ObjectStore(
        S3Config.model_validate_json(config_json),
        coordinator=coordinator,
        max_object_bytes=1024,
        max_total_bytes=8192,
    )
    objects.put(
        "never-published",
        Path(upload),
        expected_sha256=digest(b"payload"),
        before_publish=pause_after_staging,
    )


@pytest.mark.parametrize("disable_tmpfile", [False, True])
def test_sigkill_during_upload_releases_staging(
    actual_s3: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disable_tmpfile: bool
) -> None:
    if disable_tmpfile:
        monkeypatch.delattr(os, "O_TMPFILE", raising=False)
    objects = actual_s3.objects
    upload = source(tmp_path)
    ready = tmp_path / "child-spooling"
    process = multiprocessing.get_context("fork").Process(
        target=crash_spooling_process,
        args=(objects.config.model_dump_json(), objects.coordinator, str(upload), str(ready)),
    )
    try:
        process.start()
        deadline = time.monotonic() + 20
        while not ready.exists():
            assert process.is_alive() and time.monotonic() < deadline
            time.sleep(0.01)
        assert not list(objects.root.glob(".regimex-temporary-*"))
        process.kill()
        process.join(10)
        assert process.exitcode == -9
    finally:
        if process.is_alive():
            process.kill()
            process.join(10)
    assert objects.list_multipart_uploads() == ()
    with pytest.raises(FileNotFoundError):
        objects.stat("never-published")
    objects.assert_empty_store()


def test_s3_cleanup_cannot_remove_another_nodes_staging_file(
    actual_s3: Context,
    tmp_path: Path,
) -> None:
    objects = actual_s3.objects
    committed = objects.put("keep", source(tmp_path), expected_sha256=digest(b"payload"))
    leftover = objects.root / (".regimex-temporary-" + "a" * 32)
    leftover.write_bytes(b"payload")
    assert objects.list_multipart_uploads() == ()
    with pytest.raises(ObjectConflictError, match="empty S3 coordination"):
        objects.assert_empty_store()
    expected = S3MultipartUpload(
        key=leftover.name,
        upload_id="local-temporary-v1:old",
        initiated_at=datetime.now(UTC) - timedelta(days=1),
    )
    with pytest.raises(ObjectConflictError, match="node-local"):
        objects.abort_multipart(expected, initiated_before=datetime.now(UTC))
    assert leftover.read_bytes() == b"payload"
    assert objects.stat(committed.key) == committed
    assert {item.key for item in objects.inventory()} == {committed.key}


def quota_process(
    config_json: str, coordinator: S3Coordinator, upload: str, result_file: str, start_file: str
) -> None:
    objects = S3ObjectStore(
        S3Config.model_validate_json(config_json),
        coordinator=coordinator,
        max_object_bytes=4,
        max_total_bytes=4,
    )
    Path(result_file + ".ready").touch()
    deadline = time.monotonic() + 20
    while not Path(start_file).exists():
        if time.monotonic() > deadline:
            raise AssertionError("parent did not release concurrent quota test")
        time.sleep(0.01)
    try:
        objects.put(Path(result_file).name, Path(upload), expected_sha256=digest(b"four"))
    except ObjectCapacityError:
        outcome = "capacity"
    else:
        outcome = "accepted"
    Path(result_file).write_text(outcome)


def test_processes_share_one_retained_byte_quota(
    tmp_path: Path, s3_coordinator: S3Coordinator
) -> None:
    config = s3_configuration(tmp_path / "coordination")
    objects = S3ObjectStore(
        config, coordinator=s3_coordinator, max_object_bytes=4, max_total_bytes=4
    )
    objects.check()
    upload = source(tmp_path, b"four")
    start = tmp_path / "start"
    outputs = (tmp_path / "one", tmp_path / "two")
    # Each child opens its own database session and SDK client.
    context = multiprocessing.get_context("fork")
    processes = tuple(
        context.Process(
            target=quota_process,
            args=(config.model_dump_json(), s3_coordinator, str(upload), str(output), str(start)),
        )
        for output in outputs
    )
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 20
        while not all(Path(str(output) + ".ready").exists() for output in outputs):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        start.touch()
        for process in processes:
            process.join(30)
            assert process.exitcode == 0
        assert sorted(output.read_text() for output in outputs) == ["accepted", "capacity"]
        assert sum(item.size_bytes for item in objects.inventory()) == 4
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join(10)
        cleanup_owned_test_prefix(objects)


def test_inventory_pagination_and_prefix_isolation(actual_s3: Context) -> None:
    client = actual_s3.client
    for index in range(1002):
        client.put_object(Bucket=actual_s3.bucket, Key=actual_s3.key(f"many/{index:04d}"), Body=b"")
    inventory = actual_s3.objects.inventory()
    assert len(inventory) == 1002
    assert {item.key for item in inventory} == {f"many/{index:04d}" for index in range(1002)}
    assert all(item.size_bytes == 0 and not item.is_delete_marker for item in inventory)
    assert all(item.version_id != "null" for item in inventory)


@pytest.mark.parametrize("multipart", [False, True])
def test_incomplete_listing_cannot_establish_an_empty_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multipart: bool
) -> None:
    from types import SimpleNamespace

    objects = RecoveryS3Transfer(
        plain_config(tmp_path / "coordination"), max_object_bytes=4, max_total_bytes=4
    )
    client = cast(
        _Client,
        SimpleNamespace(list_multipart_uploads=lambda **_: {}, list_object_versions=lambda **_: {}),
    )
    monkeypatch.setattr(objects, "_request", lambda operation: operation())
    with pytest.raises(ObjectIntegrityError, match="pagination metadata"):
        (objects._multipart_uploads if multipart else objects._inventory)(client)


@pytest.mark.parametrize("multipart", [False, True])
def test_listing_stops_at_nonconsecutive_repeated_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multipart: bool
) -> None:
    from types import SimpleNamespace

    objects = RecoveryS3Transfer(
        plain_config(tmp_path / "coordination"), max_object_bytes=4, max_total_bytes=4
    )
    markers = iter(["a", "b", "a"])

    def listing(**_args: object) -> dict[str, object]:
        marker = next(markers)
        return {
            "IsTruncated": True,
            "NextKeyMarker": marker,
            "NextUploadIdMarker": "id",
            "NextVersionIdMarker": "id",
        }

    client = cast(
        _Client,
        SimpleNamespace(
            list_multipart_uploads=listing,
            list_object_versions=listing,
        ),
    )
    monkeypatch.setattr(objects, "_request", lambda operation: operation())
    with pytest.raises(ObjectIntegrityError, match="no progress"):
        (objects._multipart_uploads if multipart else objects._inventory)(client)


def test_empty_s3_object_requires_binary_stream_termination(
    actual_s3: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    objects = actual_s3.objects
    info = objects.put("empty", source(tmp_path, b""), expected_sha256=digest(b""))
    monkeypatch.setattr(
        actual_s3.client,
        "get_object",
        lambda **kwargs: {
            "Body": nullcontext(SimpleNamespace(read1=lambda *args, **options: None)),
            "VersionId": info.version_id,
            "ContentLength": 0,
        },
    )
    with pytest.raises(ObjectIntegrityError, match="nonbinary"):
        objects.stat("empty")


def test_cancellation_after_object_head_stops_before_download(
    actual_s3: Context, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = actual_s3.objects
    info = objects.put("slow-head", source(tmp_path), expected_sha256=digest(b"payload"))
    head = objects._head
    stopped = False

    def finish_head(*args: Any) -> dict[str, object]:
        nonlocal stopped
        record = head(*args)
        stopped = True
        return record

    def checkpoint() -> None:
        if stopped:
            raise ComputationCancelled()

    monkeypatch.setattr(objects, "_head", finish_head)
    monkeypatch.setattr(actual_s3.client, "get_object", lambda **kwargs: pytest.fail("downloaded"))
    with pytest.raises(ComputationCancelled):
        objects.stat(info.key, checkpoint=checkpoint)


def test_existing_writer_refuses_a_lost_coordination_binding(tmp_path: Path) -> None:
    objects = RecoveryS3Transfer(plain_config(tmp_path), max_object_bytes=4, max_total_bytes=8)
    binding = objects.root / ".regimex-s3-binding.json"
    binding.unlink()
    with pytest.raises(ObjectIntegrityError, match="binding disappeared"), objects._locked_root():
        pytest.fail("A lost binding was silently reinitialized.")
    assert not binding.exists()


def test_exact_absence_ignores_prefix_neighbours_even_if_inventory_is_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = S3ObjectStore(
        plain_config(tmp_path / "coordination", max_inventory_entries=1),
        coordinator=cast("S3Coordinator", object()),
        max_object_bytes=4,
        max_total_bytes=4,
    )
    full_key = objects._full_key("foo")

    def listing(**args: object) -> dict[str, object]:
        assert args["Prefix"] == full_key and "KeyMarker" not in args
        return {
            "Versions": [{"Key": full_key + "bar"}, {"Key": full_key + "z"}],
            "IsTruncated": True,
            "NextKeyMarker": full_key + "z",
            "NextVersionIdMarker": "v",
        }

    monkeypatch.setattr(objects, "_request", lambda action: action())
    client = cast(_Client, SimpleNamespace(list_object_versions=listing))
    objects._require_no_payload(client, "foo")


def test_exact_absence_detects_a_version_behind_a_page_of_delete_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = S3ObjectStore(
        plain_config(tmp_path / "coordination"),
        coordinator=cast("S3Coordinator", object()),
        max_object_bytes=4,
        max_total_bytes=4,
    )
    full_key = objects._full_key("foo")

    def listing(**args: object) -> dict[str, object]:
        if not args.get("KeyMarker"):
            return {
                "IsTruncated": True,
                "DeleteMarkers": [{"Key": full_key}],
                "NextKeyMarker": full_key,
                "NextVersionIdMarker": "v",
            }
        return {"IsTruncated": False, "Versions": [{"Key": full_key}]}

    monkeypatch.setattr(objects, "_request", lambda action: action())
    with pytest.raises(ObjectConflictError):
        objects._require_no_payload(
            cast(_Client, SimpleNamespace(list_object_versions=listing)), "foo"
        )
