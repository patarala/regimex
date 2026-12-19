"""Transfer verified model bundles between worker directories and object storage."""

import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from regimex.infrastructure.object_store import (
    ObjectInfo,
    ObjectIntegrityError,
    ObjectStore,
    ObjectUpload,
    materialize_object,
    upload_objects,
)
from regimex.model_bundles import MAX_BUNDLE_MANIFEST_BYTES, ModelBundle
from regimex.model_registry import InferenceRuntime
from regimex.service_contracts import CapacityExceeded, ModelRecord


def validate_registered_model(model: ModelRecord) -> None:
    if (
        model.manifest.sha256 != model.bundle_sha256
        or model.manifest.size_bytes > MAX_BUNDLE_MANIFEST_BYTES
        or model.bundle_size_bytes > model.inference_runtime.model_cache_budget_bytes
        or model.inference_runtime.policy_sha256 != model.inference_policy_sha256
    ):
        raise ObjectIntegrityError("registered model digest, policy or resource budget differs")


def store_verified_bundle(
    store: ObjectStore,
    root: Path,
    *,
    prefix: str,
    manifest: ModelBundle,
    manifest_sha256: str,
    inference_runtime: InferenceRuntime,
    checkpoint: Callable[[], None] | None = None,
) -> ModelRecord:
    """Bind the saved model to the bytes verified by the importer or training supervisor."""
    path = root / "manifest.json"
    files = [ObjectUpload(f"{prefix}/manifest.json", path, manifest_sha256, path.stat().st_size)]
    for member in manifest.members:
        files.append(
            ObjectUpload(
                f"{prefix}/{member.path}", root / member.path, member.sha256, member.size_bytes
            )
        )
    if sum(file.size_bytes for file in files) > inference_runtime.model_cache_budget_bytes:
        raise CapacityExceeded("Model bundle exceeds the inference cache budget.")
    manifest_object, *objects = upload_objects(store, files, checkpoint=checkpoint)
    return ModelRecord(
        model_version_id=manifest.model_version_id,
        architecture_id=manifest.architecture_id,
        bundle_sha256=manifest_sha256,
        manifest=manifest_object,
        members={member.path: info for member, info in zip(manifest.members, objects, strict=True)},
        inference_runtime=inference_runtime,
        inference_policy_sha256=inference_runtime.policy_sha256,
        created_at=datetime.now(UTC),
    )


def read_bundle_manifest(
    store: ObjectStore,
    model: ModelRecord,
    path: Path,
    *,
    before_copy: Callable[[ObjectInfo], None] | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> ModelBundle:
    if model.manifest.size_bytes > MAX_BUNDLE_MANIFEST_BYTES:
        raise ObjectIntegrityError("stored bundle manifest exceeds its input size limit")
    if model.manifest.sha256 != model.bundle_sha256:
        raise ObjectIntegrityError("stored bundle manifest differs from its registered digest")
    if before_copy is not None:
        before_copy(model.manifest)
    materialize_object(store, model.manifest, path, checkpoint=checkpoint)
    try:
        manifest = ModelBundle.from_manifest_bytes(path.read_bytes())
    except ValueError as exc:
        raise ObjectIntegrityError("stored bundle manifest is invalid") from exc
    if (manifest.model_version_id, manifest.architecture_id) != (
        model.model_version_id,
        model.architecture_id,
    ):
        raise ObjectIntegrityError("stored bundle identity differs from its registration")
    expected = {member.path: member for member in manifest.members}
    if set(expected) != set(model.members):
        raise ObjectIntegrityError("stored bundle membership differs from its manifest")
    for name, info in model.members.items():
        member = expected[name]
        if (info.sha256, info.size_bytes) != (member.sha256, member.size_bytes):
            raise ObjectIntegrityError("stored bundle member differs from its manifest")
    return manifest


def inspect_bundle(store: ObjectStore, model: ModelRecord, work_root: Path) -> ModelBundle:
    """Verify only the size-bounded manifest before admitting work or freezing choices."""
    with tempfile.TemporaryDirectory(prefix="manifest-", dir=work_root) as temporary:
        return read_bundle_manifest(store, model, Path(temporary) / "manifest.json")


def materialize_bundle(
    store: ObjectStore,
    model: ModelRecord,
    destination: Path,
    *,
    before_copy: Callable[[ObjectInfo], None] | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> None:
    destination.mkdir(mode=0o700)
    read_bundle_manifest(
        store, model, destination / "manifest.json", before_copy=before_copy, checkpoint=checkpoint
    )
    for name, info in model.members.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if before_copy is not None:
            before_copy(info)
        materialize_object(store, info, path, checkpoint=checkpoint)
