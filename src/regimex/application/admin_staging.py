"""Verify a queued job's data and model before copying any object to scratch."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import JsonValue

from regimex.admin_contracts import (
    AdminSpec,
    CatalogBinding,
    DatasetRecord,
    EvaluationSpec,
    GenerationSpec,
    PublicationSpec,
    ReferenceGenerationSpec,
    TrainingSpec,
)
from regimex.application.admin_inputs import (
    AnnotationFile,
    DatasetFiles,
    EvaluationFiles,
    PublicationFiles,
    SnapshotFile,
    SupervisedFiles,
)
from regimex.application.model_storage import materialize_bundle
from regimex.benchmark_contracts import FinalEvaluationGrant
from regimex.contracts import MAX_INPUT_BYTES
from regimex.data_catalog import validate_reference_membership
from regimex.infrastructure.object_store import ObjectInfo, ObjectIntegrityError, materialize_object
from regimex.service_contracts import CapacityExceeded, Forbidden, ModelRecord, Principal
from regimex.storage import json_bytes

if TYPE_CHECKING:
    from regimex.application.admin_service import AdminService


@dataclass(frozen=True, slots=True)
class InputPlan:
    files: DatasetFiles | PublicationFiles | None
    copies: tuple[tuple[ObjectInfo, Path], ...] = ()

    @property
    def model(self) -> ModelRecord | None:
        return (
            self.files.model if isinstance(self.files, EvaluationFiles | PublicationFiles) else None
        )

    @property
    def context(self) -> dict[str, JsonValue]:
        return self.files.model_dump(mode="json") if self.files is not None else {}


def _final_grant(
    service: AdminService, principal: Principal, spec: EvaluationSpec
) -> FinalEvaluationGrant | None:
    if spec.partition != "test":
        return None
    if service.authorize_final_evaluation is None or spec.benchmark_id is None:
        raise Forbidden("Final evaluation requires a current frozen benchmark authorization.")
    grant = service.authorize_final_evaluation(principal, spec.benchmark_id, spec.model_version_id)
    if (
        grant.owner_id != principal.owner_id
        or grant.benchmark_id != spec.benchmark_id
        or grant.model_version_id != spec.model_version_id
        or grant.dataset_id != spec.dataset_id
        or grant.reference_set_id != spec.reference_set_id
    ):
        raise Forbidden("The queued evaluation differs from its frozen benchmark grant.")
    return grant


def _snapshots(
    service: AdminService,
    principal: Principal,
    spec: TrainingSpec | EvaluationSpec | ReferenceGenerationSpec,
    dataset: DatasetRecord,
) -> Iterator[tuple[int, CatalogBinding, ObjectInfo]]:
    partitions = {"train", "validation"} if isinstance(spec, TrainingSpec) else {spec.partition}
    selected = [
        (index, member)
        for index, member in enumerate(dataset.manifest.members)
        if member.partition in partitions
    ]
    ids = tuple(dataset.snapshot_ids[index] for index, _ in selected)
    records = service.analysis_service.repository.get_snapshots(principal, ids)
    for (index, member), snapshot in zip(selected, records, strict=True):
        if (
            snapshot.snapshot_id != dataset.snapshot_ids[index]
            or (
                snapshot.source_id,
                snapshot.run_id,
                snapshot.source_snapshot_id,
                snapshot.content_sha256,
            )
            != (member.source_id, member.run_id, member.snapshot_id, member.export_sha256)
            or (
                snapshot.instrument_ids
                and (snapshot.instrument_ids, snapshot.step_count)
                != (member.instrument_ids, member.step_count)
            )
        ):
            raise ObjectIntegrityError("Stored snapshot differs from its dataset membership.")
        binding = CatalogBinding(
            snapshot_id=snapshot.snapshot_id,
            source_namespace=member.source_namespace,
            split_group=member.split_group,
        )
        yield index, binding, snapshot.object


def plan_inputs(
    service: AdminService,
    principal: Principal,
    spec: AdminSpec,
    root: Path,
    beat: Callable[[], None],
) -> InputPlan:
    """Build the same typed file manifest the child validates after transfer."""
    if isinstance(spec, GenerationSpec):
        return InputPlan(None)
    if isinstance(spec, PublicationSpec):
        model = service.analysis_service.repository.get_model(spec.model_version_id)
        beat()
        return InputPlan(PublicationFiles(model=model))

    grant = _final_grant(service, principal, spec) if isinstance(spec, EvaluationSpec) else None
    dataset = service.get_dataset(principal, spec.dataset_id)
    if dataset.owner_id != principal.owner_id or dataset.dataset_id != spec.dataset_id:
        raise ObjectIntegrityError("Stored dataset differs from the requested dataset.")

    copies: list[tuple[ObjectInfo, Path]] = []
    snapshots = []
    for index, binding, info in _snapshots(service, principal, spec, dataset):
        path = f"input/snapshot-{index}.json"
        copies.append((info, root / path))
        snapshots.append(SnapshotFile(binding=binding, path=path))
        beat()
    if isinstance(spec, ReferenceGenerationSpec):
        files = DatasetFiles(dataset=dataset, snapshots=tuple(snapshots))
        return InputPlan(files, tuple(copies))

    ids = (
        (spec.labels_reference_set_id, spec.validation_reference_set_id)
        if isinstance(spec, TrainingSpec)
        else (spec.reference_set_id,)
    )
    sets = tuple(
        service.repository.get_reference_set(principal, identity, allow_test=grant is not None)
        for identity in ids
    )
    annotations: list[AnnotationFile] = []
    for references in sets:
        for item in references.annotations:
            path = f"input/annotation-{len(annotations)}.json"
            copies.append((item.object, root / path))
            annotations.append(
                AnnotationFile(
                    source_namespace=item.source_namespace, snapshot_id=item.snapshot_id, path=path
                )
            )
            beat()

    if isinstance(spec, TrainingSpec):
        training = SupervisedFiles(
            dataset=dataset,
            snapshots=tuple(snapshots),
            reference_sets=sets,
            annotations=tuple(annotations),
        )
        for reference in training.selected_references(spec).values():
            validate_reference_membership(dataset.manifest, reference)
        return InputPlan(training, tuple(copies))

    evaluation = EvaluationFiles(
        dataset=dataset,
        snapshots=tuple(snapshots),
        reference_sets=sets,
        annotations=tuple(annotations),
        model=service.analysis_service.repository.get_model(spec.model_version_id),
        final_grant=grant,
    )
    evaluation.checked_partition(spec)
    beat()
    return InputPlan(evaluation, tuple(copies))


def materialize_inputs(
    service: AdminService,
    plan: InputPlan,
    payload: dict[str, JsonValue],
    root: Path,
    beat: Callable[[], None],
) -> int:
    model_objects = (
        () if plan.model is None else (plan.model.manifest, *plan.model.members.values())
    )
    if any(info.size_bytes > MAX_INPUT_BYTES for info, _ in plan.copies):
        raise ObjectIntegrityError("A stored snapshot or annotation exceeds the input size limit.")
    used = len(json_bytes(payload))
    total = (
        used
        + sum(info.size_bytes for info, _ in plan.copies)
        + sum(info.size_bytes for info in model_objects)
    )
    if total > service.settings.admin_scratch_budget_bytes:
        raise CapacityExceeded(
            "Materialized inputs and request metadata exceed the scratch budget."
        )

    def before_copy(info: ObjectInfo) -> None:
        nonlocal used
        beat()
        if used + info.size_bytes > service.settings.admin_scratch_budget_bytes:
            raise CapacityExceeded("Input materialization exceeds the scratch budget.")
        used += info.size_bytes

    (root / "input").mkdir()
    for info, path in plan.copies:
        before_copy(info)
        materialize_object(service.analysis_service.store, info, path, checkpoint=beat)
        beat()
    if plan.model is not None:
        materialize_bundle(
            service.analysis_service.store,
            plan.model,
            root / "input/model",
            before_copy=before_copy,
            checkpoint=beat,
        )
        beat()
    return service.settings.admin_scratch_budget_bytes - total
