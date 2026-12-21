"""Validate administrative input manifests before reading any scientific data."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated
from uuid import UUID

from pydantic import Field

from regimex.admin_contracts import (
    CatalogBinding,
    DatasetRecord,
    EvaluationSpec,
    ReferenceGenerationSpec,
    ReferenceSetRecord,
    TrainingSpec,
)
from regimex.application.scratch import private_computation_file
from regimex.benchmark_contracts import FinalEvaluationGrant
from regimex.contracts import MAX_INPUT_BYTES, Identifier, StrictModel
from regimex.data_catalog import (
    ReferenceMember,
    ReferencePartition,
    ReferenceSet,
    SnapshotMember,
    validate_reference_membership,
)
from regimex.directions import DirectionAnnotations
from regimex.exports import ExportV2, parse_export_v2
from regimex.json_input import check_json
from regimex.operations import ResolvedModel
from regimex.service_contracts import ModelRecord
from regimex.storage import read_file

type SnapshotKey = tuple[str, str]


class SnapshotFile(StrictModel):
    binding: CatalogBinding
    path: str
    # Offline callers can pass the generation receipt with its original snapshot ID.
    snapshot_id: UUID | None = None


class AnnotationFile(StrictModel):
    source_namespace: Identifier
    snapshot_id: Identifier
    path: str


@dataclass(frozen=True, slots=True)
class SnapshotReader:
    paths: dict[SnapshotKey, Path]

    def snapshot(self, member: SnapshotMember) -> bytes:
        path = self.paths.get((member.source_namespace, member.snapshot_id))
        if path is None:
            raise ValueError("The materialized input is missing a dataset snapshot.")
        return read_file(path, MAX_INPUT_BYTES)

    def export(self, member: SnapshotMember) -> ExportV2:
        export = parse_export_v2(self.snapshot(member))
        if export.content_sha256 != member.export_sha256:
            raise ValueError("Materialized export differs from the sealed dataset member.")
        return export


class DatasetFiles(StrictModel):
    dataset: DatasetRecord
    snapshots: Annotated[tuple[SnapshotFile, ...], Field(min_length=1, max_length=10000)]

    def snapshot_reader(
        self,
        root: Path,
        owner: str,
        spec: ReferenceGenerationSpec | TrainingSpec | EvaluationSpec,
    ) -> SnapshotReader:
        dataset = self.dataset
        if dataset.owner_id != owner or dataset.dataset_id != spec.dataset_id:
            raise ValueError("The materialized dataset differs from the requested dataset.")
        selected = {"train", "validation"} if isinstance(spec, TrainingSpec) else {spec.partition}
        members = dict(zip(dataset.snapshot_ids, dataset.manifest.members, strict=True))
        paths: dict[SnapshotKey, Path] = {}
        for file in self.snapshots:
            binding = file.binding
            member = members.get(binding.snapshot_id)
            if (
                member is None
                or (file.snapshot_id is not None and file.snapshot_id != binding.snapshot_id)
                or binding.source_namespace != member.source_namespace
                or binding.split_group != member.split_group
            ):
                raise ValueError("Materialized snapshot binding differs from its dataset member.")
            if member.partition not in selected:
                continue
            key = (member.source_namespace, member.snapshot_id)
            if key in paths:
                raise ValueError("Duplicate materialized dataset snapshot.")
            paths[key] = private_computation_file(root, file.path, directory="input")
        if len(paths) != sum(member.partition in selected for member in members.values()):
            raise ValueError("The materialized input is missing a dataset snapshot.")
        return SnapshotReader(paths)


class SupervisedFiles(DatasetFiles):
    reference_sets: Annotated[tuple[ReferenceSetRecord, ...], Field(min_length=1, max_length=2)]
    annotations: Annotated[tuple[AnnotationFile, ...], Field(min_length=1, max_length=10000)]

    def selected_references(self, spec: TrainingSpec | EvaluationSpec) -> dict[str, ReferenceSet]:
        expected = (
            {spec.labels_reference_set_id: "train", spec.validation_reference_set_id: "validation"}
            if isinstance(spec, TrainingSpec)
            else {spec.reference_set_id: spec.partition}
        )
        if isinstance(spec, TrainingSpec) and len(expected) != 2:
            raise ValueError("Training requires separate label and validation references.")
        selected: dict[str, ReferenceSet] = {}
        for record in self.reference_sets:
            references = record.references
            identity = references.reference_set_id
            if (
                record.owner_id != self.dataset.owner_id
                or record.dataset_id != self.dataset.dataset_id
                or expected.get(identity) != references.partition
                or identity in selected
            ):
                raise ValueError(
                    "Materialized references differ from the requested dataset or split."
                )
            selected[identity] = references
        if selected.keys() != expected.keys():
            raise ValueError("Materialized input is missing a requested reference set.")
        return selected

    def reference_reader(
        self, root: Path
    ) -> Callable[[ReferenceSet, ReferenceMember], DirectionAnnotations]:
        expected = {
            (item.source_namespace, item.snapshot_id)
            for record in self.reference_sets
            for item in record.annotations
        }
        paths: dict[SnapshotKey, Path] = {}
        for item in self.annotations:
            key = (item.source_namespace, item.snapshot_id)
            if key not in expected or key in paths:
                raise ValueError("Unexpected or duplicate materialized annotation.")
            paths[key] = private_computation_file(root, item.path, directory="input")
        if paths.keys() != expected:
            raise ValueError("The materialized input is missing reference annotations.")

        return annotation_reader(paths)


def annotation_reader(
    paths: dict[SnapshotKey, Path],
) -> Callable[[ReferenceSet, ReferenceMember], DirectionAnnotations]:
    def read(references: ReferenceSet, member: ReferenceMember) -> DirectionAnnotations:
        path = paths.get((member.source_namespace, member.snapshot_id))
        if path is None:
            raise ValueError("The materialized input is missing reference annotations.")
        data = read_file(path, MAX_INPUT_BYTES)
        check_json(data)
        return DirectionAnnotations.model_validate_json(data)

    return read


class EvaluationFiles(SupervisedFiles):
    model: ModelRecord
    final_grant: FinalEvaluationGrant | None = None

    def checked_partition(self, spec: EvaluationSpec) -> ReferencePartition:
        reference = self.selected_references(spec)[spec.reference_set_id]
        partition = validate_reference_membership(self.dataset.manifest, reference)
        grant = self.final_grant
        if spec.partition != "test":
            if grant is not None:
                raise ValueError("Validation cannot use a final evaluation grant.")
            return partition
        if (
            grant is None
            or grant.owner_id != self.dataset.owner_id
            or grant.benchmark_id != spec.benchmark_id
            or grant.dataset_id != self.dataset.dataset_id
            or grant.dataset_sha256 != self.dataset.manifest.content_sha256
            or grant.reference_set_id != reference.reference_set_id
            or grant.reference_sha256 != reference.content_sha256
            or ResolvedModel.from_record(grant) != ResolvedModel.from_record(self.model)
        ):
            raise ValueError("Final evaluation differs from the frozen authorization grant.")
        return partition


class PublicationFiles(StrictModel):
    model: ModelRecord
