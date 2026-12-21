"""Generate and reopen the same training and validation inputs for a local comparison."""

from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter

from regimex.admin_contracts import GenerationSpec, ReferenceGenerationSpec
from regimex.application.admin_inputs import SnapshotReader, annotation_reader
from regimex.application.dataset_generation import (
    PROVENANCE_PATH,
    annotation_path,
    generate_dataset,
    generate_references,
    snapshot_path,
)
from regimex.application.generation import (
    generated_snapshot_id,
    seed_assignments,
    verify_generation_provenance,
)
from regimex.application.scratch import private_computation_file
from regimex.contracts import MAX_INPUT_BYTES, StrictModel
from regimex.data_catalog import DatasetManifest, ReferenceSet, TrainingCatalog
from regimex.directions import DIRECTION_POLICY, MIXED_DIRECTION_POLICY, TRAINING_PROFILES
from regimex.operations import Sha256
from regimex.storage import json_bytes, read_file

EXPERIMENT_OWNER = "offline-experiment"
type SelectionPartition = Literal["train", "validation"]


def require_selection_population(generation: GenerationSpec) -> None:
    if generation.plan.population == "exchange_and_drift":
        assignments = seed_assignments(generation)
        for part in ("train", "validation"):
            if len({row.drift for row in assignments if row.partition == part}) != 2:
                raise ValueError(
                    f"Mixed {part} requires at least two groups. Increase the split size."
                )


def _snapshots(root: Path, dataset: DatasetManifest) -> SnapshotReader:
    return SnapshotReader(
        {
            (member.source_namespace, member.snapshot_id): private_computation_file(
                root,
                snapshot_path(generated_snapshot_id(EXPERIMENT_OWNER, member.run_id)),
                directory="output",
            )
            for member in dataset.members
            if member.partition in ("train", "validation")
        }
    )


class ExperimentData(StrictModel):
    dataset: DatasetManifest
    assignment_sha256: Sha256
    labels: ReferenceSet
    validation: ReferenceSet

    @classmethod
    def generate(cls, root: Path, generation: GenerationSpec, profile: str) -> ExperimentData:
        raw = generate_dataset(generation, root, EXPERIMENT_OWNER)
        dataset = DatasetManifest.for_modeling(json_bytes(raw["manifest"]))
        snapshots = _snapshots(root, dataset)
        mixed = generation.plan.population == "exchange_and_drift"

        def label(part: SelectionPartition) -> ReferenceSet:
            spec = ReferenceGenerationSpec(
                dataset_id=generation.dataset_id,
                reference_set_id=f"{generation.dataset_id}-{part}",
                partition=part,
                analysis=TRAINING_PROFILES[profile],
                analysis_profile_id=profile,
                policy=MIXED_DIRECTION_POLICY if mixed else DIRECTION_POLICY,
            )
            folder = root / part
            folder.mkdir()
            result = generate_references(spec, dataset, snapshots, folder)
            return ReferenceSet.model_validate_json(json_bytes(result["references"]))

        return cls(
            dataset=dataset,
            assignment_sha256=TypeAdapter(Sha256).validate_python(raw["assignment_sha256"]),
            labels=label("train"),
            validation=label("validation"),
        )

    def catalog(self, root: Path, generation: GenerationSpec) -> TrainingCatalog:
        provenance = private_computation_file(root, PROVENANCE_PATH, directory="output")
        verify_generation_provenance(
            read_file(provenance, MAX_INPUT_BYTES),
            generation,
            self.dataset,
            EXPERIMENT_OWNER,
            self.assignment_sha256,
        )
        snapshots = _snapshots(root, self.dataset)
        # Resolve filenames from ordered membership, never from paths supplied by the plan.
        annotations = {
            (member.source_namespace, member.snapshot_id): private_computation_file(
                root, f"{refs.partition}/{annotation_path(index)}", directory="input"
            )
            for refs in (self.labels, self.validation)
            for index, member in enumerate(refs.members)
        }
        return TrainingCatalog(
            self.dataset,
            self.labels,
            self.validation,
            snapshots.snapshot,
            annotation_reader(annotations),
        )
