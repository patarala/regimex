"""Generate a dataset or label one partition inside the isolated worker."""

import platform
from pathlib import Path
from uuid import UUID

import numpy as np
from pydantic import JsonValue

from regimex.admin_contracts import CatalogBinding, GenerationSpec, ReferenceGenerationSpec
from regimex.application.admin_inputs import SnapshotReader
from regimex.application.generation import (
    exchange_run_id,
    generated_snapshot_id,
    generation_market,
    generation_recipe,
    seed_assignments,
)
from regimex.benchmarks import DirectionSemantics
from regimex.controlled_drift import drift_annotations, drift_export
from regimex.data_catalog import (
    DatasetManifest,
    ReferencePayload,
    SnapshotGrid,
    analysis_profile_hash,
    content_hash,
    create_reference_member,
    seal_dataset,
    seal_reference_set,
)
from regimex.directions import exchange_policy, is_mixed_direction_policy
from regimex.exports import SnapshotEncoding
from regimex.market_export import simulate_export
from regimex.market_identity import DRIFT_SOURCE_ID, drift_seed_group, market_seed_group
from regimex.segmentation import annotate
from regimex.storage import json_bytes

PROVENANCE_PATH = "output/generation-provenance.json"


def snapshot_path(snapshot_id: UUID) -> str:
    return f"output/snapshot-{snapshot_id}.json"


def annotation_path(index: int) -> str:
    return f"output/annotation-{index}.json"


def generate_dataset(spec: GenerationSpec, root: Path, owner: str) -> dict[str, JsonValue]:
    recipe = generation_recipe(spec)
    version = spec.saved_generator_version
    identity = content_hash(recipe)
    assignments = seed_assignments(spec)
    # Freeze the entire mapping before simulation. Counts alone miss a pair
    # of seeds accidentally exchanged between validation and test.
    assignment_sha256 = content_hash(assignments)
    sources = []
    records: list[JsonValue] = []
    provenance = []
    (root / "output").mkdir()
    for index, (seed, partition, drift) in enumerate(assignments):
        encoding = SnapshotEncoding()
        detail: dict[str, JsonValue]
        if drift:
            export = drift_export(seed, spec.plan.step_count, encoding=encoding)
            group = drift_seed_group(seed)
            detail = {
                "source_id": DRIFT_SOURCE_ID,
                "configuration_id": export.source.configuration_id,
            }
        else:
            market = generation_market(spec, seed, index)
            external_id = exchange_run_id(identity, index)
            export, audit = simulate_export(
                market,
                seed=seed,
                steps=spec.plan.step_count,
                configuration_id=identity,
                run_id=external_id,
                generator_version=version,
                encoding=encoding,
            )
            group = market_seed_group(seed)
            detail = {
                "market": market.model_dump(mode="json"),
                "audit": audit.model_dump(mode="json"),
            }
        external_id = export.source.run_id
        snapshot_id = generated_snapshot_id(owner, external_id)
        namespace = content_hash([owner, export.source.source_id, external_id])
        binding = CatalogBinding(
            snapshot_id=snapshot_id,
            source_namespace=namespace,
            split_group=group,
        )
        sources.append(binding.member_for_validated_export(export, partition))
        name = snapshot_path(snapshot_id)
        with (root / name).open("wb") as stream:
            stream.writelines(encoding.sealed_chunks(export.content_sha256))
        records.append(
            {
                "snapshot_id": str(snapshot_id),
                "binding": binding.model_dump(mode="json"),
                "path": name,
            }
        )
        provenance.append(
            {
                "snapshot_id": str(snapshot_id),
                "seed": seed,
                **detail,
            }
        )
    manifest = seal_dataset(spec.dataset_id, tuple(sources))
    (root / PROVENANCE_PATH).write_bytes(
        json_bytes(
            {
                **recipe,
                "splits": spec.splits.model_dump(mode="json"),
                "numpy_version": np.__version__,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "members": provenance,
            }
        )
    )
    return {
        "manifest": manifest.model_dump(mode="json"),
        "assignment_sha256": assignment_sha256,
        "snapshots": records,
        "provenance_path": PROVENANCE_PATH,
    }


def generate_references(
    spec: ReferenceGenerationSpec, manifest: DatasetManifest, snapshots: SnapshotReader, root: Path
) -> dict[str, JsonValue]:
    policy = spec.saved_policy
    members = []
    documents: list[JsonValue] = []
    (root / "output").mkdir()
    for member in manifest.members:
        if member.partition != spec.partition:
            continue
        export = snapshots.export(member)
        grid = SnapshotGrid.from_export(export)
        if is_mixed_direction_policy(policy):
            if export.source.source_id == DRIFT_SOURCE_ID:
                annotations = drift_annotations(export, spec.analysis, policy=policy)
                annotations.validate_for(grid)
            else:
                annotations = annotate(
                    grid, spec.analysis, policy=exchange_policy(policy)
                ).model_copy(update={"policy": policy})
        else:
            annotations = annotate(grid, spec.analysis, policy=policy)
        members.append(create_reference_member(member, annotations))
        name = annotation_path(len(documents))
        (root / name).write_bytes(json_bytes(annotations.model_dump(mode="json")))
        documents.append(
            {
                "source_namespace": member.source_namespace,
                "snapshot_id": member.snapshot_id,
                "path": name,
            }
        )
    references = seal_reference_set(
        ReferencePayload(
            reference_set_id=spec.reference_set_id,
            dataset_sha256=manifest.content_sha256,
            partition=spec.partition,
            kind="automatic",
            policy=policy,
            semantics=DirectionSemantics(
                profile_sha256=analysis_profile_hash(spec.analysis),
                decoder_version=spec.analysis.decoder_version,
            ),
            analysis_profile=spec.analysis,
            members=tuple(members),
        )
    )
    return {"references": references.model_dump(mode="json"), "annotations": documents}
