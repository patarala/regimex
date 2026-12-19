"""Generate a dataset or label one partition inside the isolated worker."""

import platform
from pathlib import Path

import numpy as np
from pydantic import JsonValue

from regimex.admin_contracts import CatalogBinding, GenerationSpec, ReferenceGenerationSpec
from regimex.application.admin_inputs import SnapshotReader
from regimex.application.generation import (
    SeedAssignment,
    exchange_run_id,
    generated_snapshot_id,
    generation_recipe,
    partition_layout,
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
from regimex.market_sampling import sample_market
from regimex.segmentation import annotate
from regimex.storage import json_bytes


def _seed_assignments(spec: GenerationSpec) -> tuple[SeedAssignment, ...]:
    seeds = [
        int(np.random.SeedSequence([spec.plan.seed, index]).generate_state(1)[0])
        for index in range(spec.plan.experiment_count)
    ]
    if spec.plan.population == "exchange_and_drift":
        # Drift runs are identified by their seed and grid. Resolve rare 32-bit collisions
        # before assigning populations so every requested experiment has its own identity.
        used: set[int] = set()
        for index, seed in enumerate(seeds):
            while seed in used:
                seed = (seed + 1) % 2**32
            seeds[index] = seed
            used.add(seed)
    # Assign seed groups before simulation. No annotation outcome can influence
    # membership, random seeds, market configuration or experiment retention.
    groups = sorted(set(seeds))
    split_rng = np.random.Generator(np.random.PCG64(spec.splits.seed))
    ordering = split_rng.permutation(groups).tolist()
    drift_seeds: set[int] = set()
    if spec.mixed_recipe_version is not None:
        # Draw the corpus once from the generation seed. Partitioning may shuffle each
        # stratum, but must never choose which simulator produced an experiment.
        corpus_rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence(spec.plan.seed, spawn_key=(1,)))
        )
        drift_seeds = set(corpus_rng.permutation(groups).tolist()[1::2])
        exchange = iter(seed for seed in ordering if seed not in drift_seeds)
        drift = iter(seed for seed in ordering if seed in drift_seeds)
        ordering = [next(drift if index % 2 else exchange) for index in range(len(groups))]
    elif spec.plan.population == "exchange_and_drift":
        # Recipe 1.0 chose the source after the split shuffle. Its saved jobs replay exactly.
        drift_seeds = set(ordering[1::2])
    partitions = dict(zip(ordering, partition_layout(len(groups), spec.splits), strict=True))
    return tuple(SeedAssignment(seed, partitions[seed], seed in drift_seeds) for seed in seeds)


def generate_dataset(spec: GenerationSpec, root: Path, owner: str) -> dict[str, JsonValue]:
    recipe = generation_recipe(spec)
    version = spec.saved_generator_version
    identity = content_hash(recipe)
    assignments = _seed_assignments(spec)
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
            market = spec.plan.market or sample_market(seed, 1 + index % 2)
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
        name = f"output/snapshot-{snapshot_id}.json"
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
    (root / "output/generation-provenance.json").write_bytes(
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
        "provenance_path": "output/generation-provenance.json",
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
        name = f"output/annotation-{len(documents)}.json"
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
