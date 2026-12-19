"""Scientific administrative tasks executed only in an isolated child process."""

import hashlib
import platform
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
from pydantic import JsonValue, RootModel

from regimex import __version__
from regimex.admin_contracts import (
    AdminSpec,
    CatalogBinding,
    DatasetRecord,
    EvaluationSpec,
    GenerationSpec,
    PublicationSpec,
    ReferenceGenerationSpec,
    ReferenceSetRecord,
    TrainingSpec,
)
from regimex.application.analysis_computation import restore_predictor
from regimex.application.generation import (
    SeedAssignment,
    exchange_run_id,
    generated_snapshot_id,
    generation_recipe,
    partition_layout,
)
from regimex.application.model_storage import validate_registered_model
from regimex.application.scratch import private_computation_file
from regimex.application.training import (
    SharedSelectionEvaluator,
    TrainingRequest,
    mixed_interval_evaluator,
    observation_inputs,
    train_candidate,
)
from regimex.application.training_progress import record_training_progress
from regimex.benchmark_contracts import FinalEvaluationGrant
from regimex.benchmarks import DirectionSemantics
from regimex.contracts import MAX_INPUT_BYTES, StrictModel
from regimex.controlled_drift import drift_annotations, drift_export
from regimex.data_catalog import (
    ReferenceMember,
    ReferencePayload,
    ReferenceSet,
    SnapshotGrid,
    SnapshotMember,
    SourceSnapshot,
    TrainingCatalog,
    _load_partition,
    analysis_profile_hash,
    content_hash,
    create_reference_member,
    seal_dataset,
    seal_reference_set,
    validate_evaluation_inputs,
    validate_reference_membership,
)
from regimex.directions import DirectionAnnotations, exchange_policy, is_mixed_direction_policy
from regimex.exports import ExportV2, load_export_v2
from regimex.json_input import decode_json
from regimex.market_export import simulate_export
from regimex.market_identity import (
    DRIFT_SOURCE_ID,
    drift_seed_group,
    market_seed_group,
)
from regimex.market_sampling import sample_market
from regimex.model_registry import ArchitectureRegistry
from regimex.report_contracts import MAX_REPORT_BYTES
from regimex.segmentation import annotate
from regimex.service_contracts import ModelRecord
from regimex.storage import json_bytes, read_file

_SPEC = RootModel[AdminSpec]


def _parse[T: StrictModel](value: JsonValue, model: type[T]) -> T:
    return model.model_validate_json(json_bytes(value))


def _object(value: JsonValue) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ValueError("expected a computation input object")
    return value


def _items(value: JsonValue) -> list[JsonValue]:
    if not isinstance(value, list):
        raise ValueError("expected a computation input list")
    return value


def _path(root: Path, value: JsonValue) -> Path:
    return private_computation_file(root, value, directory="input")


def _export_reader(
    dataset: DatasetRecord, context: dict[str, JsonValue], root: Path
) -> Callable[[SnapshotMember], ExportV2]:
    # References can be generated one snapshot at a time even for the largest datasets.
    members = dict(zip(dataset.snapshot_ids, dataset.manifest.members, strict=True))
    files: dict[tuple[str, str], Path] = {}
    for raw in _items(context["snapshots"]):
        item = _object(raw)
        binding = _parse(item["binding"], CatalogBinding)
        member = members.get(binding.snapshot_id)
        if member is None or (binding.source_namespace, binding.split_group) != (
            member.source_namespace,
            member.split_group,
        ):
            raise ValueError("Materialized snapshot binding differs from its dataset member.")
        key = (member.source_namespace, member.snapshot_id)
        if key in files:
            raise ValueError("Duplicate materialized dataset snapshot.")
        files[key] = _path(root, item["path"])

    def read(member: SnapshotMember) -> ExportV2:
        path = files.get((member.source_namespace, member.snapshot_id))
        if path is None:
            raise ValueError("The materialized input is missing a dataset snapshot.")
        export = load_export_v2(path)
        if export.content_sha256 != member.export_sha256:
            raise ValueError("Materialized export differs from the sealed dataset member.")
        return export

    return read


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


def _generation(spec: GenerationSpec, root: Path, owner: str) -> dict[str, JsonValue]:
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
        detail: dict[str, JsonValue]
        if drift:
            export = drift_export(seed, spec.plan.step_count)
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
        (root / name).write_bytes(json_bytes(export.model_dump(mode="json")))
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


def _requested_model(
    spec: EvaluationSpec | PublicationSpec, context: dict[str, JsonValue]
) -> ModelRecord:
    model = _parse(context.get("model"), ModelRecord)
    if model.model_version_id != spec.model_version_id:
        raise ValueError("Materialized weights differ from the requested model version.")
    validate_registered_model(model)
    return model


def _selected_references(
    spec: TrainingSpec | EvaluationSpec, dataset: DatasetRecord, context: dict[str, JsonValue]
) -> dict[str, ReferenceSet]:
    expected = (
        {spec.labels_reference_set_id: "train", spec.validation_reference_set_id: "validation"}
        if isinstance(spec, TrainingSpec)
        else {spec.reference_set_id: spec.partition}
    )
    if isinstance(spec, TrainingSpec) and len(expected) != 2:
        raise ValueError("Training requires separate label and validation references.")
    selected: dict[str, ReferenceSet] = {}
    for raw in _items(context.get("reference_sets")):
        record = _parse(raw, ReferenceSetRecord)
        references = record.references
        identity = references.reference_set_id
        if (
            record.owner_id != dataset.owner_id
            or record.dataset_id != dataset.dataset_id
            or expected.get(identity) != references.partition
            or identity in selected
        ):
            raise ValueError("Materialized references differ from the requested dataset or split.")
        selected[identity] = references
    if selected.keys() != expected.keys():
        raise ValueError("Materialized input is missing a requested reference set.")
    return selected


def compute(payload: dict[str, JsonValue], root: Path) -> dict[str, JsonValue]:
    spec = _SPEC.model_validate_json(json_bytes(payload["spec"])).root
    owner = payload["owner_id"]
    if not isinstance(owner, str):
        raise ValueError("computation requires an owner identity")
    if isinstance(spec, GenerationSpec):
        return _generation(spec, root, owner)
    context = _object(payload["inputs"])
    if isinstance(spec, ReferenceGenerationSpec):
        dataset = _parse(context["dataset"], DatasetRecord)
        if dataset.owner_id != owner or dataset.dataset_id != spec.dataset_id:
            raise ValueError("Reference generation requires the selected dataset.")
        read_export = _export_reader(dataset, context, root)
        members = []
        documents: list[JsonValue] = []
        (root / "output").mkdir()
        for member in dataset.manifest.members:
            if member.partition != spec.partition:
                continue
            export = read_export(member)
            policy = spec.saved_policy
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
                dataset_sha256=dataset.manifest.content_sha256,
                partition=spec.partition,
                kind="automatic",
                policy=spec.saved_policy,
                semantics=DirectionSemantics(
                    profile_sha256=analysis_profile_hash(spec.analysis),
                    decoder_version=spec.analysis.decoder_version,
                ),
                analysis_profile=spec.analysis,
                members=tuple(members),
            )
        )
        return {"references": references.model_dump(mode="json"), "annotations": documents}
    if isinstance(spec, (TrainingSpec, EvaluationSpec)):
        dataset = _parse(context["dataset"], DatasetRecord)
        if dataset.owner_id != owner or dataset.dataset_id != spec.dataset_id:
            raise ValueError("The materialized dataset differs from the requested dataset.")
        read_export = _export_reader(dataset, context, root)

        def snapshot_reader(member: SnapshotMember) -> SourceSnapshot:
            return SourceSnapshot(
                source_namespace=member.source_namespace,
                split_group=member.split_group,
                export=read_export(member),
            )

        selected = _selected_references(spec, dataset, context)
        annotation_paths: dict[tuple[str, str], Path] = {}
        for raw in _items(context["annotations"]):
            item = _object(raw)
            namespace, snapshot_id = item["source_namespace"], item["snapshot_id"]
            if not isinstance(namespace, str) or not isinstance(snapshot_id, str):
                raise ValueError("annotation input requires namespace and snapshot identity")
            identity = (namespace, snapshot_id)
            if identity in annotation_paths:
                raise ValueError("Duplicate materialized annotation for a snapshot.")
            annotation_paths[identity] = _path(root, item["path"])

        def reference_reader(
            references: ReferenceSet, member: ReferenceMember
        ) -> DirectionAnnotations:
            path = annotation_paths.get((member.source_namespace, member.snapshot_id))
            if path is None:
                raise ValueError("The materialized input is missing reference annotations.")
            data = read_file(path, MAX_INPUT_BYTES)
            decode_json(data)
            return DirectionAnnotations.model_validate_json(data)

        if isinstance(spec, TrainingSpec):
            catalog = TrainingCatalog(
                dataset.manifest,
                selected[spec.labels_reference_set_id],
                selected[spec.validation_reference_set_id],
                snapshot_reader=snapshot_reader,
                reference_reader=reference_reader,
            )
            request = TrainingRequest(
                run_id=cast(str, payload["run_id"]),
                model_version_id=spec.model_version_id,
                architecture_id=spec.architecture_id,
                parameters=spec.parameters,
                policy=spec.policy,
                training_runtime=spec.training_runtime,
                verification_runtime=spec.inference_runtime,
                selection_protocol=spec.selection_protocol,
                analysis_profile_id=spec.analysis_profile_id,
                # The worker may have been upgraded since the API accepted this run.
                build_id=__version__,
            )
            with record_training_progress(root) as record:
                result = train_candidate(
                    catalog,
                    request,
                    root / "output/bundle",
                    registry=ArchitectureRegistry.discover(),
                    worker_id="administrative-child",
                    on_history=record,
                )
            return {"candidate": result.model_dump(mode="json"), "bundle_path": "output/bundle"}
        reference_set = selected[spec.reference_set_id]
        validate_reference_membership(dataset.manifest, reference_set)
        model = _requested_model(spec, context)
        if spec.partition == "test":
            grant = _parse(context["final_grant"], FinalEvaluationGrant)
            if (
                grant.owner_id,
                grant.benchmark_id,
                grant.dataset_id,
                grant.dataset_sha256,
                grant.reference_set_id,
                grant.reference_sha256,
                grant.model_version_id,
                grant.bundle_sha256,
                grant.inference_policy_sha256,
            ) != (
                owner,
                spec.benchmark_id,
                dataset.dataset_id,
                dataset.manifest.content_sha256,
                reference_set.reference_set_id,
                reference_set.content_sha256,
                model.model_version_id,
                model.bundle_sha256,
                model.inference_policy_sha256,
            ):
                raise ValueError("final evaluation differs from the frozen authorization grant")
        predictor, manifest = restore_predictor(
            root / "input/model",
            model,
            ArchitectureRegistry.discover(),
            worker_id="administrative-child",
        )
        validate_evaluation_inputs(manifest, dataset.manifest, reference_set)
        if predictor.analysis != reference_set.analysis_profile:
            raise ValueError("Restored predictor settings differ from the reference profile.")
        samples = _load_partition(
            dataset.manifest,
            reference_set,
            snapshot_reader=snapshot_reader,
            reference_reader=reference_reader,
        )
        descriptor = ArchitectureRegistry.discover().get(model.architecture_id)
        for sample in samples:
            descriptor.validate_observation_fields(sample.export.capabilities.observation_fields())
        inputs = observation_inputs(samples)
        evaluation_references = tuple(
            tuple(
                interval
                for interval in sample.annotations.intervals
                if interval.instrument_id == instrument.instrument_id
            )
            for sample in samples
            for instrument in sample.export.instruments
        )
        evaluator = SharedSelectionEvaluator(
            inputs,
            evaluation_references,
            predictor.analysis,
            reference_set.kind,
            mixed_interval_evaluator(samples, inputs) if spec.mixed_protocol else None,
        )
        metrics = evaluator.evaluate(
            predictor.predict(inputs, runtime=model.inference_runtime),
            bootstrap_repetitions=1000,
            include_validation_diagnostics=spec.partition == "validation",
            equal_source_primary=(
                manifest.training.mixed_validation is not None
                or spec.imported_selection_protocol is not None
            ),
        )
        metrics.update(
            {
                "scope": "fixed_model_validation"
                if spec.partition == "validation"
                else "controlled_final_benchmark",
                "benchmark_id": spec.benchmark_id,
                "model_version_id": model.model_version_id,
                "bundle_sha256": model.bundle_sha256,
                "dataset_sha256": dataset.manifest.content_sha256,
                "reference_sha256": reference_set.content_sha256,
                "reference_policy": reference_set.policy,
                "training_reference_kind": manifest.training.labels.kind,
                "training_reference_policy": manifest.training.labels.policy,
                "training_reference_sha256": manifest.training.labels.content_sha256,
                "validation_selection_reference_sha256": (
                    manifest.training.validation_references.content_sha256
                ),
                "analysis_profile_sha256": manifest.analysis_profile_sha256,
                "decoder_version": manifest.decoder_version,
                "inference_runtime": model.inference_runtime.model_dump(mode="json"),
                "quality_status": "validation_only",
                "independent": reference_set.independent,
                "blind_review": reference_set.blind_review,
            }
        )
        (root / "output").mkdir()
        encoded = json_bytes(metrics)
        if len(encoded) > MAX_REPORT_BYTES and "validation_examples" in metrics:
            # Reserve the report's size budget for the complete scientific evidence.
            del metrics["validation_examples"]
            encoded = json_bytes(metrics)
        (root / "output/evaluation.json").write_bytes(encoded)
        return {
            "report_sha256": hashlib.sha256(encoded).hexdigest(),
            "report_path": "output/evaluation.json",
        }
    model = _requested_model(spec, context)
    restore_predictor(
        root / "input/model",
        model,
        ArchitectureRegistry.discover(),
        worker_id="administrative-child",
    )
    return {"verified": True}
