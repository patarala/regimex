"""Dispatch administrative computations in a bounded child without service credentials."""

import hashlib
import sys
from pathlib import Path

from pydantic import JsonValue, RootModel

from regimex import __version__
from regimex.admin_contracts import (
    AdminSpec,
    EvaluationSpec,
    GenerationSpec,
    PublicationSpec,
    ReferenceGenerationSpec,
    TrainingSpec,
)
from regimex.application.admin_inputs import (
    DatasetFiles,
    EvaluationFiles,
    PublicationFiles,
    SnapshotReader,
    SupervisedFiles,
)
from regimex.application.model_storage import validate_registered_model
from regimex.data_catalog import (
    TrainingCatalog,
    validate_evaluation_inputs,
)
from regimex.exports import SnapshotValidation
from regimex.model_registry import ArchitectureRegistry
from regimex.report_contracts import MAX_REPORT_BYTES
from regimex.score_contracts import EVALUATION_REPETITIONS
from regimex.service_contracts import ModelRecord
from regimex.storage import json_bytes

_SPEC = RootModel[AdminSpec]


def _requested_model(spec: EvaluationSpec | PublicationSpec, model: ModelRecord) -> ModelRecord:
    if model.model_version_id != spec.model_version_id:
        raise ValueError("Materialized weights differ from the requested model version.")
    validate_registered_model(model)
    return model


def _train(
    spec: TrainingSpec,
    run_id: str,
    files: SupervisedFiles,
    snapshots: SnapshotReader,
    root: Path,
    recovery_bytes: int,
) -> dict[str, JsonValue]:
    import platform
    from importlib.metadata import version

    from regimex.application.training import TrainingRequest, train_candidate
    from regimex.application.training_checkpoint import CheckpointFiles
    from regimex.application.training_progress import record_training_progress
    from regimex.storage import content_hash

    selected = files.selected_references(spec)
    catalog = TrainingCatalog(
        files.dataset.manifest,
        selected[spec.labels_reference_set_id],
        selected[spec.validation_reference_set_id],
        snapshot_reader=snapshots.snapshot,
        reference_reader=files.reference_reader(root),
    )
    request = TrainingRequest(
        run_id=run_id,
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
    registry = ArchitectureRegistry.discover()
    recovery = None
    descriptor = registry.get(request.architecture_id)
    if descriptor.trains_by_epoch and recovery_bytes > 0:
        binding = content_hash(
            {
                "request": request.model_dump(mode="json"),
                "implementation": descriptor.implementation_version,
                "dataset": catalog.dataset.content_sha256,
                "labels": catalog.labels.content_sha256,
                "validation": catalog.validation_references.content_sha256,
                "machine": platform.machine(),
                "python": platform.python_version(),
                "sklearn": version("scikit-learn")
                if request.architecture_id == "routed-experts"
                else None,
            }
        )
        recovery = CheckpointFiles(root, binding, max_bytes=recovery_bytes)
    with record_training_progress(root) as record:
        result = train_candidate(
            catalog,
            request,
            root / "output/bundle",
            registry=registry,
            worker_id="administrative-child",
            on_history=record,
            recovery=recovery,
        )
    # One isolated process per worker attempt. This high-water mark includes
    # data preparation, fitting and bundle verification, including native allocations.
    if sys.platform == "linux":
        import resource

        peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if peak_kib > 0:
            result = result.model_copy(
                update={
                    "fit_statistics": result.fit_statistics.model_copy(
                        update={"peak_rss_bytes": peak_kib * 1024}
                    )
                }
            )
    return {"candidate": result.model_dump(mode="json"), "bundle_path": "output/bundle"}


def _evaluate(
    spec: EvaluationSpec, files: EvaluationFiles, snapshots: SnapshotReader, root: Path
) -> dict[str, JsonValue]:
    from regimex.application.analysis_computation import restore_predictor
    from regimex.application.training import (
        SharedSelectionEvaluator,
        mixed_interval_evaluator,
        observation_inputs,
        reference_intervals,
    )

    dataset = files.dataset
    partition = files.checked_partition(spec)
    reference_set = partition.references
    model = _requested_model(spec, files.model)
    reference_reader = files.reference_reader(root)
    registry = ArchitectureRegistry.discover()
    predictor, manifest = restore_predictor(
        root / "input/model",
        model,
        registry,
        worker_id="administrative-child",
    )
    validate_evaluation_inputs(manifest, dataset.manifest, reference_set)
    if predictor.analysis != reference_set.analysis_profile:
        raise ValueError("Restored predictor settings differ from the reference profile.")
    checks = SnapshotValidation()
    samples = partition.load(
        snapshot_reader=snapshots.snapshot,
        reference_reader=reference_reader,
        checks=checks,
    )
    descriptor = registry.get(model.architecture_id)
    for sample in samples:
        descriptor.validate_observation_fields(sample.export.capabilities.observation_fields())
    inputs = observation_inputs(samples, validation=checks)
    evaluator = SharedSelectionEvaluator(
        inputs,
        reference_intervals(samples),
        predictor.analysis,
        reference_set.kind,
        mixed_interval_evaluator(samples, inputs) if spec.mixed_protocol else None,
    )
    metrics = evaluator.evaluate(
        predictor.predict(inputs, runtime=model.inference_runtime),
        bootstrap_repetitions=EVALUATION_REPETITIONS,
        include_validation_diagnostics=spec.partition == "validation",
        review_samples=samples if spec.partition == "validation" else None,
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
    examples = metrics.get("validation_examples")
    if len(encoded) > MAX_REPORT_BYTES and isinstance(examples, dict) and "review" in examples:
        del examples["review"]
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


def compute(payload: dict[str, JsonValue], root: Path) -> dict[str, JsonValue]:
    spec = _SPEC.model_validate_json(json_bytes(payload.get("spec"))).root
    owner = payload.get("owner_id")
    if not isinstance(owner, str) or not owner:
        raise ValueError("Computation requires an owner identity.")
    if isinstance(spec, GenerationSpec):
        from regimex.application.dataset_generation import generate_dataset

        return generate_dataset(spec, root, owner)

    context = json_bytes(payload.get("inputs"))
    if isinstance(spec, ReferenceGenerationSpec):
        from regimex.application.dataset_generation import generate_references

        files = DatasetFiles.model_validate_json(context)
        snapshots = files.snapshot_reader(root, owner, spec)
        return generate_references(spec, files.dataset.manifest, snapshots, root)
    if isinstance(spec, TrainingSpec):
        run_id = payload.get("run_id")
        if not isinstance(run_id, str):
            raise ValueError("Training requires a run identity.")
        training = SupervisedFiles.model_validate_json(context)
        recovery_bytes = payload.get("recovery_bytes", 0)
        if type(recovery_bytes) is not int or recovery_bytes < 0:
            raise ValueError("Invalid training recovery budget.")
        return _train(
            spec,
            run_id,
            training,
            training.snapshot_reader(root, owner, spec),
            root,
            recovery_bytes,
        )
    if isinstance(spec, EvaluationSpec):
        evaluation = EvaluationFiles.model_validate_json(context)
        return _evaluate(spec, evaluation, evaluation.snapshot_reader(root, owner, spec), root)

    from regimex.application.analysis_computation import restore_predictor

    publication = PublicationFiles.model_validate_json(context)
    model = _requested_model(spec, publication.model)
    restore_predictor(
        root / "input/model",
        model,
        ArchitectureRegistry.discover(),
        worker_id="administrative-child",
    )
    return {"verified": True}
