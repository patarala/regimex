"""Persistent administrative workflows with real isolated scientific children."""

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import Popen
from threading import Event
from typing import Any, cast
from unittest.mock import DEFAULT, MagicMock, patch
from uuid import UUID

import pytest
from support.postgres import Postgres

pytest.importorskip("numpy")
pytest.importorskip("sklearn")
psycopg = pytest.importorskip("psycopg")
pytest.importorskip("procrastinate")
pytest.importorskip("alembic")

from support.admin_service import make_admin
from test_application_training import source

from regimex import __version__
from regimex.admin_contracts import (
    AdminKind,
    AdminRunRecord,
    DatasetRecord,
    DatasetSelection,
    DatasetSpec,
    EvaluationSpec,
    GenerationSpec,
    HumanAnnotation,
    PublicationSpec,
    RawGenerationPlan,
    ReferenceGenerationSpec,
    ReferenceImportSpec,
    ReferenceSetRecord,
    TrainingSpec,
    admin_request_hash,
)
from regimex.application.admin_service import AdminService
from regimex.application.benchmark_service import BenchmarkService
from regimex.application.model_storage import materialize_bundle
from regimex.computation_worker import supervise_child
from regimex.data_catalog import Partition, ReferencePayload, seal_reference_set
from regimex.directions import (
    DEFAULT_ANALYSIS_PROFILE,
    AnalysisConfig,
    Direction,
    DirectionAnnotations,
    DirectionInterval,
    summarize_interval,
)
from regimex.exports import ExportV2
from regimex.external_evaluations import ExternalEvaluation
from regimex.infrastructure.object_store import ObjectCapacityError, ObjectInfo
from regimex.infrastructure.resource_lifecycle import owner_payload_lock
from regimex.market import VIRTUAL_BASE_ASSETS
from regimex.model_registry import (
    InferenceRuntime,
    TrainingPolicy,
    TrainingRuntime,
)
from regimex.operations import OperationFailure
from regimex.service_contracts import (
    CapacityExceeded,
    Forbidden,
    NotFound,
    Principal,
    ServiceError,
    SnapshotRecord,
)


def benchmarks(admin: AdminService) -> BenchmarkService:
    base = admin.analysis_service
    return BenchmarkService(base.repository, admin.repository, base.store, base.work_root)


@pytest.fixture
def admin(tmp_path: Path, postgres: Postgres) -> Iterator[tuple[AdminService, Principal]]:
    with postgres.database("regimex_admin_workflow_") as repository:
        token = repository.create_token("fixture-administrator", "admin")
        with repository.queue_app.open():
            yield make_admin(repository, tmp_path), repository.authenticate(token)


def completed(admin: AdminService, run_id: UUID) -> None:
    result = admin.run_admin(run_id)
    assert result is not None
    assert result.operation.state == "succeeded", result.operation.model_dump_json()


def imported_dataset(
    admin: AdminService,
    principal: Principal,
    *,
    dataset_id: str = "fixture-dataset",
    indices: tuple[int, ...] = (0, 1, 2),
) -> DatasetRecord:
    partitions: list[Partition] = ["train" for _ in indices[:-2]]
    partitions.extend(("validation", "test"))
    snapshots = [
        admin.analysis_service.create_snapshot(principal, source(index).export) for index in indices
    ]
    return admin.create_dataset(
        principal,
        DatasetSpec(
            dataset_id=dataset_id,
            members=tuple(
                DatasetSelection(snapshot_id=snapshot.snapshot_id, partition=partition)
                for snapshot, partition in zip(snapshots, partitions, strict=True)
            ),
        ),
    )


def human_directions(export: ExportV2) -> DirectionAnnotations:
    return DirectionAnnotations(
        experiment_id=export.source.snapshot_id,
        policy="human-directions/1.0",
        policy_config=AnalysisConfig().model_dump(mode="json"),
        reference_kind="human",
        reviewer="independent-fixture-reviewer",
        intervals=tuple(
            DirectionInterval(
                instrument_id="A/Q",
                start=start,
                stop=stop,
                direction=direction,
                status="observed",
                statistics=summarize_interval(export.observations, start, stop),
            )
            for start, stop, direction in (
                (0, 64, Direction.GROWTH),
                (64, 128, Direction.DECLINE),
                (128, 192, Direction.SIDEWAYS),
            )
        ),
    )


def test_oversized_human_annotation_rejects_the_partition_before_upload(
    admin: tuple[AdminService, Principal], monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.application import admin_service
    from regimex.storage import json_bytes

    service, owner = admin
    dataset = imported_dataset(service, owner, indices=(0, 1, 2, 3))
    first, second = dataset.snapshot_ids[:2]
    annotations = human_directions(service.analysis_service.read_snapshot(owner, first))
    export = service.analysis_service.read_snapshot(owner, second)
    larger = human_directions(export).model_copy(update={"experiment_id": export.content_sha256})
    limit = len(json_bytes(annotations.model_dump(mode="json")))
    assert len(json_bytes(larger.model_dump(mode="json"))) > limit
    spec = ReferenceImportSpec(
        dataset_id=dataset.dataset_id,
        reference_set_id="oversized-human-labels",
        partition="train",
        reviewer="independent-fixture-reviewer",
        blind_review=True,
        independent=True,
        annotations=(
            HumanAnnotation(snapshot_id=first, annotation=annotations),
            HumanAnnotation(snapshot_id=second, annotation=larger),
        ),
    )
    before = service.analysis_service.store.inventory()
    monkeypatch.setattr(admin_service, "MAX_INPUT_BYTES", limit)
    with pytest.raises(CapacityExceeded):
        service.import_references(owner, spec)
    assert service.analysis_service.store.inventory() == before


def prepared_references(
    admin: AdminService, principal: Principal
) -> tuple[DatasetRecord, ReferenceSetRecord]:
    dataset = imported_dataset(admin, principal)
    generation = admin.generate_references(
        principal,
        ReferenceGenerationSpec(
            dataset_id=dataset.dataset_id, reference_set_id="fixture-labels", partition="train"
        ),
        idempotency_key="labels",
    )
    completed(admin, generation.run_id)
    export = admin.analysis_service.read_snapshot(principal, dataset.snapshot_ids[1])
    annotations = human_directions(export)
    validation = admin.import_references(
        principal,
        ReferenceImportSpec(
            dataset_id=dataset.dataset_id,
            reference_set_id="fixture-validation",
            partition="validation",
            reviewer="independent-fixture-reviewer",
            blind_review=True,
            independent=True,
            annotations=(
                HumanAnnotation(snapshot_id=dataset.snapshot_ids[1], annotation=annotations),
            ),
        ),
    )
    final_dataset = imported_dataset(
        admin, principal, dataset_id="separate-final-fixture", indices=(20, 21, 22)
    )
    final_references = admin.generate_references(
        principal,
        ReferenceGenerationSpec(
            dataset_id=final_dataset.dataset_id,
            reference_set_id="separate-final-references",
            partition="test",
        ),
        idempotency_key="separate-final-references",
    )
    completed(admin, final_references.run_id)
    benchmark = benchmarks(admin)
    benchmark.register_dataset_history(principal, dataset.dataset_id)
    namespaces = tuple(
        sorted(
            {
                member.source_namespace
                for member in (*dataset.manifest.members, *final_dataset.manifest.members)
            }
        )
    )
    benchmark.attest(
        principal,
        namespaces,
        "Complete isolated temporary database fixtures; no independent scientific quality claim.",
    )
    benchmark.reserve(
        principal, "fixture-final-benchmark", final_dataset.dataset_id, "separate-final-references"
    )
    benchmark.start_selection(principal, "fixture-final-benchmark")
    return dataset, validation


def test_training_rejects_a_valid_fit_for_different_parameters_before_upload(
    admin: tuple[AdminService, Principal],
) -> None:
    from regimex.application.admin_computation import compute

    service, owner = admin
    dataset, validation = prepared_references(service, owner)
    spec = TrainingSpec(
        dataset_id=dataset.dataset_id,
        labels_reference_set_id="fixture-labels",
        validation_reference_set_id=validation.references.reference_set_id,
        model_version_id="different-settings",
        architecture_id="baseline",
        parameters={"context_sizes": [32]},
        policy=TrainingPolicy(optimizer="lbfgs", seeds=(11,)),
        training_runtime=TrainingRuntime(threads=1, time_budget_seconds=120),
        inference_runtime=InferenceRuntime(threads=1),
        analysis_profile_id=DEFAULT_ANALYSIS_PROFILE,
        build_id="fixture",
        benchmark_selection_id="fixture-final-benchmark",
    )
    run = service.submit_training(owner, spec, idempotency_key="different-settings")
    original_objects = service.analysis_service.store.inventory()
    returned = False

    def incorrect_child(payload: dict[str, Any], root: Path, **options: object) -> dict[str, Any]:
        nonlocal returned
        # Train and verify a complete bundle on the right data with the wrong context.
        changed = {**payload["spec"], "parameters": {"context_sizes": [4]}}
        result = compute({**payload, "spec": changed}, root)
        returned = True
        return result

    with patch("regimex.application.admin_worker.supervise_child", side_effect=incorrect_child):
        finished = service.run_admin(run.run_id)
    assert returned
    assert finished is not None and finished.operation.state == "failed"
    failure = finished.operation.failure
    assert failure is not None and failure.code == "invalid_data" and not failure.retryable
    with pytest.raises(NotFound):
        service.analysis_service.repository.get_model(spec.model_version_id)
    assert service.analysis_service.store.inventory() == original_objects


def test_training_retries_on_another_worker_after_an_epoch(
    admin: tuple[AdminService, Principal], tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    from regimex.application.admin_computation import compute
    from regimex.application.training_checkpoint import CheckpointFiles

    service, owner = admin

    def local_child(payload: dict[str, Any], root: Path, **options: object) -> dict[str, Any]:
        return compute(payload, root)

    save = CheckpointFiles.save

    def interrupt(files: CheckpointFiles, data: bytes) -> None:
        save(files, data)
        raise OSError("Temporary worker loss")

    with patch("regimex.application.admin_worker.supervise_child", side_effect=local_child):
        dataset, references = prepared_references(service, owner)
        run = service.submit_training(
            owner,
            TrainingSpec(
                dataset_id=dataset.dataset_id,
                labels_reference_set_id="fixture-labels",
                validation_reference_set_id=references.references.reference_set_id,
                model_version_id="retry-candidate",
                architecture_id="tcn",
                parameters={"channels": 4, "dilations": [1, 2]},
                policy=TrainingPolicy(optimizer="adamw", epochs=3, seeds=(23,)),
                training_runtime=TrainingRuntime(threads=1, time_budget_seconds=120),
                inference_runtime=InferenceRuntime(threads=1),
                analysis_profile_id=DEFAULT_ANALYSIS_PROFILE,
                build_id="recovery-fixture",
                benchmark_selection_id="fixture-final-benchmark",
            ),
            idempotency_key="interrupt",
        )
        with patch.object(CheckpointFiles, "save", interrupt):
            first = service.run_admin(run.run_id)
        assert first is not None and first.operation.state == "queued"
    assert not list(service.analysis_service.work_root.glob("admin-*"))
    # The second attempt runs in an isolated compute process, with only the
    # database and immutable input store shared across the worker restart.
    other = make_admin(service.repository.database, tmp_path)
    completed(other, run.run_id)
    result = other.get_run(owner, run.run_id)
    assert result.operation.attempt == 2 and result.output
    stats = result.output["fit_statistics"]
    assert isinstance(stats, dict) and stats["restored_steps"] == 1
    history = other.training_metrics(owner, run.run_id).history
    assert isinstance(history, dict)
    assert isinstance(history["epochs"], list) and len(history["epochs"]) == 3
    with other.repository.database.connection() as connection:
        assert connection.execute(
            "SELECT count(*) FROM regimex_training_checkpoints"
        ).fetchone() == (0,)


@pytest.mark.parametrize("architecture", ["baseline", "tcn"])
@patch("regimex.application.admin_worker.supervise_child", wraps=supervise_child)
def test_generic_candidate_evaluate_publish_and_saved_analysis(
    child: MagicMock,
    admin: tuple[AdminService, Principal],
    architecture: str,
    tmp_path: Path,
) -> None:
    service, principal = admin
    dataset, validation = prepared_references(service, principal)
    inference_threads = 2 if architecture == "tcn" else 1
    training = service.submit_training(
        principal,
        TrainingSpec(
            dataset_id=dataset.dataset_id,
            labels_reference_set_id="fixture-labels",
            validation_reference_set_id=validation.references.reference_set_id,
            model_version_id=f"fixture-trained-{architecture}",
            architecture_id=architecture,
            parameters={"regularization": [1.0], "context_sizes": [32, 128]}
            if architecture == "baseline"
            else {
                "channels": 4,
                "dilations": [1, 2],
                "dropout": 0.0,
                "smoothing": 0.0,
                "interval_weight_power": 0.0,
            },
            policy=TrainingPolicy(optimizer="lbfgs", seeds=(11,))
            if architecture == "baseline"
            else TrainingPolicy(
                optimizer="adamw",
                seeds=(11,),
                epochs=1,
                batch_size=1,
                patience=1,
                validation_interval=1,
            ),
            training_runtime=TrainingRuntime(threads=1, time_budget_seconds=120),
            inference_runtime=InferenceRuntime(threads=inference_threads),
            analysis_profile_id=DEFAULT_ANALYSIS_PROFILE,
            build_id="behavior-fixture",
            benchmark_selection_id="fixture-final-benchmark",
        ),
        idempotency_key="training",
    )
    completed(service, training.run_id)
    assert service.analysis_service.repository.get_active_model() is None
    candidate = service.analysis_service.repository.get_model(f"fixture-trained-{architecture}")
    assert candidate.quality_status == "validation_only"
    native_run = service.get_run(principal, training.run_id)
    external_score = ExternalEvaluation(
        kind="native_final",
        bundle_sha256=candidate.bundle_sha256,
        report_sha256="a" * 64,
        protocol_sha256="b" * 64,
        freeze_sha256="c" * 64,
        candidate="fixture",
        sample_count=3,
        interval_macro_f1=0.5,
        passed=False,
    )
    bundle = tmp_path / "exported-candidate"
    materialize_bundle(service.analysis_service.store, candidate, bundle)
    assert json.loads((bundle / "manifest.json").read_bytes())["build_id"] == __version__
    reimported = service.analysis_service.register_bundle(
        principal,
        bundle,
        manifest_sha256=candidate.bundle_sha256,
        inference_runtime=candidate.inference_runtime,
        record_training=True,
        external_evaluations=(external_score,),
    )
    assert reimported == candidate
    (original,) = service.list_runs(principal, kind="training")
    assert original == native_run.model_copy(update={"external_evaluations": (external_score,)})
    from regimex.api_runs import admin_run_view

    native_view = admin_run_view(original)
    assert native_view.external_evaluations == (external_score,)
    assert native_view.training == training.spec and isinstance(native_view.training, TrainingSpec)
    request = EvaluationSpec(
        model_version_id=candidate.model_version_id,
        dataset_id=dataset.dataset_id,
        reference_set_id=validation.references.reference_set_id,
    )
    store = service.analysis_service.store
    with patch.object(store, "materialize", wraps=store.materialize) as reads:
        evaluation = service.submit_evaluation(principal, request, idempotency_key="evaluation")
        replay = service.submit_evaluation(principal, request, idempotency_key="evaluation")
        assert replay.run_id == evaluation.run_id
        assert [call.args[0] for call in reads.call_args_list] == [candidate.manifest.key]
    completed(service, evaluation.run_id)
    metric = service.get_evaluation(principal, evaluation.run_id)
    assert metric.bundle_sha256 == candidate.bundle_sha256
    assert metric.dataset_sha256 == dataset.manifest.content_sha256
    assert metric.metrics["reference_kind"] == validation.references.kind
    assert "validation_examples" not in metric.metrics
    private_report = service.read_evaluation_report(principal, evaluation.run_id)
    assert isinstance(private_report["validation_examples"], dict)
    review = private_report["validation_examples"]["review"]
    assert isinstance(review, dict)
    assert review["total_series"] == 1
    assert isinstance(review["series"], list) and len(review["series"]) == 1
    assert isinstance(review["calibration"], dict) and review["calibration"]["step_count"] == 192
    assert private_report["bundle_sha256"] == candidate.bundle_sha256
    assert metric.metrics["independent"] == validation.references.independent
    assert metric.metrics["blind_review"] == validation.references.blind_review
    confidence = metric.metrics["confidence_intervals"]
    assert isinstance(confidence, dict)
    assert confidence["repetitions"] == 1000
    assert confidence["experiment_count"] == 1
    assert "boundary_f1_percentile_interval" in confidence
    assert (
        metric.metrics["analysis_profile_sha256"] == validation.references.semantics.profile_sha256
    )
    assert metric.metrics["reference_policy"] == validation.references.policy
    unsupported = validation.references.model_dump(mode="json", exclude={"content_sha256"})
    unsupported["reference_set_id"] = "unsupported-decoder-fixture"
    unsupported["semantics"]["decoder_version"] = "unsupported-decoder/1.0"
    incompatible = seal_reference_set(ReferencePayload.model_validate_json(json.dumps(unsupported)))
    service.repository.add_reference_set(
        principal, validation.model_copy(update={"references": incompatible})
    )
    invalid = EvaluationSpec(
        model_version_id=candidate.model_version_id,
        dataset_id=dataset.dataset_id,
        reference_set_id=incompatible.reference_set_id,
    )
    with pytest.raises(ServiceError, match="analysis profile") as error:
        service.submit_evaluation(
            principal, invalid, idempotency_key="unsupported-decoder-evaluation"
        )
    assert error.value.status_code == 422
    assert [r.run_id for r in service.list_runs(principal, kind="evaluation")] == [
        evaluation.run_id
    ]
    # Older listeners could queue the same mismatch. A worker must still reject it.
    rejected_evaluation = service.repository.submit(
        principal,
        invalid,
        idempotency_key="legacy-decoder-evaluation",
    )
    rejected = service.run_admin(rejected_evaluation.run_id)
    assert rejected is not None and rejected.operation.state == "failed"
    with pytest.raises(NotFound):
        service.get_evaluation(principal, rejected_evaluation.run_id)
    publication = service.submit_publication(
        principal,
        PublicationSpec(
            model_version_id=candidate.model_version_id, evaluation_run_id=evaluation.run_id
        ),
        idempotency_key="publication",
    )
    completed(service, publication.run_id)
    assert service.analysis_service.repository.get_active_model() == candidate
    assert service.get_metrics(principal)["evaluation_run_id"] == str(evaluation.run_id)
    analysis = service.analysis_service.submit_analysis(
        principal, dataset.snapshot_ids[1], idempotency_key="prediction"
    )
    result = service.analysis_service.run_analysis(analysis.analysis_id)
    assert result is not None and result.state == "succeeded"
    downloaded = service.get_reference_annotations(
        principal, validation.references.reference_set_id
    )
    assert downloaded[0].reference_kind == "human"
    assert downloaded[0].reviewer == "independent-fixture-reviewer"
    assert validation.references.independent
    benchmark = benchmarks(service)
    with pytest.raises(Forbidden):
        service.submit_final_evaluation(
            principal,
            "fixture-final-benchmark",
            candidate.model_version_id,
            idempotency_key="premature-final",
        )
    benchmark.freeze(principal, "fixture-final-benchmark", candidate.model_version_id)
    benchmark.open(principal, "fixture-final-benchmark")
    final = service.submit_final_evaluation(
        principal,
        "fixture-final-benchmark",
        candidate.model_version_id,
        idempotency_key="final-evaluation",
    )
    completed(service, final.run_id)
    final_report = service.read_evaluation_report(principal, final.run_id)
    assert final_report["scope"] == "controlled_final_benchmark"
    assert isinstance(training.spec, TrainingSpec)
    saved_validation = service.repository.saved_validation_identity(principal, training.spec)
    assert saved_validation is not None and saved_validation[0] == evaluation.run_id
    assert "validation_examples" not in final_report
    assert final_report["quality_status"] == "validation_only"
    assert final_report["reference_kind"] == "automatic"
    assert final_report["independent"] is False
    limits_by_run = {call.args[0]["run_id"]: call.kwargs["limits"] for call in child.call_args_list}
    for run in (training, evaluation, publication, final):
        assert limits_by_run[str(run.run_id)].threads == inference_threads
    assert limits_by_run[str(training.run_id)].initial_threads == 1


def test_evaluation_checks_child_provenance_before_upload(
    admin: tuple[AdminService, Principal], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_baseline_backend import fit, provenance

    from regimex.application import admin_computation, admin_worker
    from regimex.storage import digest, write_json

    service, principal = admin
    dataset = imported_dataset(service, principal)
    spec = ReferenceGenerationSpec(
        dataset_id=dataset.dataset_id, reference_set_id="fixture-validation", partition="validation"
    )
    references = service.generate_references(principal, spec, idempotency_key="labels")
    completed(service, references.run_id)
    backend, result, _ = fit(analysis=spec.analysis)
    origin = provenance(result)
    # An imported fit can have distinct training and validation populations.
    training = origin.training.model_copy(
        update={"validation_dataset_sha256": dataset.manifest.content_sha256}
    )
    root = tmp_path / "import-bundle"
    checksum = backend.write_bundle(
        result,
        root,
        provenance=origin.model_copy(update={"training": training}),
        analysis=spec.analysis,
    )
    model = service.analysis_service.register_bundle(
        principal, root, manifest_sha256=checksum, inference_runtime=InferenceRuntime(threads=1)
    )
    request = EvaluationSpec(
        model_version_id=model.model_version_id,
        dataset_id=dataset.dataset_id,
        reference_set_id=spec.reference_set_id,
    )
    original_objects = service.analysis_service.store.inventory()
    substitutions = {
        "point_macro_f1": 0.123456,
        "typed_boundary_f1": 0.123456,
        "classified_step_count": 0,
        "strict_segment_f1": 0.123456,
        "observed_coverage": 1,
        "missing_strict_scores": None,
        "missing_agreement": None,
        "missing_confusion": None,
        "seed": 19,
        "repetitions": 83,
        "reference_kind": "human",
        "independent": True,
        "blind_review": 0,
        "training_reference_sha256": "9" * 64,
        "validation_selection_reference_sha256": "8" * 64,
        "quality_status": "independent",
        "primary_metric": "equal_source_macro_f1",
        "observed_step_count": 1,
        "experiment_id": "unrelated-experiment",
        "reference_source": "known_direction",
        "reference_grid_sha256": "7" * 64,
        "reference_support": 2,
        "segment_macro_f1": 0.123456,
        "summary_f1": 0.123456,
        "experiment_f1": 0.123456,
        "missing_class_scores": None,
    }
    returned: set[str] = set()
    original: bytes | None = None

    def incorrect_child(payload: dict[str, Any], root: Path, **kwargs: object) -> dict[str, Any]:
        nonlocal original
        # All mutations start from the same real evaluation. Decode a fresh copy for
        # each one so a previous rejection cannot conceal a missing parent check.
        path = root / "output/evaluation.json"
        if original is None:
            files = admin_computation.compute(payload, root)
            assert files["report_path"] == "output/evaluation.json"
            original = path.read_bytes()
        else:
            path.parent.mkdir()
        report = json.loads(original)
        if field in {"experiment_id", "reference_source", "reference_grid_sha256"}:
            report["experiment_statistics"][0][field] = substitutions[field]
        elif field == "summary_f1":
            report["segment_metrics"]["macro_f1"] = substitutions[field]
        elif field == "experiment_f1":
            report["experiment_statistics"][0]["segment_macro_f1"] = substitutions[field]
        elif field == "typed_boundary_f1":
            report["typed_boundary_metrics"]["f1"] = substitutions[field]
        elif field == "observed_coverage":
            report["coverage"]["observed_step_count"] = substitutions[field]
        elif field == "strict_segment_f1":
            report["strict_segment_metrics"]["macro_f1"] = substitutions[field]
        elif field == "missing_strict_scores":
            del report["strict_segment_metrics"]
        elif field == "missing_agreement":
            del report["interval_agreement"]
        elif field == "missing_confusion":
            del report["point_metrics"]["confusion_matrix"]
            del report["point_metrics"]["abstentions_by_class"]
        elif field in {"seed", "repetitions"}:
            report["confidence_intervals"][field] = substitutions[field]
        elif field == "missing_class_scores":
            del report["segment_metrics"]["per_class"]
        elif field == "reference_support":
            # Keep class totals and F1 consistent so only the sealed references
            # can expose the invented intervals.
            counts = report["experiment_statistics"][0]["segment_counts"]
            for row in counts:
                row[:] = [count * substitutions[field] for count in row]
            for scores in report["segment_metrics"]["per_class"].values():
                for key in ("support", "predicted", "matched"):
                    scores[key] *= substitutions[field]
        else:
            report[field] = substitutions[field]
        write_json(path, report)
        returned.add(field)
        return {"report_path": "output/evaluation.json", "report_sha256": digest(path)}

    with monkeypatch.context() as patch:
        patch.setattr(admin_worker, "supervise_child", incorrect_child)
        for field in substitutions:
            run = service.submit_evaluation(principal, request, idempotency_key=field)
            finished = service.run_admin(run.run_id)
            assert field in returned
            assert finished is not None and finished.operation.state == "failed", field
            failure = finished.operation.failure
            assert failure is not None and failure.code == "invalid_data" and not failure.retryable
            with pytest.raises(NotFound):
                service.get_evaluation(principal, run.run_id)
            assert service.analysis_service.store.inventory() == original_objects

    valid = service.submit_evaluation(principal, request, idempotency_key="unchanged")
    completed(service, valid.run_id)


def test_oversized_snapshot_rejects_the_batch_before_reserving_storage(
    admin: tuple[AdminService, Principal], monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.application import admin_computation, admin_worker

    service, principal = admin
    store = service.analysis_service.store
    spec = GenerationSpec(
        dataset_id="size-limited",
        plan=RawGenerationPlan(seed=123456, experiment_count=3, step_count=64),
    )
    run = service.submit_generation(principal, spec, idempotency_key="size-limited")

    def run_child(payload: dict[str, Any], root: Path, **kwargs: object) -> dict[str, Any]:
        files = admin_computation.compute(payload, root)
        snapshots = cast(list[dict[str, str]], files["snapshots"])
        first, second, _ = [(root / item["path"]).stat().st_size for item in snapshots]
        receipt = (root / str(files["provenance_path"])).stat().st_size
        assert max(first, receipt) < second
        monkeypatch.setattr(store, "max_object_bytes", second - 1)
        return files

    monkeypatch.setattr(admin_worker, "supervise_child", run_child)
    result = service.run_admin(run.run_id)
    assert result is not None and result.operation.state == "failed"
    failure = result.operation.failure
    assert failure is not None and failure.code == "capacity_limit"
    assert store.inventory() == ()
    assert service.analysis_service.storage_usage(principal).reserved_bytes == 0


@pytest.mark.parametrize("quota", [1, 32 * 1024], ids=["first_snapshot", "later_snapshot"])
def test_generation_cannot_bypass_snapshot_storage_admission(
    admin: tuple[AdminService, Principal],
    quota: int,
) -> None:
    from regimex.infrastructure.storage_quotas import StorageQuotaRepository

    service, principal = admin
    service.analysis_service.storage_quotas = StorageQuotaRepository(
        service.analysis_service.repository,
        max_owner_storage_bytes=quota,
        max_integration_storage_bytes=quota,
    )
    run = service.submit_generation(
        principal,
        GenerationSpec(
            dataset_id="quota-generation",
            plan=RawGenerationPlan(seed=123456, experiment_count=3, step_count=64),
        ),
        idempotency_key="quota-generation",
    )
    result = service.run_admin(run.run_id)
    assert result is not None and result.operation.state == "failed"
    failure = result.operation.failure
    assert failure is not None and failure.code == "capacity_limit"
    assert not failure.retryable
    with pytest.raises(NotFound):
        service.get_dataset(principal, "quota-generation")
    assert service.analysis_service.store.inventory() == ()
    assert service.analysis_service.storage_usage(principal).reserved_bytes == 0


@pytest.mark.parametrize(
    "damage",
    ["duplicate_key", "noncanonical", "invalid_last", "replaced_snapshot", "replaced_provenance"],
)
def test_generation_only_stores_the_verified_output_bytes(
    admin: tuple[AdminService, Principal], monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    from regimex.application import admin_computation, admin_results, admin_worker
    from regimex.storage import read_file

    service, principal = admin
    spec = GenerationSpec(
        dataset_id="snapshot-integrity",
        plan=RawGenerationPlan(seed=123456, experiment_count=3, step_count=64),
    )
    run = service.submit_generation(principal, spec, idempotency_key="snapshot-integrity")
    altered = False
    replace = {
        "replaced_snapshot": "snapshot-",
        "replaced_provenance": "generation-provenance.json",
    }.get(damage)

    def run_child(payload: dict[str, Any], root: Path, **kwargs: object) -> dict[str, Any]:
        nonlocal altered
        files = admin_computation.compute(payload, root)
        if replace is None:
            snapshots = files["snapshots"]
            assert isinstance(snapshots, list)
            target = snapshots[-1] if damage == "invalid_last" else snapshots[0]
            assert isinstance(target, dict)
            path = root / str(target["path"])
            data = path.read_bytes()
            if damage == "duplicate_key":
                path.write_bytes(b'{"schema_version":"2.0",' + data[1:])
            else:
                path.write_bytes(data + b" ")
            altered = True
        return files

    def read_then_replace(path: Path, limit: int) -> bytes:
        nonlocal altered
        data = read_file(path, limit)
        if replace is not None and path.name.startswith(replace) and not altered:
            path.write_bytes(b"{}".ljust(len(data)))
            altered = True
        return data

    monkeypatch.setattr(admin_worker, "supervise_child", run_child)
    monkeypatch.setattr(admin_results, "read_file", read_then_replace)
    finished = service.run_admin(run.run_id)
    assert altered
    assert finished is not None and finished.operation.state == "failed"
    failure = finished.operation.failure
    assert failure is not None and not failure.retryable
    expected = "incompatible_artifact" if replace is not None else "invalid_data"
    assert failure.code == expected
    with pytest.raises(NotFound):
        service.get_dataset(principal, spec.dataset_id)
    assert service.analysis_service.repository.list_snapshots(principal) == ()
    objects = service.analysis_service.store.inventory()
    usage = service.analysis_service.storage_usage(principal)
    assert usage.used_bytes == 0
    # A failed upload and any preceding uploads remain reserved until offline reconciliation.
    assert (usage.reserved_bytes > 0) == (replace is not None)
    if damage == "replaced_provenance":
        assert len(objects) == spec.plan.experiment_count
        assert all(obj.key.startswith("snapshots/") for obj in objects)
        assert usage.reserved_bytes == sum(obj.size_bytes for obj in objects)
    else:
        assert not objects


@pytest.mark.parametrize(
    "damage",
    [
        "recipe",
        "plan",
        "splits",
        "seed",
        "seed_type",
        "order",
        "drift",
        "precision",
        "seed_and_group",
        "wallet",
        "asset_total",
        "source_partitions",
        "same_source_swap",
        "rewritten_split_receipt",
        "sampled_profile",
        "sampled_instrument_count",
        "released_reservations",
        "split_sizes",
        "audit",
        "trades",
        "prices",
        "duplicate",
    ],
)
def test_generation_rejects_inconsistent_provenance_before_reserving_storage(
    admin: tuple[AdminService, Principal], monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    from regimex.application import admin_computation, admin_worker
    from regimex.storage import write_json

    service, principal = admin
    spec = GenerationSpec(
        dataset_id="provenance",
        plan=RawGenerationPlan(
            seed=47,
            experiment_count=4,
            step_count=64,
            population="exchange"
            if damage
            in {
                "trades",
                "prices",
                "split_sizes",
                "precision",
                "seed_and_group",
                "same_source_swap",
                "rewritten_split_receipt",
                "sampled_instrument_count",
            }
            else "exchange_and_drift",
        ),
    )
    run = service.submit_generation(principal, spec, idempotency_key="provenance")
    altered = False

    def incorrect_child(payload: dict[str, Any], root: Path, **kwargs: object) -> dict[str, Any]:
        nonlocal altered
        if damage == "sampled_instrument_count":
            # A worker can produce a valid market with the wrong number of instruments.
            altered = True
            from regimex.market_config import MarketConfig
            from regimex.market_sampling import sample_market

            def other_market(spec: GenerationSpec, seed: int, index: int) -> MarketConfig:
                return sample_market(seed, 2 - index % 2)

            with monkeypatch.context() as broken:
                broken.setattr(
                    "regimex.application.dataset_generation.generation_market", other_market
                )
                return admin_computation.compute(payload, root)
        files: dict[str, Any] = admin_computation.compute(payload, root)
        path = root / str(files["provenance_path"])
        receipt = json.loads(path.read_bytes())
        members = receipt["members"]
        if damage == "recipe":
            receipt["version"] = "service-exchange-and-drift/1.0"
        elif damage == "plan":
            receipt["plan"]["seed"] += 1
        elif damage == "splits":
            receipt["splits"]["seed"] += 1
        elif damage == "seed":
            members[0]["seed"] += 1
        elif damage == "seed_type":
            members[0]["seed"] = float(members[0]["seed"])
        elif damage == "order":
            members.reverse()
        elif damage == "drift":
            drift = next(member for member in members if "configuration_id" in member)
            drift["configuration_id"] = "a" * 64
        elif damage == "audit":
            exchange = next(member for member in members if "audit" in member)
            exchange["audit"]["events"] += 1
        elif damage == "released_reservations":
            # Keep each participant's total holdings but release the open asks.
            balances = [
                wallet
                for member in members
                if "audit" in member
                for wallet in member["audit"]["final_balances"]
            ]
            assert any(any(wallet["reserved_asset_lots"]) for wallet in balances)
            for wallet in balances:
                for index, lots in enumerate(wallet["reserved_asset_lots"]):
                    wallet["asset_lots"][index] += lots
                    wallet["reserved_asset_lots"][index] = 0
        elif damage == "sampled_profile":
            exchange = next(member for member in members if "market" in member)
            # Retain the same prices, participant counts and opening balances.
            profile = exchange["market"]["profiles"][0]
            profile["strategy"] = "trend" if profile["strategy"] == "random" else "random"
        elif damage == "precision":
            # Keep settlement units unchanged but contradict the stored quote precision.
            members[0]["market"].update(tick_size=0.001, lot_size=0.1)
        elif damage == "seed_and_group":
            from regimex.data_catalog import DatasetManifest, seal_dataset
            from regimex.market import market_instruments
            from regimex.market_config import MarketConfig
            from regimex.market_identity import market_seed_group

            manifest = DatasetManifest.model_validate_json(json.dumps(files["manifest"]))
            first = manifest.members[0]
            market = MarketConfig.model_validate_json(json.dumps(members[0]["market"]))
            seed = next(
                seed
                for seed in range(100)
                if market_instruments(market, seed)[0].instrument_id != first.instrument_ids[0]
            )
            group = market_seed_group(seed)
            members[0]["seed"] = seed
            files["snapshots"][0]["binding"]["split_group"] = group.model_dump(mode="json")
            changed_first = first.model_copy(update={"split_group": group})
            files["manifest"] = seal_dataset(
                manifest.dataset_id, (changed_first, *manifest.members[1:])
            ).model_dump(mode="json")
        elif damage in {"wallet", "asset_total"}:
            audit = next(row["audit"] for row in members if "audit" in row)
            wallet = audit["final_balances"][0]
            if damage == "wallet":
                wallet["reserved_cash_units"] += 1
            else:
                # The receipt balances internally, but invents an extra opening lot.
                audit["initial_asset_lots"][0] += 1
                wallet["asset_lots"][0] += 1
        elif damage in {
            "source_partitions",
            "split_sizes",
            "same_source_swap",
            "rewritten_split_receipt",
        }:
            from regimex.data_catalog import DatasetManifest, seal_dataset

            manifest = DatasetManifest.model_validate_json(json.dumps(files["manifest"]))
            changed = list(manifest.members)
            if damage == "split_sizes":
                index = next(i for i, row in enumerate(changed) if row.partition == "train")
                changed[index] = changed[index].model_copy(update={"partition": "validation"})
            else:
                # Keep the requested sizes but exchange the two held-out sources.
                for i, row in enumerate(changed):
                    if row.partition != "train":
                        target = "test" if row.partition == "validation" else "validation"
                        changed[i] = row.model_copy(update={"partition": target})
            if damage == "rewritten_split_receipt":
                from regimex.storage import content_hash

                files["assignment_sha256"] = content_hash(
                    [(row.split_group.seed, row.partition, False) for row in changed]
                )
            files["manifest"] = seal_dataset(manifest.dataset_id, tuple(changed)).model_dump(
                mode="json"
            )
        elif damage == "trades":
            members[0]["audit"]["trades"] += 1
        elif damage == "prices":
            members[0]["market"]["initial_prices"][0] += 1
        if damage == "duplicate":
            path.write_bytes(b'{"plan":{},' + path.read_bytes()[1:])
        else:
            write_json(path, receipt)
        altered = True
        return files

    monkeypatch.setattr(admin_worker, "supervise_child", incorrect_child)
    finished = service.run_admin(run.run_id)
    assert altered
    assert finished is not None and finished.operation.state == "failed"
    failure = finished.operation.failure
    assert failure is not None and failure.code == "invalid_data" and not failure.retryable
    with pytest.raises(NotFound):
        service.get_dataset(principal, spec.dataset_id)
    assert service.analysis_service.store.inventory() == ()
    assert service.analysis_service.storage_usage(principal).reserved_bytes == 0


def test_generation_has_separate_references_and_complete_immutable_dataset(
    admin: tuple[AdminService, Principal],
) -> None:
    service, principal = admin
    run = service.submit_generation(
        principal,
        GenerationSpec(
            dataset_id="generated-fixture",
            plan=RawGenerationPlan(seed=123456, experiment_count=3, step_count=64),
        ),
        idempotency_key="generation",
    )
    completed(service, run.run_id)
    dataset = service.get_dataset(principal, "generated-fixture")
    assert len(dataset.snapshot_ids) == 3
    assert {member.partition for member in dataset.manifest.members} == {
        "train",
        "validation",
        "test",
    }
    assert dataset.generation is not None and dataset.generation_provenance is not None
    assert service.list_reference_sets(principal) == ()
    assert all(member.split_group.seed is not None for member in dataset.manifest.members)
    for snapshot_id in dataset.snapshot_ids:
        export = service.analysis_service.read_snapshot(principal, snapshot_id)
        assert export.producer.version == export.source.source_version == "4.1"
        identities = {instrument.instrument_id for instrument in export.instruments}
        assert len(identities) == len(export.instruments)
        assert {row.instrument_id for row in export.observations} == identities
        for instrument in export.instruments:
            assert instrument.base_asset in VIRTUAL_BASE_ASSETS
            assert instrument.quote_asset == "USD"
            assert instrument.instrument_id == f"{instrument.base_asset}/USD"
    assert service.run_admin(run.run_id) is None


def test_retry_and_repeated_generation_fit_one_dataset_quota(
    admin: tuple[AdminService, Principal],
) -> None:
    from regimex.infrastructure.storage_quotas import StorageQuotaRepository

    service, principal = admin
    base = service.analysis_service
    spec = GenerationSpec(
        dataset_id="quota-first", plan=RawGenerationPlan(seed=47, experiment_count=3, step_count=64)
    )
    first = service.submit_generation(principal, spec, idempotency_key="first")
    with patch.object(
        service.repository, "complete_generation", side_effect=OSError("connection lost")
    ):
        attempt = service.run_admin(first.run_id)
    assert attempt is not None and attempt.operation.state == "queued"
    usage = base.storage_usage(principal)
    assert usage.used_bytes == 0 and usage.reserved_bytes > 0
    budget = usage.reserved_bytes
    base.storage_quotas = StorageQuotaRepository(
        base.repository, max_owner_storage_bytes=budget, max_integration_storage_bytes=budget
    )
    completed(service, first.run_id)
    after_retry = base.storage_usage(principal)
    assert (after_retry.used_bytes, after_retry.reserved_bytes) == (budget, 0)

    # A different dataset may select the same generated observations.
    second_spec = spec.model_copy(update={"dataset_id": "quota-second"})
    second = service.submit_generation(principal, second_spec, idempotency_key="second")
    completed(service, second.run_id)
    assert (
        service.get_dataset(principal, spec.dataset_id).snapshot_ids
        == service.get_dataset(principal, second_spec.dataset_id).snapshot_ids
    )
    assert base.storage_usage(principal) == after_retry


def test_unversioned_jobs_replay_with_their_original_generator_and_reference_policy(
    admin: tuple[AdminService, Principal],
) -> None:
    service, principal = admin
    plan = RawGenerationPlan(seed=47, experiment_count=3, step_count=64)
    original = GenerationSpec(dataset_id="old-run", plan=plan)
    queued = service.repository.submit(principal, original, idempotency_key="old-generation")
    assert (
        service.submit_generation(principal, original, idempotency_key="old-generation") == queued
    )
    completed(service, queued.run_id)
    old = service.get_dataset(principal, original.dataset_id)
    new_spec = GenerationSpec(dataset_id="new-run", plan=plan)
    new_run = service.submit_generation(principal, new_spec, idempotency_key="new-generation")
    completed(service, new_run.run_id)
    new = service.get_dataset(principal, new_spec.dataset_id)
    assert set(old.snapshot_ids).isdisjoint(new.snapshot_ids)
    for dataset, version in ((old, "4.0"), (new, "4.1")):
        export = service.analysis_service.read_snapshot(principal, dataset.snapshot_ids[0])
        assert export.source.source_version == export.producer.version == version
        assert dataset.generation_provenance is not None
        receipt = json.loads(
            service.analysis_service.store.read_bytes(dataset.generation_provenance)
        )
        if version == "4.0":
            assert receipt["version"] == "service-exchange/2.0"
            assert "generator_version" not in receipt
        else:
            assert receipt["version"] == "service-exchange/2.1"
            assert receipt["generator_version"] == version
    for label_id, saved_policy in (
        ("old-labels", None),
        ("pinned-labels", "retrospective-directions/4.1"),
        ("pinned-4-2", "retrospective-directions/4.2"),
        ("pinned-4-5", "retrospective-directions/4.5"),
    ):
        refs = ReferenceGenerationSpec(
            dataset_id=old.dataset_id, reference_set_id=label_id, partition="train"
        )
        queued = service.repository.submit(
            principal,
            refs.model_copy(update={"policy": saved_policy}),
            idempotency_key=label_id,
            request_sha256=admin_request_hash(refs, None),
        )
        assert service.generate_references(principal, refs, idempotency_key=label_id) == queued
        completed(service, queued.run_id)
        expected = saved_policy or "retrospective-directions/3.0"
        assert service.get_reference_set(principal, label_id).references.policy == expected
        assert {item.policy for item in service.get_reference_annotations(principal, label_id)} == {
            expected
        }
    replacement = ReferenceGenerationSpec(
        dataset_id=old.dataset_id, reference_set_id="new-labels", partition="train"
    )
    submitted = service.generate_references(principal, replacement, idempotency_key="new-labels")
    assert isinstance(submitted.spec, ReferenceGenerationSpec)
    assert submitted.spec.policy == "retrospective-directions/4.6"
    completed(service, submitted.run_id)
    assert (
        service.get_reference_set(principal, "new-labels").references.policy
        == "retrospective-directions/4.6"
    )


def test_legacy_mixed_generation_keeps_its_recipe_and_ordered_members(
    admin: tuple[AdminService, Principal],
) -> None:
    service, principal = admin
    spec = GenerationSpec(
        dataset_id="legacy-mixed",
        plan=RawGenerationPlan(
            seed=47, experiment_count=4, step_count=64, population="exchange_and_drift"
        ),
        generator_version="4.1",
        drift_generator_version="1.0",
    )
    run = service.repository.submit(principal, spec, idempotency_key="legacy-mixed")
    completed(service, run.run_id)
    dataset = service.get_dataset(principal, spec.dataset_id)
    assert dataset.generation_provenance is not None
    receipt = json.loads(service.analysis_service.store.read_bytes(dataset.generation_provenance))
    assert receipt["version"] == "service-exchange-and-drift/1.0"
    assert [row["snapshot_id"] for row in receipt["members"]] == list(
        map(str, dataset.snapshot_ids)
    )
    assert [row["seed"] for row in receipt["members"]] == [
        member.split_group.seed for member in dataset.manifest.members
    ]


def test_sealed_test_references_are_not_available_to_training_or_downloads(
    admin: tuple[AdminService, Principal],
) -> None:
    service, principal = admin
    dataset = imported_dataset(service, principal)
    run = service.generate_references(
        principal,
        ReferenceGenerationSpec(
            dataset_id=dataset.dataset_id, reference_set_id="sealed-final-fixture", partition="test"
        ),
        idempotency_key="sealed-references",
    )
    completed(service, run.run_id)
    with pytest.raises(Forbidden):
        service.get_reference_annotations(principal, "sealed-final-fixture")
    assert all(
        item.references.partition != "test" for item in service.list_reference_sets(principal)
    )


def test_cancelled_child_is_terminated_and_receives_no_credentials(
    admin: tuple[AdminService, Principal],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, principal = admin
    # Check for cancellation while generation is running. It can finish within
    # the default ten-second heartbeat interval even on a busy runner.
    service.settings = service.settings.model_copy(update={"heartbeat_seconds": 1})
    run = service.submit_generation(
        principal,
        GenerationSpec(
            dataset_id="cancelled-generation",
            plan=RawGenerationPlan(seed=44, experiment_count=3, step_count=4096),
        ),
        idempotency_key="cancel-child",
    )
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "private-parent-credential")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "private-provider-credential")
    original = Popen
    children: list[Popen[bytes]] = []

    def launch(*args: Any, **kwargs: Any) -> Popen[bytes]:
        environment = cast(dict[str, str], kwargs["env"])
        assert "REGIMEX_DATABASE_DSN" not in environment
        assert "AWS_SECRET_ACCESS_KEY" not in environment
        child = cast(Popen[bytes], original(*args, **kwargs))
        children.append(child)
        service.analysis_service.cancel_operation(principal, run.run_id)
        return child

    monkeypatch.setattr(subprocess, "Popen", launch)
    result = service.run_admin(run.run_id)
    assert result is not None and result.operation.state == "cancelled"
    (child,) = children
    # A child can finish before the supervisor sees cancellation. In either
    # case it must be reaped and the worker must discard its output.
    assert child.returncode in (0, -signal.SIGTERM, -signal.SIGKILL)
    with pytest.raises(NotFound):
        service.get_dataset(principal, "cancelled-generation")


def test_wall_budget_kills_generation_before_any_dataset_is_committed(
    admin: tuple[AdminService, Principal],
) -> None:
    service, principal = admin
    service.settings = service.settings.model_copy(update={"admin_time_budget_seconds": 1})
    run = service.submit_generation(
        principal,
        GenerationSpec(
            dataset_id="timed-generation",
            plan=RawGenerationPlan(seed=45, experiment_count=3, step_count=4096),
        ),
        idempotency_key="timeout-child",
    )
    result = service.run_admin(run.run_id)
    assert result is not None and result.operation.state == "failed"
    assert result.operation.failure is not None
    assert result.operation.failure.code == "capacity_limit"
    with pytest.raises(NotFound):
        service.get_dataset(principal, "timed-generation")


@pytest.mark.parametrize(
    "damage",
    [
        "decoder",
        "annotation_bytes",
        "last_annotation_bytes",
        "input_replaced",
        "coverage",
        "statistics",
    ],
)
def test_generated_references_reject_inconsistent_child_output_before_upload(
    admin: tuple[AdminService, Principal], monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    from regimex.application import admin_computation, admin_worker
    from regimex.storage import digest, write_json

    service, principal = admin
    indices = (0, 1, 2, 3) if damage == "last_annotation_bytes" else (0, 1, 2)
    dataset = imported_dataset(service, principal, indices=indices)
    spec = ReferenceGenerationSpec(
        dataset_id=dataset.dataset_id, reference_set_id="fixture-labels", partition="train"
    )
    run = service.generate_references(principal, spec, idempotency_key="labels")
    original_objects = service.analysis_service.store.inventory()
    returned = False

    def incorrect_child(payload: dict[str, Any], root: Path, **kwargs: object) -> dict[str, Any]:
        nonlocal returned
        result = admin_computation.compute(payload, root)
        index = 1 if damage == "last_annotation_bytes" else 0
        path = root / f"output/annotation-{index}.json"
        if damage in {"annotation_bytes", "last_annotation_bytes"}:
            path.write_bytes(path.read_bytes() + b" ")
        elif damage == "input_replaced":
            snapshot = root / payload["inputs"]["snapshots"][0]["path"]
            snapshot.write_bytes(snapshot.read_bytes() + b" ")
        else:
            # Re-seal the child's output. Its own checksums agree with the wrong metadata.
            document = cast(dict[str, Any], result["references"])
            del document["content_sha256"]
            if damage == "decoder":
                document["semantics"]["decoder_version"] = "unexpected/1.0"
            else:
                annotation = json.loads(path.read_bytes())
                first = annotation["intervals"][0]
                if damage == "coverage":
                    first["start"] += 1
                else:
                    first["statistics"]["trade_count"] += 1
                write_json(path, annotation)
                document["members"][0]["annotations_sha256"] = digest(path)
            payload_model = ReferencePayload.model_validate_json(json.dumps(document))
            result["references"] = seal_reference_set(payload_model).model_dump(mode="json")
        returned = True
        return result

    monkeypatch.setattr(admin_worker, "supervise_child", incorrect_child)
    finished = service.run_admin(run.run_id)
    assert returned
    assert finished is not None and finished.operation.state == "failed"
    failure = finished.operation.failure
    assert failure is not None and failure.code == "invalid_data" and not failure.retryable
    with pytest.raises(NotFound):
        service.get_reference_set(principal, spec.reference_set_id)
    assert service.analysis_service.store.inventory() == original_objects


def test_reference_generation_reports_corruption_of_a_registered_snapshot(
    admin: tuple[AdminService, Principal],
) -> None:
    service, principal = admin
    dataset = imported_dataset(service, principal)
    run = service.generate_references(
        principal,
        ReferenceGenerationSpec(
            dataset_id=dataset.dataset_id, reference_set_id="fixture-labels", partition="train"
        ),
        idempotency_key="labels",
    )
    snapshot_id = next(
        identity
        for identity, member in zip(dataset.snapshot_ids, dataset.manifest.members, strict=True)
        if member.partition == "train"
    )
    snapshot = service.analysis_service.get_snapshot(principal, snapshot_id)
    stored = service.settings.object_root / snapshot.object.key
    stored.chmod(0o600)
    stored.write_bytes(b"corrupted fixture")

    service.run_admin(run.run_id)
    failed = service.get_run(principal, run.run_id)
    assert failed.operation.state == "failed" and failed.operation.failure is not None
    assert failed.operation.failure.code == "incompatible_artifact"
    assert not failed.operation.failure.retryable
    with pytest.raises(NotFound):
        service.get_reference_set(principal, "fixture-labels")


@pytest.mark.parametrize(
    ("error", "expected_message"),
    [
        (
            CapacityExceeded("Evaluation metrics must not exceed 16777216 bytes."),
            "Evaluation metrics must not exceed 16777216 bytes.",
        ),
        (CapacityExceeded("Public limit detail. " * 100), ("Public limit detail. " * 100)[:1024]),
        (
            ObjectCapacityError("private provider path and credential details"),
            "A model, input or result exceeded the configured storage capacity.",
        ),
    ],
)
def test_capacity_failure_preserves_public_reason_and_sanitizes_provider_errors(
    admin: tuple[AdminService, Principal],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_message: str,
) -> None:
    service, principal = admin
    run = service.submit_generation(
        principal,
        GenerationSpec(
            dataset_id="capacity-failure",
            plan=RawGenerationPlan(seed=46, experiment_count=3, step_count=64),
        ),
        idempotency_key="capacity-failure",
    )

    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr("regimex.application.admin_worker.materialize_inputs", fail)
    result = service.run_admin(run.run_id)
    assert result is not None and result.operation.state == "failed"
    failure = result.operation.failure
    assert failure is not None and failure.code == "capacity_limit"
    assert failure.message == expected_message and not failure.retryable
    assert service.repository.get_run(principal, run.run_id).operation.failure == failure
    with pytest.raises(NotFound):
        service.get_dataset(principal, "capacity-failure")


def test_computation_child_dies_when_supervising_parent_is_killed(tmp_path: Path) -> None:
    root = tmp_path / "private-scratch"
    root.mkdir(mode=0o700)
    script = """
import sys
from pathlib import Path
from regimex.admin_contracts import GenerationSpec, RawGenerationPlan
from regimex.computation_worker import ChildLimits, supervise_child
plan = RawGenerationPlan(seed=71,experiment_count=3,step_count=4096)
spec = GenerationSpec(dataset_id='parent-death-fixture',plan=plan)
payload = {'spec':spec.model_dump(mode='json'),'owner_id':'fixture','run_id':'fixture','inputs':{}}
supervise_child(payload,Path(sys.argv[1]),
    limits=ChildLimits(120,4*1024**3,64*1024**2,1),heartbeat=lambda:None)
"""
    parent = Popen(
        [sys.executable, "-c", script, str(root)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    child_pid = None
    try:
        ready = root / "child-process.json"
        deadline = time.monotonic() + 10
        while not ready.exists() and parent.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.exists(), "the isolated child never installed its parent-death signal"
        identity = json.loads(ready.read_bytes())
        child_pid = int(identity["pid"])
        assert identity["parent"] == parent.pid
        parent.kill()
        parent.wait(timeout=5)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = Path(f"/proc/{child_pid}/stat")
            if not status.exists() or status.read_text().split()[2] == "Z":
                break
            time.sleep(0.05)
        else:
            pytest.fail("computation survived the abrupt death of its supervising parent")
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if child_pid is not None:
            command = Path(f"/proc/{child_pid}/cmdline")
            if command.exists() and str(root).encode() in command.read_bytes():
                os.killpg(child_pid, signal.SIGKILL)


def test_child_address_space_budget_fails_as_capacity_without_committing(
    admin: tuple[AdminService, Principal],
) -> None:
    service, principal = admin
    service.settings = service.settings.model_copy(
        update={"admin_memory_budget_bytes": 64 * 1024**2}
    )
    run = service.submit_generation(
        principal,
        GenerationSpec(
            dataset_id="memory-limited-generation",
            plan=RawGenerationPlan(seed=46, experiment_count=3, step_count=64),
        ),
        idempotency_key="memory-child",
    )
    result = service.run_admin(run.run_id)
    assert result is not None and result.operation.state == "failed"
    assert result.operation.failure is not None
    assert result.operation.failure.code == "capacity_limit"
    assert not result.operation.failure.retryable
    assert "128 MiB" in result.operation.failure.message
    with pytest.raises(NotFound):
        service.get_dataset(principal, "memory-limited-generation")


@pytest.mark.parametrize(
    "failure_stage", ["heartbeat_operation", "get_run_internal", "store_snapshots"]
)
def test_transient_admin_failure_retries_claimed_operation(
    admin: tuple[AdminService, Principal],
    failure_stage: str,
) -> None:
    service, principal = admin
    run = service.submit_generation(
        principal,
        GenerationSpec(
            dataset_id="retry-generation",
            plan=RawGenerationPlan(seed=47, experiment_count=3, step_count=64),
        ),
        idempotency_key="database-retry",
    )
    if failure_stage == "store_snapshots":
        with owner_payload_lock(service.analysis_service.repository, principal.owner_id):
            first = service.run_admin(run.run_id)
    else:
        repository = (
            service.repository
            if failure_stage == "get_run_internal"
            else service.analysis_service.repository
        )
        with patch.object(
            repository,
            failure_stage,
            wraps=getattr(repository, failure_stage),
            side_effect=[
                psycopg.OperationalError("provider-credential-must-not-be-persisted"),
                DEFAULT,
            ],
        ):
            first = service.run_admin(run.run_id)
    assert first is not None and first.operation.state == "queued"
    assert first.operation.attempt == 1
    completed(service, run.run_id)
    persisted = service.get_run(principal, run.run_id)
    assert persisted.operation.attempt == 2
    assert len(service.get_dataset(principal, "retry-generation").snapshot_ids) == 3
    assert "provider-credential" not in persisted.model_dump_json()


def test_cancelling_a_queued_retry_prevents_later_delivery(
    admin: tuple[AdminService, Principal],
) -> None:
    service, principal = admin
    run = service.submit_generation(
        principal,
        GenerationSpec(
            dataset_id="cancelled-retry",
            plan=RawGenerationPlan(seed=48, experiment_count=3, step_count=64),
        ),
        idempotency_key="cancel-retry",
    )
    repository = service.analysis_service.repository
    claimed = repository.claim_operation(run.run_id)
    assert claimed is not None and claimed.attempt_token is not None
    retry = repository.fail_operation(
        run.run_id,
        claimed.attempt_token,
        OperationFailure(
            code="infrastructure_failure", message="Storage unavailable.", retryable=True
        ),
    )
    assert retry.state == "queued" and retry.attempt == 1
    cancelled = service.analysis_service.cancel_operation(principal, run.run_id)
    assert cancelled.state == "cancelled"
    assert cancelled.attempt_tokens == claimed.attempt_tokens
    assert service.get_run(principal, run.run_id).operation == cancelled
    assert service.run_admin(run.run_id) is None
    with pytest.raises(NotFound):
        service.get_dataset(principal, "cancelled-retry")


def test_accepted_idempotency_replay_survives_concurrent_policy_change(
    admin: tuple[AdminService, Principal],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, principal = admin
    spec = GenerationSpec(
        dataset_id="accepted-generation",
        plan=RawGenerationPlan(seed=48, experiment_count=4, step_count=64),
    )
    accepted = service.submit_generation(principal, spec, idempotency_key="original-request")
    service.settings = service.settings.model_copy(update={"max_generation_experiments": 3})
    original = service.repository.find_replay
    first = True

    def concurrent(
        owner: Principal, kind: AdminKind, key: str, checksum: str
    ) -> AdminRunRecord | None:
        nonlocal first
        if first:
            first = False
            return None
        return original(owner, kind, key, checksum)

    monkeypatch.setattr(service.repository, "find_replay", concurrent)
    assert (
        service.submit_generation(principal, spec, idempotency_key="original-request") == accepted
    )


def test_input_scratch_budget_is_checked_before_any_object_is_copied(
    admin: tuple[AdminService, Principal],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, principal = admin
    dataset = imported_dataset(service, principal)
    run = service.generate_references(
        principal,
        ReferenceGenerationSpec(
            dataset_id=dataset.dataset_id, reference_set_id="bounded-reference", partition="train"
        ),
        idempotency_key="preflight",
    )
    service.settings = service.settings.model_copy(update={"admin_scratch_budget_bytes": 1})
    copies: list[str] = []

    def forbidden_copy(
        key: str,
        destination: Path,
        *,
        expected_sha256: str,
        expected_size_bytes: int,
        expected_version_id: str | None = None,
        checkpoint: Callable[[], None] | None = None,
    ) -> ObjectInfo:
        copies.append(key)
        raise AssertionError("input bytes were copied before checking the total size")

    monkeypatch.setattr(service.analysis_service.store, "materialize", forbidden_copy)
    result = service.run_admin(run.run_id)
    assert result is not None and result.operation.failure is not None
    assert result.operation.failure.code == "capacity_limit"
    assert copies == []
    with pytest.raises(NotFound):
        service.get_reference_set(principal, "bounded-reference")


def test_input_materialization_counts_toward_attempt_wall_budget(
    admin: tuple[AdminService, Principal],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, principal = admin
    dataset = imported_dataset(service, principal)
    run = service.generate_references(
        principal,
        ReferenceGenerationSpec(
            dataset_id=dataset.dataset_id, reference_set_id="timed-reference", partition="train"
        ),
        idempotency_key="input-deadline",
    )
    service.settings = service.settings.model_copy(update={"admin_time_budget_seconds": 1})
    original = service.analysis_service.store.materialize
    copies: list[str] = []

    def delayed_copy(
        key: str,
        destination: Path,
        *,
        expected_sha256: str,
        expected_size_bytes: int,
        expected_version_id: str | None = None,
        checkpoint: Callable[[], None] | None = None,
    ) -> ObjectInfo:
        copies.append(key)
        time.sleep(1.1)
        return original(
            key,
            destination,
            expected_sha256=expected_sha256,
            expected_size_bytes=expected_size_bytes,
            expected_version_id=expected_version_id,
            checkpoint=checkpoint,
        )

    monkeypatch.setattr(service.analysis_service.store, "materialize", delayed_copy)
    result = service.run_admin(run.run_id)
    assert result is not None and result.operation.failure is not None
    assert result.operation.failure.code == "capacity_limit"
    assert len(copies) == 1
    with pytest.raises(NotFound):
        service.get_reference_set(principal, "timed-reference")


@pytest.mark.parametrize("phase", ["materialize", "put"])
def test_long_input_and_output_transfers_keep_the_administrative_lease(
    admin: tuple[AdminService, Principal], monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    service, principal = admin
    service.settings = service.settings.model_copy(update={"heartbeat_seconds": 1})
    dataset = imported_dataset(service, principal)
    run = service.generate_references(
        principal,
        ReferenceGenerationSpec(
            dataset_id=dataset.dataset_id, reference_set_id="slow-transfer", partition="train"
        ),
        idempotency_key="slow-transfer",
    )
    entered, release = Event(), Event()
    store = service.analysis_service.store
    transfer = getattr(store, phase)

    def blocked_transfer(*args: Any, **kwargs: Any) -> ObjectInfo:
        entered.set()
        assert release.wait(10), "fixture transfer was never released"
        return cast(ObjectInfo, transfer(*args, **kwargs))

    monkeypatch.setattr(store, phase, blocked_transfer)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(service.run_admin, run.run_id)
        try:
            assert entered.wait(10)
            initial = service.get_run(principal, run.run_id).operation.heartbeat_at
            assert initial is not None
            deadline = time.monotonic() + 5
            while True:
                current = service.get_run(principal, run.run_id).operation.heartbeat_at
                assert current is not None
                if current > initial:
                    break
                assert time.monotonic() < deadline, "blocked transfer stopped lease renewal"
                time.sleep(0.02)
            # Recovering through the previous heartbeat cannot claim the live attempt.
            assert service.analysis_service.repository.recover_operations(initial) == ()
        finally:
            release.set()
        result = pending.result(timeout=20)
    assert result is not None and result.operation.state == "succeeded"
    assert result.operation.attempt == 1


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("epochs", "capacity_limit"),
        ("verification_threads", "capacity_limit"),
        ("optimizer", "unsupported_configuration"),
        ("validation_labels", "invalid_data"),
    ],
)
def test_queued_training_rechecks_limits_and_inputs_before_materialization(
    admin: tuple[AdminService, Principal],
    change: str,
    code: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, owner = admin
    dataset, validation = prepared_references(service, owner)
    run = service.submit_training(
        owner,
        TrainingSpec(
            dataset_id=dataset.dataset_id,
            labels_reference_set_id="fixture-labels",
            validation_reference_set_id=validation.references.reference_set_id,
            model_version_id="queued-limit",
            architecture_id="tcn",
            parameters={},
            policy=TrainingPolicy(optimizer="adamw", epochs=2, seeds=(11,)),
            training_runtime=TrainingRuntime(threads=1, time_budget_seconds=120),
            inference_runtime=InferenceRuntime(threads=2),
            analysis_profile_id=DEFAULT_ANALYSIS_PROFILE,
            build_id="worker-budget",
            benchmark_selection_id="fixture-final-benchmark",
        ),
        idempotency_key="queued-limit",
    )
    if change == "epochs":
        service.settings = service.settings.model_copy(update={"max_training_epochs": 1})
    elif change == "verification_threads":
        monkeypatch.setenv("OMP_THREAD_LIMIT", "1")
    elif change == "optimizer":
        registry = service.analysis_service.registry
        updated = registry.get("tcn").model_copy(update={"supported_optimizers": ("lbfgs",)})
        monkeypatch.setattr(registry, "get", lambda _: updated)
    else:
        train = service.repository.get_reference_set(owner, "fixture-labels")
        monkeypatch.setattr(service.repository, "get_reference_set", lambda *args, **kwargs: train)
    with patch("regimex.application.admin_worker.materialize_inputs", autospec=True) as materialize:
        finished = service.run_admin(run.run_id)
        materialize.assert_not_called()
    assert finished is not None and finished.operation.failure is not None
    assert finished.operation.failure.code == code
    if change == "optimizer":
        assert "optimizer" in finished.operation.failure.message
    if change == "verification_threads":
        assert "thread count" in finished.operation.failure.message
    assert finished.operation.state == "failed"
    with pytest.raises(NotFound):
        service.analysis_service.repository.get_model("queued-limit")


def test_private_computation_file_checks_every_directory_component(tmp_path: Path) -> None:
    from regimex.application.scratch import private_computation_file

    root = tmp_path / "attempt"
    files = root / "input"
    files.mkdir(parents=True)
    (files / "rows").write_bytes(b"observations")
    assert private_computation_file(root, "input/rows", directory="input") == files / "rows"
    (root / "output").symlink_to(files, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        private_computation_file(root, "output/rows", directory="output")
    with pytest.raises(ValueError, match="output directory"):
        private_computation_file(root, "input/rows", directory="output")


def test_training_inputs_bind_snapshot_identity_before_copy(
    admin: tuple[AdminService, Principal], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.application.admin_staging import plan_inputs
    from regimex.infrastructure.object_store import ObjectIntegrityError

    service, owner = admin
    dataset = imported_dataset(service, owner)
    original = service.analysis_service.repository.get_snapshots
    spec = ReferenceGenerationSpec(
        dataset_id=dataset.dataset_id, reference_set_id="preflight", partition="train"
    )

    def unexpected(owner: Principal, ids: tuple[UUID, ...]) -> tuple[SnapshotRecord, ...]:
        items = original(owner, ids)
        return (items[0].model_copy(update={"run_id": "unrelated"}), *items[1:])

    monkeypatch.setattr(service.analysis_service.repository, "get_snapshots", unexpected)
    with pytest.raises(ObjectIntegrityError, match="membership"):
        plan_inputs(service, owner, spec, tmp_path, lambda: None)
