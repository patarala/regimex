"""Real PostgreSQL invariants for administrative authority and atomic effects.

Small object metadata fixtures isolate transactions from scientific fitting and
storage transfers, which are exercised by the application workflow tests.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Never
from uuid import UUID, uuid4

import pytest
from pydantic import JsonValue, ValidationError
from support.postgres import Postgres
from support.previous_schema import before_workspace_search

from regimex.admin_contracts import (
    MAX_PROGRESS_BATCH,
    AdminRunRecord,
    AnnotationObject,
    CatalogBinding,
    DatasetRecord,
    EvaluationRecord,
    EvaluationSpec,
    GenerationSpec,
    PublicationSpec,
    RawGenerationPlan,
    ReferenceGenerationSpec,
    ReferenceSetRecord,
    TrainingMetrics,
    TrainingSpec,
    TrainingVersions,
)
from regimex.benchmarks import DirectionSemantics
from regimex.data_catalog import (
    Partition,
    ReferencePayload,
    SourceSnapshot,
    SplitGroup,
    analysis_profile_hash,
    create_reference_member,
    create_snapshot_member,
    seal_dataset,
    seal_reference_set,
)
from regimex.directions import (
    DEFAULT_ANALYSIS_PROFILE,
    AnalysisConfig,
    Direction,
    DirectionAnnotations,
    DirectionInterval,
    summarize_interval,
)
from regimex.exports import ExportPayloadV2, seal_export
from regimex.history_contracts import DisplayNameUpdate
from regimex.infrastructure.object_store import ObjectInfo
from regimex.model_registry import InferenceRuntime, TrainingPolicy, TrainingRuntime
from regimex.operations import Operation, OperationFailure
from regimex.service_contracts import (
    CapacityExceeded,
    Conflict,
    Forbidden,
    ModelRecord,
    NotFound,
    Principal,
    SnapshotRecord,
    StaleAttempt,
)
from regimex.storage import json_bytes

if TYPE_CHECKING:
    from regimex.infrastructure.admin_repository import AdminRepository, Connection
    from regimex.preparation import PreparationView

PROFILE = AnalysisConfig()


def principal(owner: str = "administrator", *, admin: bool = True) -> Principal:
    return Principal(owner_id=owner, role="admin" if admin else "user", token_id=uuid4())


@pytest.fixture
def repository(monkeypatch: pytest.MonkeyPatch, postgres: Postgres) -> Iterator[AdminRepository]:
    from regimex.infrastructure.admin_repository import AdminRepository
    from regimex.infrastructure.benchmark_repository import BenchmarkRepository

    def software_transaction_selection(
        _connection: Connection,
        _owner_id: str,
        spec: TrainingSpec,
        dataset: DatasetRecord,
        *,
        training_semantics: DirectionSemantics,
    ) -> None:
        # These tests never fit a model: their deliberately non-executable codec
        # metadata isolates SQL effects. Real training uses the benchmark gate.
        assert spec.benchmark_selection_id is None
        assert training_semantics.profile_sha256 == analysis_profile_hash(PROFILE)
        assert all(
            member.source_namespace == "repository-fixtures" for member in dataset.manifest.members
        )

    monkeypatch.setattr(
        BenchmarkRepository, "validate_selection", staticmethod(software_transaction_selection)
    )
    with postgres.database("regimex_admin_test_") as database:
        yield AdminRepository(database)


def object_info(key: str, data: bytes = b"fixture") -> ObjectInfo:
    return ObjectInfo(
        key=key,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        version_id="fixture-1",
    )


def sources() -> tuple[SourceSnapshot, ...]:
    results = []
    original = json.loads((Path(__file__).parent / "fixtures" / "experiment-v2.json").read_text())
    original.pop("content_sha256")
    for index in range(3):
        value = json.loads(json.dumps(original))
        value["source"].update(run_id=f"run-{index}", snapshot_id=f"snapshot-{index}")
        value["time_grid"].update(origin=0.0, bin_width=1.0, completed_horizon=64.0, step_count=64)
        initial = 100.0 + index
        value["instruments"][0]["initial_price"] = initial
        template = value["observations"][0]
        value["observations"] = [
            {
                **template,
                "step": step,
                "last_price": round(initial + 0.01 * step, 2),
                "price_state": "observed",
                "trade_count": 1,
                "trade_volume": 1.0,
            }
            for step in range(64)
        ]
        results.append(
            SourceSnapshot(
                source_namespace="repository-fixtures",
                split_group=SplitGroup(
                    namespace="fixture-seeds", group_id=f"group-{index}", seed=index
                ),
                export=seal_export(ExportPayloadV2.model_validate_json(json.dumps(value))),
            )
        )
    return tuple(results)


def dataset_records(
    dataset_id: str = "dataset-1",
    *,
    owner: str = "administrator",
    generation: GenerationSpec | None = None,
) -> tuple[DatasetRecord, tuple[SnapshotRecord, ...], tuple[CatalogBinding, ...]]:
    raw = sources()
    snapshots = tuple(
        SnapshotRecord(
            snapshot_id=uuid4(),
            owner_id=owner,
            source_id=item.export.source.source_id,
            run_id=item.export.source.run_id,
            source_snapshot_id=item.export.source.snapshot_id,
            content_sha256=item.export.content_sha256,
            object=object_info(
                f"snapshots/{owner}/{uuid4()}", json_bytes(item.export.model_dump(mode="json"))
            ),
            created_at=datetime.now(UTC),
        )
        for item in raw
    )
    bindings = tuple(
        CatalogBinding(
            snapshot_id=stored.snapshot_id,
            source_namespace=item.source_namespace,
            split_group=item.split_group,
        )
        for stored, item in zip(snapshots, raw, strict=True)
    )
    partitions: tuple[Partition, ...] = ("train", "validation", "test")
    manifest = seal_dataset(
        dataset_id,
        tuple(
            create_snapshot_member(item, partition)
            for item, partition in zip(raw, partitions, strict=True)
        ),
    )
    record = DatasetRecord(
        dataset_id=dataset_id,
        owner_id=owner,
        manifest=manifest,
        snapshot_ids=tuple(item.snapshot_id for item in snapshots),
        created_at=datetime.now(UTC),
        generation=generation,
        generation_provenance=None
        if generation is None
        else object_info(f"generation/{dataset_id}/audit"),
    )
    return record, snapshots, bindings


def admitted_dataset(repository: AdminRepository) -> DatasetRecord:
    record, snapshots, bindings = dataset_records()
    for snapshot in snapshots:
        repository.database.add_snapshot(snapshot)
    return repository.add_dataset(principal(), record, bindings=bindings)


def reference_record(
    dataset: DatasetRecord, partition: Partition, reference_set_id: str | None = None
) -> ReferenceSetRecord:
    raw = sources()
    member = next(item for item in dataset.manifest.members if item.partition == partition)
    source = next(item for item in raw if item.export.source.snapshot_id == member.snapshot_id)
    document = DirectionAnnotations(
        experiment_id=member.snapshot_id,
        policy_config=PROFILE.model_dump(mode="json"),
        intervals=(
            DirectionInterval(
                instrument_id="A/Q",
                start=0,
                stop=64,
                direction=Direction.GROWTH,
                status="observed",
                statistics=summarize_interval(source.export.observations, 0, 64),
            ),
        ),
    )
    references = seal_reference_set(
        ReferencePayload(
            reference_set_id=reference_set_id or f"references-{partition}",
            dataset_sha256=dataset.manifest.content_sha256,
            partition=partition,
            kind="automatic",
            policy=document.policy,
            semantics=DirectionSemantics(
                profile_sha256=analysis_profile_hash(PROFILE),
                decoder_version="duration-viterbi/1.0",
            ),
            analysis_profile=PROFILE,
            members=(create_reference_member(member, document),),
        )
    )
    return ReferenceSetRecord(
        dataset_id=dataset.dataset_id,
        owner_id=dataset.owner_id,
        references=references,
        annotations=(
            AnnotationObject(
                source_namespace=member.source_namespace,
                snapshot_id=member.snapshot_id,
                object=object_info(
                    f"references/{partition}/annotations.json",
                    json_bytes(document.model_dump(mode="json")),
                ),
            ),
        ),
        created_at=datetime.now(UTC),
    )


def ready_training(repository: AdminRepository) -> tuple[DatasetRecord, TrainingSpec]:
    dataset = admitted_dataset(repository)
    for partition in ("train", "validation"):
        repository.add_reference_set(principal(), reference_record(dataset, partition))
    spec = TrainingSpec(
        dataset_id=dataset.dataset_id,
        labels_reference_set_id="references-train",
        validation_reference_set_id="references-validation",
        model_version_id="candidate-1",
        architecture_id="baseline",
        parameters={"regularization": [1.0]},
        policy=TrainingPolicy(optimizer="lbfgs", seeds=(11,)),
        training_runtime=TrainingRuntime(threads=1),
        inference_runtime=InferenceRuntime(threads=1),
        analysis_profile_id=DEFAULT_ANALYSIS_PROFILE,
        build_id="repository-fixture",
    )
    return dataset, spec


def candidate(spec: TrainingSpec) -> ModelRecord:
    manifest = object_info(f"models/{spec.model_version_id}/manifest.json")
    return ModelRecord(
        model_version_id=spec.model_version_id,
        architecture_id=spec.architecture_id,
        bundle_sha256=manifest.sha256,
        manifest=manifest,
        members={},
        inference_runtime=spec.inference_runtime,
        inference_policy_sha256=hashlib.sha256(
            json_bytes(spec.inference_runtime.model_dump(mode="json"))
        ).hexdigest(),
        created_at=datetime.now(UTC),
    )


def claim(repository: AdminRepository, run_id: UUID) -> UUID:
    operation = repository.database.claim_operation(run_id)
    assert operation is not None and operation.attempt_token is not None
    return operation.attempt_token


TRAINING_VERSIONS = TrainingVersions(
    build_id="repository-fixture",
    implementation_version="1.0",
    feature_version="features/1.0",
    preprocessing_version="normalization/1.0",
    decoder_version="duration-viterbi/1.0",
    training_label_policy="retrospective-directions/4.4",
    validation_label_policy="retrospective-directions/4.4",
)


def training_metrics(spec: TrainingSpec) -> TrainingMetrics:
    return TrainingMetrics(
        model_version_id=spec.model_version_id,
        selected_seed=spec.policy.seeds[0],
        validation_segment_macro_f1=0.75,
        history={"candidates": [{"regularization": 1e20, "loss": -0.0}]},
    )


def trained(repository: AdminRepository) -> tuple[DatasetRecord, ModelRecord]:
    dataset, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="training")
    model = candidate(spec)
    completed = repository.complete_training(
        run.run_id,
        claim(repository, run.run_id),
        model,
        metrics=training_metrics(spec),
        versions=TRAINING_VERSIONS,
    )
    assert completed.operation.state == "succeeded"
    return dataset, model


def evaluation_record(
    repository: AdminRepository,
    dataset: DatasetRecord,
    model: ModelRecord,
    run_id: UUID,
    *,
    reference_set_id: str = "references-validation",
    metrics: dict[str, JsonValue] | None = None,
) -> EvaluationRecord:
    return EvaluationRecord(
        run_id=run_id,
        owner_id=dataset.owner_id,
        model_version_id=model.model_version_id,
        bundle_sha256=model.bundle_sha256,
        inference_policy_sha256=model.inference_policy_sha256,
        dataset_id=dataset.dataset_id,
        dataset_sha256=dataset.manifest.content_sha256,
        reference_set_id=reference_set_id,
        reference_sha256=repository.get_reference_set(
            principal(), reference_set_id
        ).references.content_sha256,
        partition="validation",
        report=object_info(f"evaluations/{run_id}/report.json"),
        metrics={"segment_macro_f1": 0.25} if metrics is None else metrics,
        created_at=datetime.now(UTC),
    )


def evaluated(
    repository: AdminRepository,
    dataset: DatasetRecord,
    model: ModelRecord,
    *,
    key: str = "evaluation",
    reference_set_id: str = "references-validation",
    metrics: dict[str, JsonValue] | None = None,
    report: ObjectInfo | None = None,
) -> EvaluationRecord:
    spec = EvaluationSpec(
        model_version_id=model.model_version_id,
        dataset_id=dataset.dataset_id,
        reference_set_id=reference_set_id,
    )
    run = repository.submit(principal(), spec, idempotency_key=key)
    record = evaluation_record(
        repository, dataset, model, run.run_id, reference_set_id=reference_set_id, metrics=metrics
    )
    if report is not None:
        record = record.model_copy(update={"report": report})
    repository.complete_evaluation(run.run_id, claim(repository, run.run_id), record)
    return record


def test_validation_reuses_concurrent_requests_and_binds_keys_to_their_attempt(
    repository: AdminRepository,
) -> None:
    dataset, model = trained(repository)
    spec = EvaluationSpec(
        model_version_id=model.model_version_id,
        dataset_id=dataset.dataset_id,
        reference_set_id="references-validation",
    )

    def submit(key: str) -> UUID:
        return repository.submit(principal(), spec, idempotency_key=key, max_pending=1).run_id

    keys = [f"validation-{n}" for n in range(6)]
    with ThreadPoolExecutor(max_workers=len(keys)) as pool:
        run_ids = set(pool.map(submit, keys))
    assert len(run_ids) == 1
    run_id = run_ids.pop()
    assert len(repository.list_runs(principal(), kind="evaluation")) == 1
    with repository.database.connection() as connection:
        assert connection.execute(
            "SELECT count(*) FROM regimex_deliveries WHERE operation_id=%s", (run_id,)
        ).fetchone() == (1,)
    token = claim(repository, run_id)
    assert submit("while-running") == run_id
    repository.database.cancel_operation(principal(), run_id)
    assert submit("while-cancelling") == run_id
    failure = OperationFailure(code="invalid_data", message="Invalid validation data.")
    assert repository.database.fail_operation(run_id, token, failure).state == "cancelled"
    assert submit("while-running") == run_id
    retry = submit("retry")
    assert retry != run_id
    token = claim(repository, retry)
    assert repository.database.fail_operation(retry, token, failure).state == "failed"
    assert submit("retry") == retry
    last = submit("another-attempt")
    assert last not in {run_id, retry}
    with pytest.raises(Conflict, match="idempotency"):
        repository.submit(
            principal(),
            spec.model_copy(update={"reference_set_id": "other"}),
            idempotency_key="while-running",
        )
    with pytest.raises(NotFound):
        repository.submit(principal("another-owner"), spec, idempotency_key="while-running")


def test_old_validation_duplicates_choose_the_earliest_successful_run(
    repository: AdminRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, model = trained(repository)
    spec = EvaluationSpec(
        model_version_id=model.model_version_id,
        dataset_id=dataset.dataset_id,
        reference_set_id="references-validation",
    )
    # Simulate independently submitted evaluations from before run reuse.
    with monkeypatch.context() as old:
        old.setattr(repository, "_reuse_validation", lambda *args: None)
        pending = repository.submit(principal(), spec, idempotency_key="first")
        first_success = evaluated(repository, dataset, model, key="second")
        last_success = evaluated(repository, dataset, model, key="third")
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_admin_runs SET "
            "request=(request::jsonb-'benchmark_id'-'partition')::json "
            "WHERE operation_id=%s",
            (first_success.run_id,),
        )
    assert (
        repository.submit(principal(), spec, idempotency_key="new").run_id == first_success.run_id
    )
    assert repository.submit(principal(), spec, idempotency_key="first").run_id == pending.run_id
    (training,) = repository.list_runs(principal(), kind="training")
    assert isinstance(training.spec, TrainingSpec)
    assert repository.saved_validation_identity(principal(), training.spec) == (
        first_success.run_id,
        first_success.report.sha256,
    )
    actions = repository.list_runs(principal(), training=training.spec)
    assert {row.run_id for row in actions} == {
        first_success.run_id,
        last_success.run_id,
        pending.run_id,
    }
    assert repository.list_runs(principal("other"), training=training.spec) == ()
    assert repository.list_runs(principal(), training=training.spec, limit=1, offset=1) == (
        actions[1],
    )
    assert (
        repository.submit(principal(), spec, idempotency_key="third").run_id == last_success.run_id
    )


@pytest.mark.parametrize("field", ["model_version_id", "dataset_id", "reference_set_id"])
def test_evaluation_reads_reject_changed_request_identity(
    repository: AdminRepository, field: str
) -> None:
    owner = principal()
    dataset, model = trained(repository)
    evaluation = evaluated(repository, dataset, model)
    (training,) = repository.list_runs(owner, kind="training")
    assert isinstance(training.spec, TrainingSpec)
    with repository.database.connection() as connection:
        connection.execute(
            """
            UPDATE regimex_admin_runs
            SET request = (request::jsonb || %s::jsonb)::json
            WHERE operation_id = %s
            """,
            (json.dumps({field: "different"}), evaluation.run_id),
        )
    with pytest.raises(Conflict, match="evaluation request"):
        repository.list_runs(owner, training=training.spec)
    with pytest.raises(Conflict, match="evaluation request"):
        repository.get_run(owner, evaluation.run_id)
    with pytest.raises(Conflict, match="evaluation request"):
        repository.get_run_internal(evaluation.run_id)


def test_evaluation_reads_require_a_registered_request(repository: AdminRepository) -> None:
    owner = principal()
    dataset, model = trained(repository)
    spec = EvaluationSpec(
        model_version_id=model.model_version_id,
        dataset_id=dataset.dataset_id,
        reference_set_id="references-validation",
    )
    run = repository.submit(owner, spec, idempotency_key="missing-request")
    with repository.database.connection() as connection:
        connection.execute(
            "DELETE FROM regimex_evaluation_requests WHERE operation_id = %s", (run.run_id,)
        )
    with pytest.raises(Conflict, match="evaluation request"):
        repository.list_runs(owner, kind="evaluation")
    with pytest.raises(Conflict, match="evaluation request"):
        repository.get_run_internal(run.run_id)


def test_evaluation_preserves_large_per_experiment_metrics(repository: AdminRepository) -> None:
    dataset, model = trained(repository)
    metrics: dict[str, JsonValue] = {
        "experiment_count": 192,
        "segment_macro_f1": 0.75,
        "point_macro_f1": 0.875,
        "experiment_statistics": [
            {
                "experiment_id": f"experiment-{index:04d}",
                "reference_grid_sha256": hashlib.sha256(str(index).encode()).hexdigest(),
                "segment_counts": [[2, 0, 0], [3, 1, 1], [1, 1, 1]],
                "point_counts": [[32, 0, 0], [64, 16, 16], [32, 16, 16]],
                "boundary_counts": [3, 1, 1],
                "typed_boundary_counts": [3, 2, 2],
                "typed_boundary_lags": [-2, 0, 2],
                "segment_macro_f1": 0.75,
                "point_macro_f1": 0.875,
                "boundary_f1": 0.75,
                "typed_boundary_f1": 0.6,
            }
            for index in range(192)
        ],
    }
    expected = json_bytes(metrics)
    assert 64 * 1024 < len(expected) < 16 * 1024 * 1024
    record = evaluated(repository, dataset, model, metrics=metrics)
    saved = repository.get_evaluation(principal(), record.run_id)
    assert json_bytes(saved.metrics) == expected
    assert repository.evaluation_report_object(principal(), record.run_id) == saved.report
    with pytest.raises(NotFound):
        repository.evaluation_report_object(principal("other"), record.run_id)
    with pytest.raises(Forbidden):
        repository.evaluation_report_object(principal(admin=False), record.run_id)
    assert repository.get_run(principal(), record.run_id).operation.state == "succeeded"
    assert repository.database.get_active_model() is None


def test_oversized_evaluation_metrics_or_report_cannot_commit(repository: AdminRepository) -> None:
    dataset, model = trained(repository)
    other = reference_record(dataset, "validation", "other-validation")
    repository.add_reference_set(principal(), other)
    previous = evaluated(
        repository, dataset, model, reference_set_id=other.references.reference_set_id
    )
    spec = EvaluationSpec(
        model_version_id=model.model_version_id,
        dataset_id=dataset.dataset_id,
        reference_set_id="references-validation",
    )
    run = repository.submit(principal(), spec, idempotency_key="oversized-evaluation")
    token = claim(repository, run.run_id)
    metrics: dict[str, JsonValue] = {"details": "x" * (16 * 1024 * 1024)}
    record = evaluation_record(repository, dataset, model, run.run_id, metrics=metrics)
    with pytest.raises(CapacityExceeded, match=r"Evaluation metrics.*16777216"):
        repository.complete_evaluation(run.run_id, token, record)
    oversized_report = record.report.model_copy(update={"size_bytes": 16 * 1024**2 + 1})
    with pytest.raises(CapacityExceeded, match="evaluation report exceeds"):
        repository.complete_evaluation(
            run.run_id, token, record.model_copy(update={"metrics": {}, "report": oversized_report})
        )
    assert repository.get_run(principal(), run.run_id).operation.state == "running"
    with pytest.raises(NotFound):
        repository.get_evaluation(principal(), run.run_id)
    assert repository.get_evaluation(principal(), previous.run_id) == previous
    with repository.database.connection() as connection:
        assert (
            connection.execute(
                "SELECT 1 FROM regimex_objects WHERE object_key=%s", (record.report.key,)
            ).fetchone()
            is None
        )


def test_generation_rejects_a_copied_boolean_seed_before_reserving_the_key(
    repository: AdminRepository,
) -> None:
    plan = RawGenerationPlan(seed=1, experiment_count=3, step_count=64)
    spec = GenerationSpec(dataset_id="checked-seed", plan=plan)
    invalid = spec.model_copy(update={"plan": plan.model_copy(update={"seed": True})})
    with pytest.raises(ValueError, match="seed"):
        repository.submit(principal(), invalid, idempotency_key="generation")
    assert repository.submit(principal(), spec, idempotency_key="generation").spec == spec


def test_administrative_requests_and_run_outputs_keep_small_bound(
    repository: AdminRepository,
) -> None:
    _, spec = ready_training(repository)
    oversized = spec.model_copy(update={"parameters": {"description": "x" * (64 * 1024)}})
    with pytest.raises(CapacityExceeded, match=r"Administrative metadata.*65536"):
        repository.submit(principal(), oversized, idempotency_key="oversized-request")
    run = repository.submit(principal(), spec, idempotency_key="small-request")
    token = claim(repository, run.run_id)
    with (
        pytest.raises(CapacityExceeded, match=r"Administrative metadata.*65536"),
        repository._active_run(run.run_id, token, "training") as (connection, active),
    ):
        repository._finish(connection, active, token, {"details": "x" * (64 * 1024)})
    saved = repository.get_run(principal(), run.run_id)
    assert saved.operation.state == "running" and saved.output is None


def test_numeric_requests_documents_metrics_and_output_preserve_identity(
    repository: AdminRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.market_config import MarketConfig, ParticipantProfile

    profile = AnalysisConfig(boundary_penalty=1e20, decoder_switch_penalty=-0.0)
    monkeypatch.setattr(sys.modules[__name__], "PROFILE", profile)
    generation = GenerationSpec(
        dataset_id="dataset-1",
        plan=RawGenerationPlan(
            seed=8,
            experiment_count=3,
            step_count=64,
            market=MarketConfig(profiles=(ParticipantProfile(cash=-0.0),)),
        ),
    )
    dataset, snapshots, bindings = dataset_records(generation=generation)
    generation_run = repository.submit(principal(), generation, idempotency_key="numeric-raw")
    repository.complete_generation(
        generation_run.run_id,
        claim(repository, generation_run.run_id),
        dataset=dataset,
        snapshots=snapshots,
        bindings=bindings,
    )
    stored = repository.get_dataset(principal(), dataset.dataset_id)
    assert json_bytes(stored.model_dump(mode="json")) == json_bytes(dataset.model_dump(mode="json"))
    for partition in ("train", "validation"):
        references = reference_record(dataset, partition)
        repository.add_reference_set(principal(), references)
        actual = repository.get_reference_set(principal(), references.references.reference_set_id)
        assert json_bytes(actual.model_dump(mode="json")) == json_bytes(
            references.model_dump(mode="json")
        )
    spec = TrainingSpec(
        dataset_id=dataset.dataset_id,
        labels_reference_set_id="references-train",
        validation_reference_set_id="references-validation",
        model_version_id="numeric-candidate",
        architecture_id="baseline",
        parameters={"regularization": [1e20], "context_sizes": [4]},
        policy=TrainingPolicy(optimizer="lbfgs", seeds=(11,), weight_decay=-0.0),
        training_runtime=TrainingRuntime(threads=1),
        inference_runtime=InferenceRuntime(threads=1),
        analysis_profile_id="numeric-fixture",
        build_id="repository-fixture",
    )
    run = repository.submit(principal(), spec, idempotency_key="numeric-training")
    saved = repository.get_run(principal(), run.run_id)
    assert json_bytes(saved.spec.model_dump(mode="json")) == json_bytes(
        spec.model_dump(mode="json")
    )
    model = candidate(spec)
    repository.complete_training(
        run.run_id,
        claim(repository, run.run_id),
        model,
        metrics=training_metrics(spec),
        versions=TRAINING_VERSIONS,
    )
    record = evaluated(repository, dataset, model, metrics={"zero": -0.0, "large": 1e20})
    assert json_bytes(repository.get_evaluation(principal(), record.run_id).metrics) == json_bytes(
        record.metrics
    )
    # The fenced output contract permits arbitrary bounded JSON values, even
    # though the present model lifecycle returns mostly identifiers and hashes.
    output_run = repository.submit(
        principal(),
        GenerationSpec(
            dataset_id="numeric-output",
            plan=RawGenerationPlan(seed=9, experiment_count=3, step_count=64),
        ),
        idempotency_key="numeric-output",
    )
    token = claim(repository, output_run.run_id)
    with repository._active_run(output_run.run_id, token, "generation") as (connection, active):
        repository._finish(connection, active, token, {"zero": -0.0, "large": 1e20})
    assert json_bytes(repository.get_run(principal(), output_run.run_id).output) == json_bytes(
        {"zero": -0.0, "large": 1e20}
    )


def test_operation_contract_accepts_only_current_version() -> None:
    now = datetime.now(UTC)
    common = {
        "operation_id": uuid4(),
        "owner_id": "admin",
        "resource_id": "fixture",
        "request_sha256": "a" * 64,
        "idempotency_key": "fixture",
        "created_at": now,
        "updated_at": now,
    }
    for kind in ("generation", "training", "evaluation", "reference", "publication"):
        operation = Operation.model_validate({**common, "kind": kind})
        assert operation.version == "1.2"
        assert Operation.model_validate_json(operation.model_dump_json()) == operation
        for version in ("1.0", "1.1"):
            with pytest.raises(ValidationError, match=r"1\.2"):
                Operation.model_validate({**common, "kind": kind, "version": version})
    with pytest.raises(ValidationError, match="kind"):
        Operation.model_validate({**common, "kind": "report"})


def test_initial_schema_rejects_unknown_kinds_and_preserves_unsupported_contracts(
    repository: AdminRepository,
) -> None:
    import psycopg

    from regimex.service_contracts import UnsupportedContract

    database = repository.database
    now = datetime.now(UTC)
    operation = Operation(
        operation_id=uuid4(),
        owner_id="operator",
        kind="generation",
        resource_id="dataset",
        request_sha256="a" * 64,
        idempotency_key="unsupported-contract",
        created_at=now,
        updated_at=now,
    )
    unsupported = {**operation.model_dump(mode="json"), "version": "unsupported"}
    statement = (
        "INSERT INTO regimex_operations (operation_id,owner_id,kind,"
        "idempotency_key,request_sha256,state,document) VALUES (%s,%s,%s,%s,%s,%s,%s)"
    )
    arguments = (
        operation.operation_id,
        operation.owner_id,
        operation.kind,
        operation.idempotency_key,
        operation.request_sha256,
        operation.state,
        psycopg.types.json.Jsonb(unsupported),
    )
    with pytest.raises(psycopg.errors.CheckViolation), database.connection() as connection:
        connection.execute(statement, (*arguments[:2], "report", *arguments[3:]))
    with database.connection() as connection:
        connection.execute(statement, arguments)
    database.migrate()
    assert database.readiness()
    with pytest.raises(UnsupportedContract):
        database.get_operation(principal(operation.owner_id), operation.operation_id)
    with database.connection() as connection:
        row = connection.execute(
            "SELECT document FROM regimex_operations WHERE operation_id=%s",
            (operation.operation_id,),
        ).fetchone()
        assert row == (unsupported,)


def test_dataset_bindings_identity_and_role_owner_checks(repository: AdminRepository) -> None:
    record, snapshots, bindings = dataset_records()
    for snapshot in snapshots:
        repository.database.add_snapshot(snapshot)
    assert repository.get_binding(principal(), snapshots[0].snapshot_id) is None
    with pytest.raises(NotFound):
        repository.add_dataset(principal(), record)
    assert repository.list_datasets(principal()) == ()
    stored = repository.add_dataset(principal(), record, bindings=bindings)
    assert repository.add_dataset(principal(), record) == stored
    assert repository.get_dataset(principal(), record.dataset_id) == stored
    assert repository.list_datasets(principal(), offset=1) == ()
    with pytest.raises(Forbidden):
        repository.get_dataset(principal(admin=False), record.dataset_id)
    with pytest.raises(NotFound):
        repository.get_dataset(principal("different-admin"), record.dataset_id)
    with pytest.raises(Conflict, match="binding"):
        repository.add_binding(
            principal(), bindings[0].model_copy(update={"source_namespace": "another"})
        )


def test_dataset_members_cannot_forge_stored_export_identity(repository: AdminRepository) -> None:
    record, snapshots, bindings = dataset_records()
    for snapshot in snapshots:
        repository.database.add_snapshot(snapshot)
    changed = record.manifest.members[0].model_copy(update={"export_sha256": "f" * 64})
    manifest = seal_dataset(record.dataset_id, (changed, *record.manifest.members[1:]))
    with pytest.raises(Conflict, match="membership"):
        repository.add_dataset(
            principal(), record.model_copy(update={"manifest": manifest}), bindings=bindings
        )
    assert repository.list_datasets(principal()) == ()


def test_reference_sets_are_independent_immutable_and_test_access_is_closed(
    repository: AdminRepository,
) -> None:
    dataset = admitted_dataset(repository)
    for partition in ("train", "validation", "test"):
        record = reference_record(dataset, partition)
        assert repository.add_reference_set(principal(), record) == record
        assert repository.add_reference_set(principal(), record) == record
    assert len(repository.list_reference_sets(principal())) == 2
    assert len(repository.list_reference_sets(principal(), allow_test=True)) == 3
    assert repository.list_reference_sets(principal(), dataset_id=dataset.dataset_id) == (
        repository.get_reference_set(principal(), "references-train"),
        repository.get_reference_set(principal(), "references-validation"),
    )
    with pytest.raises(NotFound):
        repository.list_reference_sets(principal("other"), dataset_id=dataset.dataset_id)
    with pytest.raises(NotFound):
        repository.list_reference_sets(principal(), dataset_id="absent")
    with pytest.raises(Forbidden, match="benchmark"):
        repository.get_reference_set(principal(), "references-test")
    assert (
        repository.get_reference_set(
            principal(), "references-test", allow_test=True
        ).references.partition
        == "test"
    )
    with pytest.raises(Forbidden):
        repository.get_reference_set(principal(admin=False), "references-test", allow_test=True)
    with pytest.raises(NotFound):
        repository.get_reference_set(principal("different-admin"), "references-train")


@pytest.mark.parametrize("kind", ["dataset", "reference", "model"])
def test_import_and_job_cannot_both_claim_one_catalog_identity(
    repository: AdminRepository, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    from psycopg.errors import LockNotAvailable

    database = repository.database
    admin = principal()
    spec: GenerationSpec | ReferenceGenerationSpec | TrainingSpec
    import_resource: Callable[[], object]
    if kind == "dataset":
        record, snapshots, bindings = dataset_records()
        for snapshot in snapshots:
            database.add_snapshot(snapshot)
        import_resource = partial(repository.add_dataset, admin, record, bindings=bindings)
        spec = GenerationSpec(
            dataset_id=record.dataset_id,
            plan=RawGenerationPlan(seed=1, experiment_count=3, step_count=64),
        )
    elif kind == "reference":
        dataset = admitted_dataset(repository)
        references = reference_record(dataset, "train")
        import_resource = partial(repository.add_reference_set, admin, references)
        spec = ReferenceGenerationSpec(
            dataset_id=dataset.dataset_id,
            reference_set_id=references.references.reference_set_id,
            partition="train",
        )
    else:
        _, spec = ready_training(repository)
        import_resource = partial(database.register_model, admin, candidate(spec))

    # Hold the import open to exercise the interval before its row is visible.
    with database.connection() as importing:
        with monkeypatch.context() as patch:
            patch.setattr(database, "connection", lambda: nullcontext(importing))
            registered = import_resource()
        with pytest.raises(LockNotAvailable), database.connection() as submitting:
            submitting.execute("SET LOCAL lock_timeout = '250ms'")
            with monkeypatch.context() as patch:
                patch.setattr(database, "connection", lambda: nullcontext(submitting))
                repository.submit(admin, spec, idempotency_key="generation")

    with pytest.raises(Conflict, match="requires a new immutable"):
        repository.submit(admin, spec, idempotency_key="generation")
    assert repository.list_runs(admin) == ()
    # An older installation can already have both an import and a reservation.
    with monkeypatch.context() as patch:
        patch.setattr(repository, "_validate_spec", lambda *_: None)
        repository.submit(admin, spec, idempotency_key="old-reservation")
    assert import_resource() == registered


def test_previous_reference_policy_returns_private_conflict_without_rewriting(
    repository: AdminRepository, tmp_path: Path
) -> None:
    from fastapi.testclient import TestClient
    from psycopg.types.json import Json
    from pydantic import SecretStr

    from regimex.api import create_app
    from regimex.application.admin_service import AdminService
    from regimex.application.service import AnalysisService
    from regimex.data_catalog import content_hash
    from regimex.infrastructure.object_store import LocalObjectStore
    from regimex.model_registry import ArchitectureRegistry
    from regimex.service_contracts import UnsupportedContract
    from regimex.service_settings import ServiceSettings

    dataset = admitted_dataset(repository)
    historical = {}
    with repository.database.connection() as connection:
        for partition in ("train", "test"):
            record = reference_record(dataset, partition)
            document = record.model_dump(mode="json")
            references = document["references"]
            references["policy"] = "retrospective-directions/1.0"
            references["content_sha256"] = content_hash(
                {key: value for key, value in references.items() if key != "content_sha256"}
            )
            historical[references["reference_set_id"]] = document
            # Insert the historical fixture without weakening immutable-update guards.
            connection.execute(
                "INSERT INTO regimex_reference_sets "
                "(reference_set_id,owner_id,dataset_id,partition,content_sha256,document) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                (
                    references["reference_set_id"],
                    record.owner_id,
                    record.dataset_id,
                    partition,
                    references["content_sha256"],
                    Json(document),
                ),
            )
    with pytest.raises(UnsupportedContract):
        repository.get_reference_set(principal(), "references-test", allow_test=True)

    settings = ServiceSettings(
        database_dsn=SecretStr(repository.database._dsn),
        database_schema=repository.database.schema,
        object_root=tmp_path / "objects",
        work_root=tmp_path / "work",
    )
    analysis = AnalysisService(
        repository.database,
        LocalObjectStore(
            settings.object_root, max_object_bytes=1024**2, max_total_bytes=4 * 1024**2
        ),
        ArchitectureRegistry.discover(),
        settings.work_root,
    )
    administration = AdminService(analysis, repository, settings)
    tokens = {
        "owner": repository.database.create_token("administrator", "admin"),
        "other": repository.database.create_token("other-administrator", "admin"),
        "user": repository.database.create_token("administrator", "user"),
    }
    with TestClient(create_app(analysis, admin_service=administration)) as client:
        for partition in ("train", "test"):
            for suffix in ("", "/manifest", "/annotations"):
                route = f"/api/v1/catalog/reference-sets{suffix}"
                for identity, expected in (
                    ("owner", 409 if partition == "train" else 403),
                    ("other", 404),
                    ("user", 403),
                ):
                    response = client.get(
                        route,
                        params={"reference_set_id": f"references-{partition}"},
                        headers={"Authorization": f"Bearer {tokens[identity]}"},
                    )
                    assert response.status_code == expected
                    assert response.headers["Cache-Control"] == "private, no-store"
                    if expected == 409:
                        assert response.json()["error"]["code"] == "unsupported_contract"
                    assert "retrospective-directions" not in response.text
        response = client.get(
            "/api/v1/reference-sets", headers={"Authorization": f"Bearer {tokens['owner']}"}
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "unsupported_contract"
        response = client.get(
            "/api/v1/reference-sets", headers={"Authorization": f"Bearer {tokens['other']}"}
        )
        assert response.status_code == 200 and response.json()["items"] == []
    with repository.database.connection() as connection:
        rows = connection.execute(
            "SELECT reference_set_id,document FROM regimex_reference_sets ORDER BY reference_set_id"
        ).fetchall()
    assert {identifier: document for identifier, document in rows} == historical


def test_queue_and_admin_intake_rollback_share_one_connection(
    repository: AdminRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = repository.database._enqueue

    def fail_after_enqueue(connection: Connection, operation: Operation) -> Never:
        original(connection, operation)
        raise RuntimeError("Crash after queue insertion")

    monkeypatch.setattr(repository.database, "_enqueue", fail_after_enqueue)
    spec = GenerationSpec(
        dataset_id="generation", plan=RawGenerationPlan(seed=1, experiment_count=3, step_count=64)
    )
    with pytest.raises(RuntimeError, match="Crash"):
        repository.submit(principal(), spec, idempotency_key="rolled-back")
    with repository.database.connection() as connection:
        for table in (
            "regimex_operations",
            "regimex_admin_runs",
            "regimex_generation_targets",
            "regimex_deliveries",
            "procrastinate_jobs",
        ):
            assert connection.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)


def test_admin_intake_idempotency_preserves_allocated_ids_and_ownership(
    repository: AdminRepository,
) -> None:
    spec = GenerationSpec(
        dataset_id="first", plan=RawGenerationPlan(seed=1, experiment_count=3, step_count=64)
    )
    run = repository.submit(principal(), spec, idempotency_key="key", request_sha256="a" * 64)
    replay = repository.submit(
        principal(),
        spec.model_copy(update={"dataset_id": "allocated-again"}),
        idempotency_key="key",
        request_sha256="a" * 64,
    )
    assert replay == run
    assert repository.find_replay(principal(), "generation", "key", "a" * 64) == run
    with pytest.raises(Conflict, match="idempotency"):
        repository.find_replay(principal(), "generation", "key", "b" * 64)
    with pytest.raises(NotFound):
        repository.get_run(principal("other-admin"), run.run_id)
    with pytest.raises(Forbidden):
        repository.get_run(principal(admin=False), run.run_id)
    with pytest.raises(NotFound):
        repository.database.get_operation(principal(admin=False), run.run_id)
    with repository.database.connection() as connection:
        row = connection.execute(
            "SELECT queue_name,task_name,args FROM procrastinate_jobs"
        ).fetchone()
    assert row == ("admin", "regimex.admin", {"operation_id": str(run.run_id)})


def test_admin_pending_quota_is_serialized_across_concurrent_keys(
    repository: AdminRepository,
) -> None:
    def submit(index: int) -> str:
        try:
            repository.submit(
                principal(),
                GenerationSpec(
                    dataset_id=f"dataset-{index}",
                    plan=RawGenerationPlan(seed=index, experiment_count=3, step_count=64),
                ),
                idempotency_key=f"key-{index}",
                max_pending=1,
            )
            return "accepted"
        except CapacityExceeded:
            return "capacity"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(submit, (0, 1))) == ["accepted", "capacity"]


def test_cancelled_generation_cannot_expose_snapshots_or_dataset(
    repository: AdminRepository,
) -> None:
    spec = GenerationSpec(
        dataset_id="generated", plan=RawGenerationPlan(seed=1, experiment_count=3, step_count=64)
    )
    run = repository.submit(principal(), spec, idempotency_key="generation")
    token = claim(repository, run.run_id)
    repository.database.cancel_operation(principal(), run.run_id)
    record, snapshots, bindings = dataset_records("generated", generation=spec)
    with pytest.raises(StaleAttempt):
        repository.complete_generation(
            run.run_id, token, dataset=record, snapshots=snapshots, bindings=bindings
        )
    assert repository.get_run(principal(), run.run_id).operation.state == "cancelled"
    assert repository.list_datasets(principal()) == ()
    assert repository.database.list_snapshots(principal()) == ()


def _start_preparation(
    repository: AdminRepository, owner: str, *, steps: int = 64
) -> PreparationView:
    from regimex.infrastructure.preparation_repository import PreparationRepository
    from regimex.preparation import PreparationRequest

    return PreparationRepository(repository).start(
        principal(owner),
        uuid4(),
        PreparationRequest(development=3, final=3, steps=steps),
        launch_source=None,
        max_experiments=3,
        max_pending=1,
    )


def test_preparation_does_not_adopt_standalone_jobs_by_key(repository: AdminRepository) -> None:
    from regimex.infrastructure.preparation_repository import PreparationRepository
    from regimex.preparation import PreparationRequest

    preparations = PreparationRepository(repository)
    owner = principal()
    preparation = uuid4()
    request = PreparationRequest(development=3, final=3, steps=64)
    standalone = repository.submit(
        owner,
        GenerationSpec(
            dataset_id="standalone",
            plan=RawGenerationPlan(seed=42, experiment_count=3, step_count=64),
        ),
        idempotency_key=f"{preparation}:development:0",
    )

    def submit(capacity: int) -> PreparationView:
        return preparations.start(
            owner, preparation, request, launch_source=None, max_experiments=3, max_pending=capacity
        )

    with pytest.raises(CapacityExceeded):
        submit(1)
    assert preparations.list(owner, 10, 0).items == ()
    saved = submit(2)
    assert saved.operation_id != standalone.run_id
    assert submit(1) == saved
    assert repository.get_run_internal(standalone.run_id) == standalone
    new = repository.get_run_internal(saved.operation_id)
    assert isinstance(new.spec, GenerationSpec) and new.spec.dataset_id != "standalone"
    assert UUID(new.operation.idempotency_key).version == 4


def _publish_preparation_dataset(
    repository: AdminRepository, run: AdminRunRecord, token: UUID
) -> None:
    assert isinstance(run.spec, GenerationSpec)
    record, snapshots, bindings = dataset_records(
        run.spec.dataset_id, owner=run.operation.owner_id, generation=run.spec
    )
    repository.complete_generation(
        run.run_id, token, dataset=record, snapshots=snapshots, bindings=bindings
    )


def _missed_preparation(
    repository: AdminRepository, monkeypatch: pytest.MonkeyPatch, owner: str
) -> PreparationView:
    from regimex.infrastructure.preparation_repository import PreparationRepository

    view = _start_preparation(repository, owner)
    run = repository.get_run_internal(view.operation_id)
    with monkeypatch.context() as old_worker:
        # A previous release published the dataset without advancing the preparation.
        old_worker.setattr(PreparationRepository, "advance", lambda *_: None)
        _publish_preparation_dataset(repository, run, claim(repository, run.run_id))
    return view


def test_preparation_rejects_a_changed_seed_before_publishing_the_dataset(
    repository: AdminRepository,
) -> None:
    from psycopg.types.json import Jsonb

    view = _start_preparation(repository, "current")
    run = repository.get_run_internal(view.operation_id)
    assert isinstance(run.spec, GenerationSpec)
    token = claim(repository, run.run_id)
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_training_preparations SET plan=jsonb_set(plan,'{development_seed}',%s) "
            "WHERE operation_id=%s",
            (Jsonb(run.spec.plan.seed ^ 1), run.run_id),
        )
    with pytest.raises(Conflict, match="settings"):
        _publish_preparation_dataset(repository, run, token)
    assert repository.get_run_internal(run.run_id).operation.state == "running"
    assert repository.list_datasets(principal("current")) == ()
    assert repository.database.list_snapshots(principal("current")) == ()


@pytest.mark.parametrize(
    "change",
    [
        {"version": "future"},
        {"request_sha256": "private-digest"},
        {"owner_id": "private-owner"},
        {"resource_id": "private-run"},
    ],
    ids=["future-version", "malformed", "owner-mismatch", "run-mismatch"],
)
def test_preparation_recovery_skips_invalid_and_unsupported_operations(
    repository: AdminRepository,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    change: dict[str, str],
) -> None:
    from psycopg.types.json import Jsonb

    from regimex.infrastructure.preparation_repository import PreparationRepository

    preparations = PreparationRepository(repository)
    skipped = _missed_preparation(repository, monkeypatch, "skipped")
    current = _missed_preparation(repository, monkeypatch, "current")
    with repository.database.connection() as connection:
        original = connection.execute(
            "UPDATE regimex_operations SET document=document || %s "
            "WHERE operation_id=%s RETURNING document,state",
            (Jsonb(change), skipped.operation_id),
        ).fetchone()
        assert original is not None
    # A skipped operation at the front of a full batch must not starve the next owner.
    assert preparations.recover(1, limit=1) == 1
    errors = [record for record in caplog.records if record.name == "regimex.recovery"]
    if "version" in change:
        assert not errors
    else:
        (error,) = errors
        assert getattr(error, "action", None) == "invalid_operation"
        assert getattr(error, "operation_id", None) == str(skipped.operation_id)
        assert error.exc_info is None
        assert "private-" not in caplog.text
    assert preparations.recover(1) == 0
    advanced = preparations.get(principal("current"), current.preparation_id)
    assert (advanced.stage, advanced.state) == ("final", "queued")
    with repository.database.connection() as connection:
        assert connection.execute(
            "SELECT p.operation_id,p.stage,p.outputs,o.document,o.state "
            "FROM regimex_training_preparations p JOIN regimex_operations o USING (operation_id) "
            "WHERE p.preparation_id=%s",
            (skipped.preparation_id,),
        ).fetchone() == (skipped.operation_id, "development", {}, *original)


@pytest.mark.parametrize(
    "damage", ["other-plan", "wrong-stage", "missing-output", "extra-output", "outputs", "plan"]
)
def test_preparation_recovery_checks_the_plan_and_completed_stages(
    repository: AdminRepository,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    damage: str,
) -> None:
    from psycopg.types.json import Jsonb

    from regimex.infrastructure.preparation_repository import PreparationRepository

    preparations = PreparationRepository(repository)
    owner = principal("skipped")
    skipped = _missed_preparation(repository, monkeypatch, owner.owner_id)
    current = _missed_preparation(repository, monkeypatch, "current")
    run = repository.get_run_internal(skipped.operation_id)
    assert isinstance(run.spec, GenerationSpec)
    plan_operation_id = skipped.operation_id
    if damage == "other-plan":
        other = _start_preparation(repository, owner.owner_id, steps=96)
        repository.database.cancel_operation(owner, other.operation_id)
        plan_operation_id = other.operation_id
    with repository.database.connection() as connection:
        row = connection.execute(
            "SELECT plan FROM regimex_training_preparations WHERE operation_id=%s",
            (plan_operation_id,),
        ).fetchone()
        assert row is not None
        plan = {} if damage == "plan" else row[0]
        stage = "development"
        outputs: object = {}
        if damage == "wrong-stage":
            stage = "final"
            outputs = {"development": run.spec.dataset_id}
        elif damage == "missing-output":
            stage = "final"
        elif damage == "extra-output":
            outputs = {"test": "private-reference"}
        elif damage == "outputs":
            outputs = {"train": {"private-key": True}}
        original = connection.execute(
            "UPDATE regimex_training_preparations SET plan=%s,stage=%s,outputs=%s "
            "WHERE operation_id=%s RETURNING *",
            (Jsonb(plan), stage, Jsonb(outputs), skipped.operation_id),
        ).fetchone()
        assert original is not None
    if damage in {"plan", "outputs"}:
        with pytest.raises(Conflict) as error:
            preparations.get(owner, skipped.preparation_id)
        assert "private-" not in str(error.value)
    assert preparations.recover(1, limit=1) == 1
    assert preparations.get(principal("current"), current.preparation_id).stage == "final"
    assert any(
        getattr(record, "action", None) == "invalid_operation"
        and getattr(record, "operation_id", None) == str(skipped.operation_id)
        for record in caplog.records
    )
    assert "private-" not in caplog.text
    with repository.database.connection() as connection:
        assert (
            connection.execute(
                "SELECT * FROM regimex_training_preparations WHERE operation_id=%s",
                (skipped.operation_id,),
            ).fetchone()
            == original
        )


def test_preparation_recovery_rolls_back_and_reports_advance_conflicts(
    repository: AdminRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.infrastructure.preparation_repository import PreparationRepository

    view = _missed_preparation(repository, monkeypatch, "current")
    preparations = PreparationRepository(repository)
    enqueue = repository.database._enqueue

    def fail_after_enqueue(connection: Connection, operation: Operation) -> Never:
        enqueue(connection, operation)
        raise Conflict("Conflict after enqueue")

    with monkeypatch.context() as failure:
        failure.setattr(repository.database, "_enqueue", fail_after_enqueue)
        with pytest.raises(Conflict, match="after enqueue"):
            preparations.recover(1)
    retained = preparations.get(principal("current"), view.preparation_id)
    assert retained.operation_id == view.operation_id
    assert preparations.recover(1) == 1


def test_recovered_generation_fences_old_attempt_and_commits_all_effects_once(
    repository: AdminRepository,
) -> None:
    spec = GenerationSpec(
        dataset_id="generated", plan=RawGenerationPlan(seed=1, experiment_count=3, step_count=64)
    )
    run = repository.submit(principal(), spec, idempotency_key="generation")
    old_token = claim(repository, run.run_id)
    repository.database.recover_operations(stale_after=timedelta())
    new_token = claim(repository, run.run_id)
    record, snapshots, bindings = dataset_records("generated", generation=spec)
    with pytest.raises(StaleAttempt):
        repository.complete_generation(
            run.run_id, old_token, dataset=record, snapshots=snapshots, bindings=bindings
        )
    assert (
        repository.complete_generation(
            run.run_id, new_token, dataset=record, snapshots=snapshots, bindings=bindings
        ).operation.state
        == "succeeded"
    )
    assert repository.database.claim_operation(run.run_id) is None
    assert len(repository.database.list_snapshots(principal())) == 3
    assert len(repository.list_datasets(principal())) == 1


def test_generation_resources_and_operation_rollback_together(
    repository: AdminRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = GenerationSpec(
        dataset_id="generated", plan=RawGenerationPlan(seed=1, experiment_count=3, step_count=64)
    )
    run = repository.submit(principal(), spec, idempotency_key="generation")
    token = claim(repository, run.run_id)
    record, snapshots, bindings = dataset_records("generated", generation=spec)

    def crash(*_args: object, **_kwargs: object) -> Never:
        raise RuntimeError("Crash after dataset and snapshots insertion")

    with monkeypatch.context() as context:
        context.setattr(repository, "_finish", crash)
        with pytest.raises(RuntimeError, match="Crash"):
            repository.complete_generation(
                run.run_id, token, dataset=record, snapshots=snapshots, bindings=bindings
            )
    assert repository.database.list_snapshots(principal()) == ()
    assert repository.list_datasets(principal()) == ()
    assert repository.get_run(principal(), run.run_id).operation.state == "running"
    repository.complete_generation(
        run.run_id, token, dataset=record, snapshots=snapshots, bindings=bindings
    )


def test_training_rejects_partition_misuse_and_reserves_candidate_identity(
    repository: AdminRepository,
) -> None:
    _, spec = ready_training(repository)
    wrong = spec.model_copy(update={"labels_reference_set_id": "references-validation"})
    with pytest.raises(Conflict, match="separate train"):
        repository.submit(principal(), wrong, idempotency_key="wrong")
    run = repository.submit(principal(), spec, idempotency_key="training")
    with pytest.raises(Conflict, match="reserved"):
        repository.database.register_model(principal(), candidate(spec))
    with pytest.raises(Conflict, match="reserved"):
        repository.submit(principal(), spec, idempotency_key="duplicate-target")
    assert repository.get_training_run_for_model(principal(), spec.model_version_id) == run


def test_training_progress_pages_are_attempt_scoped_and_released(
    repository: AdminRepository,
) -> None:
    _, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="train")
    run_id = run.run_id
    first = claim(repository, run_id)
    points: list[dict[str, JsonValue]] = [
        {"regularization": i + 1.0, "validation_segment_macro_f1": 0.0}
        for i in range(MAX_PROGRESS_BATCH + 1)
    ]
    points[-1]["validation_interval_agreement"] = 0.17
    repository.append_training_progress(run_id, first, 1, points[:-1])
    repository.append_training_progress(run_id, first, 1, points[:-1])
    repository.append_training_progress(run_id, first, MAX_PROGRESS_BATCH + 1, points[-1:])
    page = repository.training_progress(principal(), run_id, attempt=None, after=0)
    assert page.attempt == 1 and page.cursor == MAX_PROGRESS_BATCH and page.has_more
    assert page.model_dump()["history"]["candidates"] == points[:-1]
    last = repository.training_progress(principal(), run_id, attempt=1, after=page.cursor)
    assert last.cursor == len(points) and not last.has_more
    assert last.model_dump()["history"]["candidates"] == points[-1:]
    empty = repository.training_progress(principal(), run_id, attempt=1, after=last.cursor)
    assert empty.cursor == last.cursor and not empty.history
    with pytest.raises(NotFound):
        repository.training_progress(principal("other"), run_id, attempt=None, after=0)
    with pytest.raises(Forbidden):
        repository.training_progress(principal(admin=False), run_id, attempt=None, after=0)

    retry = OperationFailure(code="infrastructure_failure", message="Unavailable", retryable=True)
    assert repository.database.fail_operation(run_id, first, retry).state == "queued"
    (diagnostic,) = repository.training_attempts(principal(), run_id)
    assert diagnostic.outcome == "retry" and diagnostic.attempt == 1 and diagnostic.failure == retry
    assert diagnostic.recorded_points == len(points)
    sampled = diagnostic.model_dump()["history"]["candidates"]
    assert len(sampled) == 256
    assert sampled[0] == points[0] and sampled[-1] == points[-1]
    with pytest.raises(NotFound):
        repository.training_attempts(principal("other"), run_id)
    with pytest.raises(Forbidden):
        repository.training_attempts(principal(admin=False), run_id)
    second = claim(repository, run_id)
    with pytest.raises(StaleAttempt):
        repository.append_training_progress(run_id, first, 1, points[:1])
    repository.append_training_progress(run_id, second, 1, points[:1])
    restarted = repository.training_progress(principal(), run_id, attempt=1, after=last.cursor)
    assert restarted.attempt == 2 and restarted.cursor == 1 and not restarted.has_more
    assert restarted.model_dump()["history"]["candidates"] == points[:1]
    fit: dict[str, JsonValue] = {
        "seed": 173,
        "trees": 40,
        "max_depth": 12,
        "validation_segment_macro_f1": 0.74,
    }
    repository.append_training_progress(run_id, second, 2, [fit])
    next_page = repository.training_progress(principal(), run_id, attempt=2, after=1)
    assert next_page.cursor == 2 and next_page.model_dump()["history"] == {"fits": [fit]}
    repository.complete_training(
        run_id, second, candidate(spec), metrics=training_metrics(spec), versions=TRAINING_VERSIONS
    )
    assert repository.training_attempts(principal(), run_id) == (diagnostic,)
    assert not repository.training_progress(principal(), run_id, attempt=None, after=0).history
    with repository.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM regimex_training_progress").fetchone() == (
            0,
        )


@pytest.mark.parametrize("outcome", ["succeeded", "failed", "cancelled", "queued_cancel"])
def test_training_checkpoint_follows_retries_and_is_removed_on_every_terminal_path(
    repository: AdminRepository, outcome: str
) -> None:
    _, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="train")
    key = run.run_id
    first = claim(repository, key)
    recovery = repository.checkpoints
    with pytest.raises(ValueError, match="checkpoint size"):
        recovery.save(key, first, b"")
    recovery.save(key, first, b"old")
    recovery.save(key, first, b"updated")
    retry = OperationFailure(code="infrastructure_failure", message="Retry", retryable=True)
    assert repository.database.fail_operation(key, first, retry).state == "queued"
    with pytest.raises(StaleAttempt):
        recovery.save(key, first, b"late")
    if outcome == "queued_cancel":
        repository.database.cancel_operation(principal(), key)
    else:
        second = claim(repository, key)
        with pytest.raises(StaleAttempt):
            recovery.load(key, first)
        assert recovery.load(key, second) == b"updated"
        with repository.database.connection() as connection:
            connection.execute(
                "UPDATE regimex_training_checkpoints SET payload='damaged' WHERE operation_id=%s",
                (key,),
            )
        assert recovery.load(key, second) is None
        recovery.save(key, second, b"new")
        if outcome == "succeeded":
            repository.complete_training(
                key,
                second,
                candidate(spec),
                metrics=training_metrics(spec),
                versions=TRAINING_VERSIONS,
            )
        else:
            if outcome == "cancelled":
                repository.database.cancel_operation(principal(), key)
                with pytest.raises(StaleAttempt):
                    recovery.save(key, second, b"cancelled")
            failure = OperationFailure(code="invalid_data", message="Invalid fixtures")
            assert repository.database.fail_operation(key, second, failure).state == outcome
    with repository.database.connection() as connection:
        assert connection.execute(
            "SELECT count(*) FROM regimex_training_checkpoints"
        ).fetchone() == (0,)


def test_failed_attempt_retains_sparse_validation_checks(repository: AdminRepository) -> None:
    _, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="sparse-checks")
    token = claim(repository, run.run_id)
    for start in (1, 513):
        rows: list[dict[str, JsonValue]] = []
        for step in range(start, start + 512):
            point: dict[str, JsonValue] = {"seed": 11, "update": step, "training_loss": 1.0}
            if step % 4 == 0:
                point["validation_segment_macro_f1"] = 0.6
            rows.append(point)
        repository.append_training_progress(run.run_id, token, start, rows)
    failure = OperationFailure(code="capacity_limit", message="Scratch space exhausted.")
    repository.database.fail_operation(run.run_id, token, failure)
    (attempt,) = repository.training_attempts(principal(), run.run_id)
    updates = attempt.model_dump()["history"]["updates"]
    assert attempt.failure == failure and attempt.outcome == "failed"
    assert attempt.recorded_points == 1024 and len(updates) == 256
    assert (updates[0]["update"], updates[-1]["update"]) == (1, 1024)
    assert sum("validation_segment_macro_f1" in row for row in updates) > 250


def test_lost_training_deliveries_count_as_queue_time(repository: AdminRepository) -> None:
    _, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="lost-deliveries")
    for _ in range(run.operation.max_attempts):
        with repository.database.connection() as connection:
            connection.execute("UPDATE procrastinate_jobs SET status='failed'")
        (operation,) = repository.database.recover_queued_deliveries()
        assert operation.queued_duration == operation.updated_at - operation.created_at
    failed = repository.get_run(principal(), run.run_id).operation
    assert failed.state == "failed" and failed.attempt == failed.max_attempts


def test_search_migration_preserves_existing_runs_and_provisioned_connections(
    repository: AdminRepository,
) -> None:
    from regimex.infrastructure.integration_repository import IntegrationRepository

    database = repository.database
    _, spec = ready_training(repository)
    owner = principal()
    run = repository.submit(owner, spec, idempotency_key="train", display_name="Straße")
    operator, _ = database.issue_token("operator", "admin")
    database.issue_token("desk", "integration", source_namespace="東京")
    connections = IntegrationRepository(database)
    (connection,) = connections.list(operator)
    with database.connection() as sql:
        before_workspace_search(sql)
    assert not database.readiness()
    database.migrate()
    assert database.readiness()
    assert repository.list_runs(owner, kind="training", q="STRASSE") == (run,)
    assert repository.list_runs(owner, kind="training", q=spec.model_version_id) == (run,)
    assert connections.list(operator, q="東京") == (connection,)
    assert connections.list(operator, q="DESK") == (connection,)


def test_training_search_matches_architecture_picker_and_compact_run_names(
    repository: AdminRepository,
) -> None:
    owner = principal()
    _, spec = ready_training(repository)
    architectures = ("adaptive", "baseline", "tcn", "segment-moe", "routed-experts")
    for index, architecture in enumerate(architectures):
        version = f"experiment-{index}"
        repository.submit(
            owner,
            spec.model_copy(update={"architecture_id": architecture, "model_version_id": version}),
            idempotency_key=version,
        )

    def found(text: str) -> set[str]:
        rows = repository.list_runs(owner, kind="training", q=text)
        return {r.spec.architecture_id for r in rows if isinstance(r.spec, TrainingSpec)}

    assert found("Adaptive direction forest") == found("Adaptive forest") == {"adaptive"}
    assert found("Logistic baseline") == {"baseline"}
    assert found("Temporal convolutional network (TCN)") == {"tcn"}
    assert found("Segment MoE") == {"segment-moe", "routed-experts"}
    assert found("Routed TCN + Segment MoE") == found("tcn + segment moe") == {"routed-experts"}
    assert found("TCN") == {"tcn", "routed-experts"}
    assert not repository.list_runs(principal("other"), kind="training", q="forest")


def test_training_reads_verify_the_model_and_reference_reservations(
    repository: AdminRepository,
) -> None:
    owner = principal()
    _, spec = ready_training(repository)
    run = repository.submit(owner, spec, idempotency_key="reserved-model")
    assert repository.get_training_run_for_model(principal("other"), spec.model_version_id) is None
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_training_runs SET model_version_id = %s WHERE operation_id = %s",
            ("wrong-model", run.run_id),
        )
    with pytest.raises(Conflict, match="training reservation"):
        repository.get_training_run_for_model(owner, "wrong-model")
    with pytest.raises(Conflict, match="training reservation"):
        repository.get_run_internal(run.run_id)

    with repository.database.connection() as connection:
        connection.execute(
            """
            UPDATE regimex_training_runs
            SET model_version_id = %s,
                labels_reference_set_id = validation_reference_set_id,
                validation_reference_set_id = labels_reference_set_id
            WHERE operation_id = %s
            """,
            (spec.model_version_id, run.run_id),
        )
    with pytest.raises(Conflict, match="training reservation"):
        repository.list_runs(owner, kind="training")
    with pytest.raises(Conflict, match="training reservation"):
        repository.get_run(owner, run.run_id)


def test_training_search_filters_owner_and_archive_before_pagination(
    repository: AdminRepository,
) -> None:
    owner = principal()
    _, spec = ready_training(repository)

    def submit(version: str, name: str) -> UUID:
        return repository.submit(
            owner,
            spec.model_copy(update={"model_version_id": version}),
            idempotency_key=version,
            display_name=name,
        ).run_id

    first = submit("version-a", "Café Straße 50%")
    second = submit("version-b", "CAFÉ 東京")
    third = submit("version-c", "Other")

    def matches(q: str) -> list[UUID]:
        return [r.run_id for r in repository.list_runs(owner, kind="training", q=q)]

    assert matches("  CAFE\u0301  ") == [second, first]
    assert matches("STRASSE") == matches("%") == [first]
    assert matches("東京") == matches("VERSION-B") == matches(str(second).upper()) == [second]
    assert matches(spec.dataset_id) == matches("Baseline") == [third, second, first]
    assert matches("logistic") == [third, second, first]
    assert matches("_") == []
    assert [
        r.run_id for r in repository.list_runs(owner, kind="training", q="café", limit=1, offset=1)
    ] == [first]
    assert not repository.list_runs(principal("other"), kind="training", q="café")
    with pytest.raises(Forbidden):
        repository.list_runs(principal(admin=False), kind="training", q="café")

    repository.database.cancel_operation(owner, second)
    repository.set_training_archive(owner, (second,), archived=True)
    assert not repository.list_runs(owner, kind="training", q="東京", archive="active")
    assert [
        r.run_id
        for r in repository.list_runs(
            owner, kind="training", q="logistic", archive="active", limit=1, offset=1
        )
    ] == [first]
    assert [
        r.run_id for r in repository.list_runs(owner, kind="training", q="café", archive="archived")
    ] == [second]
    repository.rename_training_run(
        owner, second, DisplayNameUpdate(display_name="Evening", expected_revision=0)
    )
    assert matches("東京") == []
    assert matches("evening") == matches("Version-B") == [second]
    repository.rename_training_run(
        owner, second, DisplayNameUpdate(display_name=None, expected_revision=1)
    )
    assert matches("evening") == []
    assert matches("version-b") == [second]


def test_archive_keeps_terminal_runs_accessible_and_filters_before_pagination(
    repository: AdminRepository,
) -> None:
    owner = principal()
    _, spec = ready_training(repository)

    def submit(model: str) -> UUID:
        return repository.submit(
            owner, spec.model_copy(update={"model_version_id": model}), idempotency_key=model
        ).run_id

    succeeded = submit(spec.model_version_id)
    failed = submit("failed-model")
    cancelled = submit("cancelled-model")
    queued = submit("queued-model")
    model = candidate(spec)
    result = repository.complete_training(
        succeeded,
        claim(repository, succeeded),
        model,
        metrics=training_metrics(spec),
        versions=TRAINING_VERSIONS,
    )
    repository.database.fail_operation(
        failed, claim(repository, failed), OperationFailure(code="invalid_data", message="Bad data")
    )
    repository.database.cancel_operation(owner, cancelled)

    finished = (succeeded, failed, cancelled)
    repository.set_training_archive(owner, finished, archived=True)
    archived = repository.get_run(owner, succeeded)
    assert archived.archived_at is not None
    assert archived == result.model_copy(update={"archived_at": archived.archived_at})
    assert repository.database.get_model(spec.model_version_id) == model
    assert repository.get_training_metrics(owner, succeeded) == training_metrics(spec)
    assert [
        run.run_id for run in repository.list_runs(owner, kind="training", archive="active")
    ] == [queued]
    assert [
        run.run_id
        for run in repository.list_runs(
            owner, kind="training", archive="archived", limit=1, offset=1
        )
    ] == [failed]
    assert len(repository.list_runs(owner, kind="training", archive="all")) == 4
    assert repository.list_runs(principal("other"), kind="training", archive="archived") == ()

    repository.set_training_archive(owner, finished, archived=True)
    assert repository.get_run(owner, succeeded).archived_at == archived.archived_at
    repository.set_training_archive(owner, finished, archived=False)
    repository.set_training_archive(owner, finished, archived=False)
    assert repository.get_run(owner, succeeded) == result
    assert repository.list_runs(owner, kind="training", archive="archived") == ()


def test_archive_batch_refuses_active_foreign_and_nontraining_runs_atomically(
    repository: AdminRepository,
) -> None:
    owner = principal()
    _, spec = ready_training(repository)
    run = repository.submit(owner, spec, idempotency_key="training")
    repository.database.cancel_operation(owner, run.run_id)
    active = repository.submit(
        owner, spec.model_copy(update={"model_version_id": "next"}), idempotency_key="next"
    )
    other = repository.submit(
        owner,
        GenerationSpec(
            dataset_id="unrelated",
            plan=RawGenerationPlan(seed=5, experiment_count=3, step_count=64),
        ),
        idempotency_key="generation",
    )
    with pytest.raises(NotFound):
        repository.set_training_archive(principal("other"), (run.run_id,), archived=True)
    with pytest.raises(Forbidden):
        repository.set_training_archive(principal(admin=False), (run.run_id,), archived=True)
    for invalid in (uuid4(), other.run_id):
        with pytest.raises(NotFound):
            repository.set_training_archive(owner, (run.run_id, invalid), archived=True)

    def reject_active() -> None:
        with pytest.raises(Conflict):
            repository.set_training_archive(owner, (run.run_id, active.run_id), archived=True)
        assert repository.get_run(owner, run.run_id).archived_at is None

    reject_active()
    claim(repository, active.run_id)
    reject_active()
    repository.database.cancel_operation(owner, active.run_id)
    reject_active()


def test_training_name_is_owner_scoped_and_uses_compare_and_swap(
    repository: AdminRepository,
) -> None:
    _, spec = ready_training(repository)
    run = repository.submit(
        principal(), spec, idempotency_key="train", display_name="  Cafe\u0301  "
    )
    assert (run.display_name, run.name_revision) == ("Café", 0)
    unchanged = repository.rename_training_run(
        principal(), run.run_id, DisplayNameUpdate(display_name="Café", expected_revision=0)
    )
    assert unchanged.revision == run.name_revision
    first = DisplayNameUpdate(display_name="Candidate", expected_revision=0)
    with pytest.raises(Forbidden):
        repository.rename_training_run(principal(admin=False), run.run_id, first)
    with pytest.raises(NotFound):
        repository.rename_training_run(principal("other-admin"), run.run_id, first)
    other = repository.submit(
        principal(),
        GenerationSpec(
            dataset_id="other", plan=RawGenerationPlan(seed=7, experiment_count=3, step_count=64)
        ),
        idempotency_key="generation",
    )
    with pytest.raises(NotFound):
        repository.rename_training_run(principal(), other.run_id, first)

    def rename(name: str) -> str | None:
        try:
            saved = repository.rename_training_run(
                principal(), run.run_id, DisplayNameUpdate(display_name=name, expected_revision=0)
            )
        except Conflict:
            return None
        assert saved.revision == 1
        return saved.display_name

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(rename, ("Short windows", "Long windows")))
    assert results.count(None) == 1
    winner = next(name for name in results if name is not None)
    replay = repository.submit(principal(), spec, idempotency_key="train", display_name="Café")
    assert replay == run.model_copy(update={"display_name": winner, "name_revision": 1})
    assert repository.list_runs(principal(), kind="training") == (replay,)
    with pytest.raises(Conflict, match="idempotency"):
        repository.submit(principal(), spec, idempotency_key="train", display_name=winner)
    cleared = repository.rename_training_run(
        principal(), run.run_id, DisplayNameUpdate(display_name=None, expected_revision=1)
    )
    assert (cleared.display_name, cleared.revision) == (None, 2)


def test_internal_training_without_benchmark_is_denied_by_transaction_guard(
    repository: AdminRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, spec = ready_training(repository)
    # Restore the production gate that the SQL-only fixture replaces explicitly.
    monkeypatch.undo()
    with pytest.raises(Forbidden, match="reserved benchmark"):
        repository.submit(principal(), spec, idempotency_key="unreserved-training")
    assert repository.list_runs(principal()) == ()


def test_queued_segment_moe_run_keeps_its_original_request_after_training(
    repository: AdminRepository,
) -> None:
    from regimex.api_runs import admin_run_view
    from regimex.application.training_candidate import TrainingRequest

    _, template = ready_training(repository)
    original = template.model_copy(
        update={
            "architecture_id": "persistence",
            "parameters": {"hidden_width": 32},
            "policy": TrainingPolicy(optimizer="adamw", seeds=(11,)),
        }
    )
    queued = repository.submit(principal(), original, idempotency_key="train")
    request = TrainingRequest.for_worker(original, str(queued.run_id))
    assert request.architecture_id == "segment-moe"
    with pytest.raises(ValidationError, match="segment-moe"):
        TrainingRequest.model_validate({**request.model_dump(), "architecture_id": "persistence"})
    model = candidate(original).model_copy(update={"architecture_id": "segment-moe"})
    completed = repository.complete_training(
        queued.run_id,
        claim(repository, queued.run_id),
        model,
        metrics=training_metrics(original),
        versions=TRAINING_VERSIONS,
    )
    assert completed.spec == original
    assert completed.operation.request_sha256 == queued.operation.request_sha256
    assert repository.database.get_model(original.model_version_id) == model
    public = admin_run_view(completed).training
    assert public is not None and public.architecture_id == "segment-moe"
    historical = completed.model_copy(update={"output": {"architecture_id": "persistence"}})
    assert admin_run_view(historical).output == {"architecture_id": "segment-moe"}
    assert historical.output == {"architecture_id": "persistence"}


def test_candidate_and_success_rollback_together_and_require_publication(
    repository: AdminRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="training")
    token = claim(repository, run.run_id)
    model = candidate(spec)

    def crash(*_args: object, **_kwargs: object) -> Never:
        raise RuntimeError("Crash after candidate insertion")

    with monkeypatch.context() as context:
        context.setattr(repository, "_finish", crash)
        with pytest.raises(RuntimeError, match="Crash"):
            repository.complete_training(
                run.run_id, token, model, metrics=training_metrics(spec), versions=TRAINING_VERSIONS
            )
    with pytest.raises(NotFound):
        repository.database.get_model(model.model_version_id)
    assert repository.get_run(principal(), run.run_id).operation.state == "running"
    assert repository.get_training_metrics(principal(), run.run_id) is None
    repository.complete_training(
        run.run_id, token, model, metrics=training_metrics(spec), versions=TRAINING_VERSIONS
    )
    assert repository.get_training_metrics(principal(), run.run_id) == training_metrics(spec)
    with pytest.raises(Conflict, match="publication"):
        repository.database.activate_model(
            principal(), model.model_version_id, expected_previous=None
        )
    assert repository.database.list_models(principal(admin=False)) == ()


def test_cancelled_training_cannot_register_candidate(repository: AdminRepository) -> None:
    _, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="training")
    token = claim(repository, run.run_id)
    row: dict[str, JsonValue] = {"regularization": 1.0, "validation_segment_macro_f1": 0.2}
    repository.append_training_progress(run.run_id, token, 1, [row])
    repository.database.cancel_operation(principal(), run.run_id)
    with pytest.raises(StaleAttempt):
        repository.append_training_progress(run.run_id, token, 2, [row])
    with pytest.raises(StaleAttempt):
        repository.complete_training(
            run.run_id,
            token,
            candidate(spec),
            metrics=training_metrics(spec),
            versions=TRAINING_VERSIONS,
        )
    assert not repository.training_progress(principal(), run.run_id, attempt=None, after=0).history
    (attempt,) = repository.training_attempts(principal(), run.run_id)
    assert attempt.outcome == "cancelled" and attempt.recorded_points == 1
    assert attempt.model_dump()["history"]["candidates"] == [row]
    repository.database.cancel_operation(principal(), run.run_id)
    assert repository.training_attempts(principal(), run.run_id) == (attempt,)
    with pytest.raises(NotFound):
        repository.database.get_model(spec.model_version_id)


def test_training_metric_backfill_requires_the_owned_committed_candidate(
    repository: AdminRepository,
) -> None:
    _, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="training")
    model, metrics = candidate(spec), training_metrics(spec)

    def backfill() -> TrainingMetrics:
        return repository.save_training_metrics(
            principal(), run.run_id, bundle_sha256=model.bundle_sha256, metrics=metrics
        )

    with pytest.raises(Conflict, match="committed training"):
        backfill()
    token = claim(repository, run.run_id)
    other_metrics = metrics.model_copy(update={"model_version_id": "another-candidate"})
    with pytest.raises(Conflict, match="different model"):
        repository.complete_training(
            run.run_id, token, model, metrics=other_metrics, versions=TRAINING_VERSIONS
        )
    repository.complete_training(
        run.run_id, token, model, metrics=metrics, versions=TRAINING_VERSIONS
    )
    for identity, error in [(principal("other"), NotFound), (principal(admin=False), Forbidden)]:
        with pytest.raises(error):
            repository.get_training_metrics(identity, run.run_id)
        with pytest.raises(error):
            repository.save_training_metrics(
                identity, run.run_id, bundle_sha256=model.bundle_sha256, metrics=metrics
            )

    # A run completed before the migration has a candidate but no independent metrics yet.
    with repository.database.connection() as connection:
        connection.execute(
            "DELETE FROM regimex_training_metrics WHERE operation_id=%s", (run.run_id,)
        )
    assert repository.get_training_metrics(principal(), run.run_id) is None
    for sha256, wrong_metrics in [("0" * 64, metrics), (model.bundle_sha256, other_metrics)]:
        with pytest.raises(Conflict, match="committed training"):
            repository.save_training_metrics(
                principal(), run.run_id, bundle_sha256=sha256, metrics=wrong_metrics
            )
    with ThreadPoolExecutor(max_workers=2) as pool:
        readers = [pool.submit(backfill) for _ in range(2)]
        assert all(reader.result() == metrics for reader in readers)
    saved = repository.get_training_metrics(principal(), run.run_id)
    assert saved is not None and json_bytes(saved.history) == json_bytes(metrics.history)
    assert (
        repository.save_training_metrics(
            principal(),
            run.run_id,
            bundle_sha256=model.bundle_sha256,
            metrics=metrics.model_copy(update={"history": None}),
        )
        == saved
    )


def test_fixed_evaluation_identity_and_publication_cas_are_atomic(
    repository: AdminRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, model = trained(repository)
    evaluation = evaluated(repository, dataset, model)
    assert repository.get_evaluation(principal(), evaluation.run_id) == evaluation
    assert repository.get_publication_evaluation(model.model_version_id) is None
    spec = PublicationSpec(
        model_version_id=model.model_version_id, evaluation_run_id=evaluation.run_id
    )
    run = repository.submit(principal(), spec, idempotency_key="publish")
    token = claim(repository, run.run_id)

    def crash(*_args: object, **_kwargs: object) -> Never:
        raise RuntimeError("Crash after deployment CAS")

    with monkeypatch.context() as context:
        context.setattr(repository, "_finish", crash)
        with pytest.raises(RuntimeError, match="Crash"):
            repository.complete_publication(run.run_id, token)
    assert repository.database.get_active_model() is None
    assert repository.get_publication_evaluation(model.model_version_id) is None
    completed = repository.complete_publication(run.run_id, token)
    assert completed.operation.state == "succeeded"
    assert repository.database.get_active_model() == model
    assert repository.get_publication_evaluation(model.model_version_id) == evaluation
    other = reference_record(dataset, "validation", "other-validation")
    repository.add_reference_set(principal(), other)
    newer_evaluation = evaluated(
        repository,
        dataset,
        model,
        key="later-evaluation",
        reference_set_id=other.references.reference_set_id,
    )
    assert newer_evaluation.run_id != evaluation.run_id
    assert repository.get_publication_evaluation(model.model_version_id) == evaluation
    assert (
        repository.database.get_visible_model(principal(admin=False), model.model_version_id)
        == model
    )
    stale = repository.submit(principal(), spec, idempotency_key="stale-publish")
    with pytest.raises(Conflict, match="deployment changed"):
        repository.complete_publication(stale.run_id, claim(repository, stale.run_id))
    assert repository.database.get_active_model() == model


@pytest.mark.parametrize("interrupt_first", [False, True])
def test_competing_publications_expose_only_the_committed_winner(
    repository: AdminRepository, monkeypatch: pytest.MonkeyPatch, interrupt_first: bool
) -> None:
    from threading import Event

    from regimex.infrastructure.database import DatabaseRepository

    database = repository.database
    dataset, model = trained(repository)
    evidence = evaluated(repository, dataset, model)
    spec = PublicationSpec(
        model_version_id=model.model_version_id, evaluation_run_id=evidence.run_id
    )
    first, second = (
        repository.submit(principal(), spec, idempotency_key=key).run_id
        for key in ("first-publication", "second-publication")
    )
    first_token, second_token = claim(repository, first), claim(repository, second)
    staged, release = Event(), Event()
    finish, lock = repository._finish, database._lock

    def finish_publication(
        connection: Connection, run: AdminRunRecord, token: UUID, output: dict[str, JsonValue]
    ) -> AdminRunRecord:
        if run.run_id == first:
            # The deployment and audit row exist only in the first transaction.
            staged.set()
            assert release.wait(5)
            if interrupt_first:
                raise RuntimeError("Interrupted publication")
        return finish(connection, run, token, output)

    def compete(connection: Connection, scope: str) -> None:
        if scope == "publication" and staged.is_set():
            # The second attempt has locked and checked its own model and evidence.
            release.set()
        lock(connection, scope)

    monkeypatch.setattr(repository, "_finish", finish_publication)
    monkeypatch.setattr(database, "_lock", compete)
    reader = principal("reader", admin=False)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(repository.complete_publication, first, first_token)
        try:
            assert staged.wait(5)
            assert database.get_active_model() is None
            assert database.list_models(reader) == ()
            assert repository.get_publication_evaluation(model.model_version_id) is None
            with pytest.raises(NotFound):
                repository.get_evaluation(principal("other"), evidence.run_id)
            with pytest.raises(NotFound):
                database.cancel_operation(principal("other"), first)
            if interrupt_first:
                winner = repository.complete_publication(second, second_token)
                with pytest.raises(RuntimeError, match="Interrupted publication"):
                    pending.result(timeout=5)
            else:
                with pytest.raises(Conflict, match="deployment changed"):
                    repository.complete_publication(second, second_token)
                winner = pending.result(timeout=5)
        finally:
            release.set()

    reopened = DatabaseRepository(database._dsn, schema=database.schema)
    assert winner.operation.state == "succeeded"
    assert reopened.get_active_model() == model
    assert reopened.list_models(reader) == (model,)
    with reopened.connection() as connection:
        assert connection.execute(
            "SELECT operation_id,evaluation_run_id FROM regimex_publication_audit"
        ).fetchall() == [(winner.run_id, evidence.run_id)]


@pytest.mark.parametrize(
    "field", ["dataset_sha256", "reference_sha256", "bundle_sha256", "inference_policy_sha256"]
)
def test_evaluation_cannot_commit_different_immutable_inputs(
    repository: AdminRepository, field: str
) -> None:
    dataset, model = trained(repository)
    spec = EvaluationSpec(
        model_version_id=model.model_version_id,
        dataset_id=dataset.dataset_id,
        reference_set_id="references-validation",
    )
    run = repository.submit(principal(), spec, idempotency_key="wrong-inputs")
    valid = evaluation_record(repository, dataset, model, run.run_id)
    wrong = valid.model_copy(update={field: "f" * 64})
    with pytest.raises(Conflict, match="fixed model"):
        repository.complete_evaluation(run.run_id, claim(repository, run.run_id), wrong)
    with pytest.raises(NotFound):
        repository.get_evaluation(principal(), run.run_id)


def test_changed_admin_model_pin_stops_before_materializing_inputs(
    repository: AdminRepository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from support.admin_service import make_admin

    dataset, model = trained(repository)
    spec = EvaluationSpec(
        model_version_id=model.model_version_id,
        dataset_id=dataset.dataset_id,
        reference_set_id="references-validation",
    )
    run = repository.submit(principal(), spec, idempotency_key="changed-input")
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_operations SET document=jsonb_set(document,"
            "'{model,bundle_sha256}',to_jsonb(%s::text)) WHERE operation_id=%s",
            ("f" * 64, run.run_id),
        )
    service = make_admin(repository.database, tmp_path)

    def unexpected_copy(*args: object, **kwargs: object) -> Never:
        pytest.fail("A changed model pin reached the object store.")

    monkeypatch.setattr("regimex.application.admin_worker.materialize_inputs", unexpected_copy)
    failed = service.run_admin(run.run_id)
    assert failed is not None and failed.operation.state == "failed"
    failure = failed.operation.failure
    assert failure is not None and failure.code == "incompatible_artifact"
    assert not failure.retryable


@pytest.mark.parametrize("kind", ["evaluation", "publication"])
@pytest.mark.parametrize("damage", ["pin", "runtime"])
def test_admin_completion_rechecks_the_model_pinned_at_intake(
    repository: AdminRepository, kind: str, damage: str
) -> None:
    dataset, model = trained(repository)
    spec: EvaluationSpec | PublicationSpec
    if kind == "evaluation":
        spec = EvaluationSpec(
            model_version_id=model.model_version_id,
            dataset_id=dataset.dataset_id,
            reference_set_id="references-validation",
        )
    else:
        evaluation = evaluated(repository, dataset, model)
        spec = PublicationSpec(
            model_version_id=model.model_version_id, evaluation_run_id=evaluation.run_id
        )
    run = repository.submit(principal(), spec, idempotency_key="fixed-input")
    token = claim(repository, run.run_id)
    with repository.database.connection() as connection:
        if damage == "pin":
            connection.execute(
                "UPDATE regimex_operations SET document=jsonb_set(document,"
                "'{model,bundle_sha256}',to_jsonb(%s::text)) WHERE operation_id=%s",
                ("f" * 64, run.run_id),
            )
            reason = "pinned model"
        else:
            connection.execute(
                "UPDATE regimex_models SET document=jsonb_set(document,"
                "'{inference_runtime,max_batch_size}',to_jsonb(%s::int)) WHERE model_version_id=%s",
                (model.inference_runtime.max_batch_size + 1, model.model_version_id),
            )
            reason = "inference runtime"
    with pytest.raises(Conflict, match=reason):
        if kind == "evaluation":
            record = evaluation_record(repository, dataset, model, run.run_id)
            repository.complete_evaluation(run.run_id, token, record)
        else:
            repository.complete_publication(run.run_id, token)
    assert repository.get_run(principal(), run.run_id).operation.state == "running"
    with pytest.raises(NotFound):
        repository.get_evaluation(principal(), run.run_id)
    assert repository.database.get_active_model() is None


def test_publication_requires_matching_evaluation_and_cancelled_job_cannot_publish(
    repository: AdminRepository,
) -> None:
    dataset, model = trained(repository)
    native = repository.get_training_run_for_model(principal(), model.model_version_id)
    assert native is not None
    with pytest.raises(NotFound, match="Verified imported run"):
        repository.submit(
            principal(),
            PublicationSpec(
                model_version_id=model.model_version_id, imported_training_run_id=native.run_id
            ),
            idempotency_key="native-run-without-validation",
        )
    with pytest.raises(NotFound):
        repository.submit(
            principal(),
            PublicationSpec(model_version_id=model.model_version_id, evaluation_run_id=uuid4()),
            idempotency_key="unevaluated",
        )
    evaluation = evaluated(repository, dataset, model)
    run = repository.submit(
        principal(),
        PublicationSpec(
            model_version_id=model.model_version_id, evaluation_run_id=evaluation.run_id
        ),
        idempotency_key="publication",
    )
    token = claim(repository, run.run_id)
    repository.database.cancel_operation(principal(), run.run_id)
    with pytest.raises(StaleAttempt):
        repository.complete_publication(run.run_id, token)
    assert repository.get_run(principal(), run.run_id).operation.state == "cancelled"
    assert repository.database.get_active_model() is None


def test_internal_final_evaluation_cannot_forge_a_benchmark_grant(
    repository: AdminRepository,
) -> None:
    dataset, model = trained(repository)
    test_references = reference_record(dataset, "test")
    repository.add_reference_set(principal(), test_references)
    spec = EvaluationSpec(
        model_version_id=model.model_version_id,
        dataset_id=dataset.dataset_id,
        reference_set_id=test_references.references.reference_set_id,
        partition="test",
        benchmark_id="forged-benchmark",
    )
    with pytest.raises(NotFound):
        repository.submit(principal(), spec, idempotency_key="forged-final")
    assert repository.list_runs(principal(), kind="evaluation") == ()


def test_retry_and_stale_recovery_keep_administrative_queue_routing(
    repository: AdminRepository,
) -> None:
    spec = GenerationSpec(
        dataset_id="generated", plan=RawGenerationPlan(seed=1, experiment_count=3, step_count=64)
    )
    run = repository.submit(principal(), spec, idempotency_key="generation")
    token = claim(repository, run.run_id)
    repository.database.fail_operation(
        run.run_id,
        token,
        OperationFailure(
            code="infrastructure_failure", message="Transient fixture failure", retryable=True
        ),
    )
    claim(repository, run.run_id)
    repository.database.recover_operations(stale_after=timedelta())
    with repository.database.connection() as connection:
        rows = connection.execute(
            "SELECT DISTINCT queue_name,task_name FROM procrastinate_jobs"
        ).fetchall()
    assert rows == [("admin", "regimex.admin")]
    assert repository.get_run(principal(), run.run_id).operation.attempt == 2


def test_automatic_reference_commit_is_fenced_and_bound_to_requested_profile(
    repository: AdminRepository,
) -> None:
    dataset = admitted_dataset(repository)
    record = reference_record(dataset, "train")
    spec = ReferenceGenerationSpec(
        dataset_id=dataset.dataset_id,
        reference_set_id=record.references.reference_set_id,
        partition="train",
        analysis=PROFILE,
    )
    run = repository.submit(principal(), spec, idempotency_key="references")
    token = claim(repository, run.run_id)
    assert repository.complete_reference(run.run_id, token, record).operation.state == "succeeded"
    assert repository.get_reference_set(principal(), record.references.reference_set_id) == record
    with pytest.raises(StaleAttempt):
        repository.complete_reference(run.run_id, token, record)


def test_progress_batch_retry_must_match_previous_positions(repository: AdminRepository) -> None:
    _, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="progress-cursors")
    token = claim(repository, run.run_id)
    point: dict[str, JsonValue] = {"regularization": 1.0, "validation_segment_macro_f1": 0.5}
    with pytest.raises(Conflict, match="missing an earlier"):
        repository.append_training_progress(run.run_id, token, 2, [point])
    repository.append_training_progress(run.run_id, token, 1, [point])
    with pytest.raises(Conflict, match="different training measurement"):
        repository.append_training_progress(run.run_id, token, 1, [point | {"regularization": 2.0}])
    repository.append_training_progress(run.run_id, token, 1, [point, point])
    page = repository.training_progress(principal(), run.run_id, attempt=1, after=0)
    assert page.cursor == 2 and page.model_dump()["history"]["candidates"] == [point, point]


def test_repeated_training_metrics_cannot_change_recorded_scores(
    repository: AdminRepository,
) -> None:
    _, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="recorded-metrics")
    token = claim(repository, run.run_id)
    model = candidate(spec)
    metrics = training_metrics(spec)
    repository.complete_training(
        run.run_id, token, model, metrics=metrics, versions=TRAINING_VERSIONS
    )
    other = metrics.model_copy(
        update={"validation_segment_macro_f1": metrics.validation_segment_macro_f1 / 2}
    )
    with pytest.raises(Conflict, match="differ from the saved training"):
        repository.save_training_metrics(
            principal(), run.run_id, bundle_sha256=model.bundle_sha256, metrics=other
        )


def test_concurrent_training_curve_cannot_overwrite_committed_evidence(
    repository: AdminRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    from threading import Event

    from regimex.admin_contracts import ForestValidationCurve, ForestValidationPoint
    from regimex.infrastructure import training_metrics as persistence

    _, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="concurrent-evidence")
    model = candidate(spec)
    metrics = training_metrics(spec)
    repository.complete_training(
        run.run_id,
        claim(repository, run.run_id),
        model,
        metrics=metrics,
        versions=TRAINING_VERSIONS,
    )

    def measured(first_score: float) -> TrainingMetrics:
        curve = ForestValidationCurve(
            bundle_sha256=model.bundle_sha256,
            dataset_sha256="b" * 64,
            validation_reference_sha256="c" * 64,
            metric="decoded_segment_macro_f1/iou-0.50",
            points=(
                ForestValidationPoint(trees=1, validation_segment_macro_f1=first_score),
                ForestValidationPoint(trees=2, validation_segment_macro_f1=0.75),
            ),
        )
        return metrics.model_copy(update={"forest_validation_curve": curve})

    first, conflicting = measured(0.5), measured(0.6)
    first_read, second_read, first_committed = Event(), Event(), Event()
    read = persistence.read_training_metrics

    def synchronize_reads(
        connection: Connection, owner: str, run_id: UUID
    ) -> TrainingMetrics | None:
        saved = read(connection, owner, run_id)
        if not first_read.is_set():
            first_read.set()
            # Release the first writer once the second has read the same old row
            # or is waiting for the row lock before it can read.
            deadline = time.monotonic() + 5
            while not second_read.wait(0.01):
                connection.execute("SELECT pg_stat_clear_snapshot()")
                waiting = connection.execute(
                    "SELECT EXISTS(SELECT 1 FROM pg_stat_activity WHERE "
                    "pg_backend_pid()=ANY(pg_blocking_pids(pid)))"
                ).fetchone()
                if waiting == (True,):
                    break
                assert time.monotonic() < deadline
        else:
            second_read.set()
            assert first_committed.wait(5)
        return saved

    def save(metrics_to_save: TrainingMetrics) -> TrainingMetrics:
        return repository.save_training_metrics(
            principal(), run.run_id, bundle_sha256=model.bundle_sha256, metrics=metrics_to_save
        )

    monkeypatch.setattr(persistence, "read_training_metrics", synchronize_reads)
    with ThreadPoolExecutor(max_workers=2) as pool:
        saving_first = pool.submit(save, first)
        assert first_read.wait(5)
        saving_second = pool.submit(save, conflicting)
        try:
            assert saving_first.result(6) == first
        finally:
            first_committed.set()
        with pytest.raises(Conflict, match="different validation curve"):
            saving_second.result(5)
    assert repository.get_training_metrics(principal(), run.run_id) == first


def test_catalog_rejects_mismatched_registered_evidence(repository: AdminRepository) -> None:
    dataset = admitted_dataset(repository)
    first = dataset.snapshot_ids[0]
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_catalog_bindings SET group_id='changed' WHERE snapshot_id=%s", (first,)
        )
    with pytest.raises(Conflict, match="binding"):
        repository.catalog_inputs(principal(), (first,))
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_datasets SET split_sha256=%s WHERE dataset_id=%s",
            ("f" * 64, dataset.dataset_id),
        )
    with pytest.raises(Conflict, match="dataset"):
        repository.get_dataset(principal(), dataset.dataset_id)
    with pytest.raises(Conflict, match="dataset"):
        repository.list_datasets(principal())


def test_reference_inventory_checks_sealing_before_returning_documents(
    repository: AdminRepository,
) -> None:
    dataset = admitted_dataset(repository)
    record = repository.add_reference_set(principal(), reference_record(dataset, "test"))
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_reference_sets SET partition='train' WHERE reference_set_id=%s",
            (record.references.reference_set_id,),
        )
    with pytest.raises(Forbidden, match="benchmark"):
        repository.list_reference_sets(principal())
    with pytest.raises(Forbidden, match="benchmark"):
        repository.get_reference_set(principal(), record.references.reference_set_id)
    with pytest.raises(Conflict, match="registered"):
        repository.get_reference_set(
            principal(), record.references.reference_set_id, allow_test=True
        )


def request_publication(repository: AdminRepository, evaluation: EvaluationRecord) -> UUID:
    spec = PublicationSpec(
        model_version_id=evaluation.model_version_id, evaluation_run_id=evaluation.run_id
    )
    return repository.submit(principal(), spec, idempotency_key="publish").run_id


@pytest.mark.parametrize(
    "field",
    [
        "dataset_sha256",
        "reference_sha256",
        "partition",
        "metrics",
        "object_generation",
        "receipt",
        "request",
        "report",
    ],
)
def test_publication_rechecks_evaluation_before_switching_deployment(
    repository: AdminRepository, field: str
) -> None:
    dataset, model = trained(repository)
    evaluation = evaluated(repository, dataset, model)
    publication = request_publication(repository, evaluation)
    token = claim(repository, publication)
    with repository.database.connection() as connection:
        if field == "object_generation":
            connection.execute(
                "UPDATE regimex_objects SET version_id='replaced' WHERE object_key=%s",
                (evaluation.report.key,),
            )
        elif field == "receipt":
            connection.execute(
                "UPDATE regimex_admin_runs SET output=(output::jsonb - 'metrics_sha256')::json "
                "WHERE operation_id=%s",
                (evaluation.run_id,),
            )
        elif field == "request":
            connection.execute(
                "UPDATE regimex_admin_runs SET request=jsonb_set(request::jsonb,"
                "'{dataset_id}','\"different\"')::json WHERE operation_id=%s",
                (evaluation.run_id,),
            )
        else:
            document = evaluation.model_dump(mode="json")
            document[field] = {
                "dataset_sha256": "a" * 64,
                "reference_sha256": "b" * 64,
                "partition": "test",
                "metrics": {"segment_macro_f1": 1.0},
                "report": None,
            }[field]
            connection.execute(
                "UPDATE regimex_evaluation_records SET document=%s::json WHERE run_id=%s",
                (json.dumps(document), evaluation.run_id),
            )
    with pytest.raises(Conflict):
        repository.get_evaluation(principal(), evaluation.run_id)
    with pytest.raises(Conflict):
        repository.complete_publication(publication, token)
    if field in {"object_generation", "report", "receipt"}:
        with pytest.raises(Conflict):
            repository.evaluation_report_object(principal(), evaluation.run_id)
    assert repository.database.get_active_model() is None


@pytest.mark.parametrize("change", ["model", "approval", "missing"])
def test_publication_reads_require_the_original_approval(
    repository: AdminRepository, change: str
) -> None:
    owner = principal()
    dataset, model = trained(repository)
    publication = request_publication(repository, evaluated(repository, dataset, model))
    (training,) = repository.list_runs(owner, kind="training")
    assert isinstance(training.spec, TrainingSpec)
    with repository.database.connection() as connection:
        if change == "missing":
            connection.execute(
                "DELETE FROM regimex_publication_requests WHERE operation_id = %s",
                (publication,),
            )
        else:
            fields = (
                {"model_version_id": "different"}
                if change == "model"
                else {"evaluation_run_id": str(uuid4())}
            )
            connection.execute(
                """
                UPDATE regimex_admin_runs
                SET request = (request::jsonb || %s::jsonb)::json
                WHERE operation_id = %s
                """,
                (json.dumps(fields), publication),
            )
    with pytest.raises(Conflict, match="publication request"):
        repository.get_run(owner, publication)
    with pytest.raises(Conflict, match="publication request"):
        repository.get_run_internal(publication)
    if change != "missing":
        with pytest.raises(Conflict, match="publication request"):
            repository.list_runs(owner, training=training.spec)


def test_publication_cannot_substitute_another_successful_evaluation(
    repository: AdminRepository,
) -> None:
    dataset, model = trained(repository)
    evaluation = evaluated(repository, dataset, model)
    publication = request_publication(repository, evaluation)
    repository.complete_publication(publication, claim(repository, publication))
    other = reference_record(dataset, "validation", "another-set")
    repository.add_reference_set(principal(), other)
    alternate = evaluated(
        repository,
        dataset,
        model,
        key="another",
        reference_set_id=other.references.reference_set_id,
    )
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_publication_audit SET evaluation_run_id=%s WHERE operation_id=%s",
            (alternate.run_id, publication),
        )
    with pytest.raises(Conflict):
        repository.get_publication_evaluation(model.model_version_id)


def use_report_only_receipt(repository: AdminRepository, evaluation: EvaluationRecord) -> None:
    """Recreate a committed evaluation that predates separate public metrics digests."""
    output = {
        "evaluation_run_id": str(evaluation.run_id),
        "report_sha256": evaluation.report.sha256,
        "quality_status": evaluation.quality_status,
    }
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_admin_runs SET output=%s::json WHERE operation_id=%s",
            (json.dumps(output), evaluation.run_id),
        )
        connection.execute(
            "UPDATE regimex_operations SET document=jsonb_set(document,'{result_sha256}',"
            "to_jsonb(%s::text)) WHERE operation_id=%s",
            (hashlib.sha256(json_bytes(output)).hexdigest(), evaluation.run_id),
        )


def test_legacy_publication_preserves_numbers_and_rejects_private_examples(
    repository: AdminRepository,
) -> None:
    dataset, model = trained(repository)
    metrics: dict[str, JsonValue] = {"ratio": 1.0, "offset": -0.0, "count": 2**55 + 1}
    evaluation = evaluated(
        repository,
        dataset,
        model,
        metrics=metrics,
        report=object_info("prior.json", json_bytes(metrics)),
    )
    use_report_only_receipt(repository, evaluation)
    publication = request_publication(repository, evaluation)
    repository.complete_publication(publication, claim(repository, publication))
    saved = repository.get_publication_evaluation(model.model_version_id)
    assert saved is not None and json_bytes(saved.metrics) == json_bytes(evaluation.metrics)
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_evaluation_records SET document=replace(document::text,"
            "'-0.0','0.0')::json WHERE run_id=%s",
            (evaluation.run_id,),
        )
    with pytest.raises(Conflict, match="metrics"):
        repository.get_publication_evaluation(model.model_version_id)
    with pytest.raises(Conflict, match="metrics"):
        repository.get_evaluation(principal(), evaluation.run_id)
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_evaluation_records SET document=jsonb_set(document::jsonb,"
            "'{metrics,validation_examples}','[{}]')::json WHERE run_id=%s",
            (evaluation.run_id,),
        )
    with pytest.raises(Conflict, match="private"):
        repository.get_publication_evaluation(model.model_version_id)


def test_registered_evaluation_and_report_metadata_are_checked(repository: AdminRepository) -> None:
    dataset, model = trained(repository)
    evaluation = evaluated(repository, dataset, model)
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_admin_runs SET output=jsonb_set(output::jsonb,"
            "'{report_sha256}',to_jsonb(%s::text))::json WHERE operation_id=%s",
            ("0" * 64, evaluation.run_id),
        )
    with pytest.raises(Conflict, match="generation"):
        repository.evaluation_report_object(principal(), evaluation.run_id)
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_admin_runs SET output=jsonb_set(output::jsonb,"
            "'{report_sha256}',to_jsonb(%s::text))::json WHERE operation_id=%s",
            (evaluation.report.sha256, evaluation.run_id),
        )
        connection.execute(
            "UPDATE regimex_objects SET version_id='changed' WHERE object_key=%s",
            (evaluation.report.key,),
        )
        connection.execute(
            "UPDATE regimex_evaluation_records SET document="
            "jsonb_set(document::jsonb,'{owner_id}','\"other\"')::json WHERE run_id=%s",
            (evaluation.run_id,),
        )
    with pytest.raises(Conflict, match="generation"):
        repository.evaluation_report_object(principal(), evaluation.run_id)
    with pytest.raises(Conflict, match="registered"):
        repository.get_evaluation(principal(), evaluation.run_id)


def test_imported_action_history_matches_the_original_validation_population(
    repository: AdminRepository, tmp_path: Path
) -> None:
    from test_model_bundles import bundle
    from test_training_metrics import imported_spec

    dataset, model = trained(repository)
    validation = evaluated(repository, dataset, model)
    other = reference_record(dataset, "validation", "alternative")
    repository.add_reference_set(principal(), other)
    evaluated(repository, dataset, model, key="alternative", reference_set_id="alternative")
    manifest = bundle(tmp_path / "import")
    evidence = manifest.training.model_copy(
        update={
            "validation_dataset_sha256": dataset.manifest.content_sha256,
            "validation_references": manifest.training.validation_references.model_copy(
                update={"content_sha256": validation.reference_sha256}
            ),
        }
    )
    imported = imported_spec(
        manifest.model_copy(
            update={"training": evidence, "model_version_id": model.model_version_id}
        ),
        "baseline",
        TrainingPolicy(optimizer="lbfgs"),
    )
    actions = repository.list_runs(principal(), training=imported)
    assert [run.run_id for run in actions] == [validation.run_id]
    assert repository.saved_validation_identity(principal(), imported) == (
        validation.run_id,
        validation.report.sha256,
    )


def test_preparation_view_checks_stage_job_and_admin_run_identity(
    repository: AdminRepository,
) -> None:
    from regimex.infrastructure.preparation_repository import PreparationRepository
    from regimex.preparation import PreparationRequest

    preparations = PreparationRepository(repository)
    view = preparations.start(
        principal(),
        uuid4(),
        PreparationRequest(development=3, final=3, steps=64),
        launch_source=None,
        max_experiments=3,
        max_pending=1,
    )
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_training_preparations SET stage='train' WHERE operation_id=%s",
            (view.operation_id,),
        )
        connection.execute(
            "UPDATE regimex_admin_runs SET kind='training' WHERE operation_id=%s",
            (view.operation_id,),
        )
    with pytest.raises(Conflict, match="stage"):
        preparations.get(principal(), view.preparation_id)
    with pytest.raises(Conflict, match="registered run"):
        repository.get_run(principal(), view.operation_id)


def test_preparation_does_not_expose_outputs_from_an_incomplete_stage(
    repository: AdminRepository,
) -> None:
    from psycopg.types.json import Jsonb

    from regimex.infrastructure.preparation_repository import PreparationRepository
    from regimex.preparation import PreparationRequest

    preparations = PreparationRepository(repository)
    view = preparations.start(
        principal(),
        uuid4(),
        PreparationRequest(development=3, final=3, steps=64),
        launch_source=None,
        max_experiments=30,
        max_pending=5,
    )
    with repository.database.connection() as connection:
        connection.execute(
            "UPDATE regimex_training_preparations SET outputs=%s WHERE operation_id=%s",
            (Jsonb({"test": "uncommitted-labels"}), view.operation_id),
        )
    with pytest.raises(Conflict, match="completed stages"):
        preparations.get(principal(), view.preparation_id)


def test_progress_does_not_skip_over_a_missing_record(repository: AdminRepository) -> None:
    _, spec = ready_training(repository)
    run = repository.submit(principal(), spec, idempotency_key="missing-progress")
    token = claim(repository, run.run_id)
    points: list[dict[str, JsonValue]] = [
        {"regularization": float(value), "validation_segment_macro_f1": 0.0} for value in (1, 2, 3)
    ]
    repository.append_training_progress(run.run_id, token, 1, points)
    with repository.database.connection() as connection:
        connection.execute(
            "DELETE FROM regimex_training_progress WHERE operation_id=%s AND position=2",
            (run.run_id,),
        )
    with pytest.raises(Conflict, match="gap"):
        repository.training_progress(principal(), run.run_id, attempt=1, after=1)
