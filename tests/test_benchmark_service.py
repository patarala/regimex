"""Real database benchmark gates using deliberate metadata-only fixtures.

No test fits a model or reads a reserved scientific benchmark. Numeric codecs
are deliberately non-executable; shared scientific workflow tests cover fitting.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from support.postgres import Postgres
from support.previous_schema import before_workspace_search

from regimex.admin_contracts import (
    AnnotationObject,
    CatalogBinding,
    DatasetRecord,
    EvaluationSpec,
    ReferenceSetRecord,
    TrainingSpec,
)
from regimex.benchmark_contracts import TrainingPreparation, benchmark_member
from regimex.benchmarks import (
    BenchmarkMember,
    DatasetHistory,
    DirectionSemantics,
    PartitionMembership,
    RegistryRevision,
)
from regimex.data_catalog import (
    Partition,
    ReferenceMember,
    ReferencePayload,
    SnapshotMember,
    SourceSnapshot,
    SplitGroup,
    analysis_profile_hash,
    content_hash,
    create_snapshot_member,
    seal_dataset,
    seal_reference_set,
)
from regimex.directions import DECODER_VERSION, DEFAULT_ANALYSIS_PROFILE, AnalysisConfig
from regimex.exports import ExportPayloadV2, seal_export
from regimex.infrastructure.object_store import LocalObjectStore, ObjectInfo
from regimex.model_bundles import BundleMember, BundleRole, ModelBundle, TrainingEvidence
from regimex.model_registry import InferenceRuntime, TrainingPolicy, TrainingRuntime
from regimex.service_contracts import (
    Conflict,
    Forbidden,
    ModelRecord,
    NotFound,
    Principal,
    SnapshotRecord,
)
from regimex.storage import json_bytes

if TYPE_CHECKING:
    from regimex.application.benchmark_service import BenchmarkService
    from regimex.infrastructure.admin_repository import AdminRepository


def catalog(service: BenchmarkService) -> AdminRepository:
    from regimex.infrastructure.admin_repository import AdminRepository

    return AdminRepository(service.database)


def principal(owner: str = "administrator", role: str = "admin") -> Principal:
    return Principal.model_validate({"owner_id": owner, "role": role, "token_id": uuid4()})


@pytest.fixture
def service(tmp_path: Path, postgres: Postgres) -> Iterator[BenchmarkService]:
    from regimex.application.benchmark_service import BenchmarkService

    store = LocalObjectStore(
        tmp_path / "objects", max_object_bytes=1024**2, max_total_bytes=16 * 1024**2
    )
    with postgres.database("regimex_benchmark_test_") as database:
        yield BenchmarkService(database, store, tmp_path / "work")


def put(service: BenchmarkService, tmp_path: Path, key: str, data: bytes) -> ObjectInfo:
    path = tmp_path / "upload"
    path.write_bytes(data)
    return service.store.put(key, path, expected_sha256=hashlib.sha256(data).hexdigest())


def dataset(
    service: BenchmarkService,
    tmp_path: Path,
    name: str,
    offset: int,
    *,
    owner: str = "administrator",
    run_id: str | None = None,
    source_namespace: str = "benchmark-fixtures",
    unknown_native_seed: bool = False,
) -> DatasetRecord:
    original = json.loads((Path(__file__).parent / "fixtures" / "experiment-v2.json").read_text())
    original.pop("content_sha256")
    sources = []
    snapshots = []
    bindings = []
    for index in range(3):
        value = json.loads(json.dumps(original))
        identifier = f"{name}-{index}"
        if unknown_native_seed and index == 0:
            value["source"]["source_id"] = "regimex-exchange"
        value["source"].update(
            snapshot_id=identifier,
            run_id=run_id if index == 0 and run_id is not None else identifier,
        )
        value["time_grid"].update(origin=0.0, bin_width=1.0, completed_horizon=64.0, step_count=64)
        initial = 100.0 + offset * 10 + index
        value["instruments"][0]["initial_price"] = initial
        template = value["observations"][0]
        value["observations"] = [
            {
                **template,
                "step": step,
                "last_price": initial + step / 100,
                "trade_count": 1,
                "trade_volume": 1.0,
                "price_state": "observed",
            }
            for step in range(64)
        ]
        source = SourceSnapshot(
            source_namespace=source_namespace,
            split_group=SplitGroup(
                namespace="fixture-seeds",
                group_id=identifier,
                seed=None if unknown_native_seed and index == 0 else offset * 3 + index,
            ),
            export=seal_export(ExportPayloadV2.model_validate_json(json.dumps(value))),
        )
        sources.append(source)
        snapshot = SnapshotRecord(
            snapshot_id=uuid4(),
            owner_id=owner,
            source_id=source.export.source.source_id,
            run_id=source.export.source.run_id,
            source_snapshot_id=source.export.source.snapshot_id,
            content_sha256=source.export.content_sha256,
            object=put(
                service,
                tmp_path,
                f"snapshots/{identifier}",
                json_bytes(source.export.model_dump(mode="json")),
            ),
            created_at=datetime.now(UTC),
        )
        service.database.add_snapshot(snapshot)
        snapshots.append(snapshot)
        bindings.append(
            CatalogBinding(
                snapshot_id=snapshot.snapshot_id,
                source_namespace=source.source_namespace,
                split_group=source.split_group,
            )
        )
    partitions: tuple[Partition, ...] = ("train", "validation", "test")
    members = tuple(
        create_snapshot_member(source, partition)
        for source, partition in zip(sources, partitions, strict=True)
    )
    if unknown_native_seed:
        # Stored catalogs predate the requirement to verify native seeds when sealing a dataset.
        from regimex.data_catalog import DatasetManifest, DatasetPayload

        payload = DatasetPayload(dataset_id=name, members=members).model_dump(mode="json")
        manifest = DatasetManifest.model_validate_json(
            json.dumps({**payload, "content_sha256": content_hash(payload)})
        )
    else:
        manifest = seal_dataset(name, members)
    record = DatasetRecord(
        dataset_id=name,
        owner_id=owner,
        manifest=manifest,
        snapshot_ids=tuple(snapshot.snapshot_id for snapshot in snapshots),
        created_at=datetime.now(UTC),
    )
    return catalog(service).add_dataset(principal(owner), record, bindings=tuple(bindings))


def references(
    service: BenchmarkService,
    tmp_path: Path,
    dataset: DatasetRecord,
    partition: Partition,
    *,
    decoder_version: str = DECODER_VERSION,
) -> ReferenceSetRecord:
    members = tuple(member for member in dataset.manifest.members if member.partition == partition)
    objects = tuple(
        put(
            service,
            tmp_path,
            f"closed-references/{dataset.dataset_id}/{partition}/{index}",
            b"metadata-only fixture; never valid scientific annotations",
        )
        for index, _ in enumerate(members)
    )
    payload = ReferencePayload(
        reference_set_id=f"{dataset.dataset_id}-{partition}",
        dataset_sha256=dataset.manifest.content_sha256,
        partition=partition,
        kind="automatic",
        policy="retrospective-directions/3.0",
        semantics=DirectionSemantics(
            profile_sha256=analysis_profile_hash(AnalysisConfig()),
            decoder_version=decoder_version,
        ),
        analysis_profile=AnalysisConfig(),
        members=tuple(
            ReferenceMember(
                source_namespace=member.source_namespace,
                snapshot_id=member.snapshot_id,
                export_sha256=member.export_sha256,
                annotations_sha256=info.sha256,
            )
            for member, info in zip(members, objects, strict=True)
        ),
    )
    record = ReferenceSetRecord(
        dataset_id=dataset.dataset_id,
        owner_id=dataset.owner_id,
        references=seal_reference_set(payload),
        annotations=tuple(
            AnnotationObject(
                source_namespace=member.source_namespace,
                snapshot_id=member.snapshot_id,
                object=info,
            )
            for member, info in zip(members, objects, strict=True)
        ),
        created_at=datetime.now(UTC),
    )
    return catalog(service).add_reference_set(principal(dataset.owner_id), record)


def model(service: BenchmarkService, tmp_path: Path, dataset: DatasetRecord) -> ModelRecord:
    labels = references(service, tmp_path, dataset, "train")
    validation = references(service, tmp_path, dataset, "validation")
    roles: tuple[BundleRole, ...] = (
        "configuration",
        "preprocessing",
        "weights",
        "validation",
        "history",
    )
    objects = {
        role: put(service, tmp_path, f"models/fake/{role}", b"non-executable metadata fixture")
        for role in roles
    }
    manifest = ModelBundle(
        bundle_version="1.0",
        model_version_id="fixture-model",
        architecture_id="baseline",
        implementation_version="0.1.0",
        interface_version="1.0",
        observation_version="2.1",
        feature_version="3.0",
        preprocessing_version="baseline-standardization/1.0",
        decoder_version="duration-viterbi/1.0",
        analysis_profile=DEFAULT_ANALYSIS_PROFILE,
        analysis_profile_sha256=analysis_profile_hash(AnalysisConfig()),
        class_names=("sideways", "growth", "decline"),
        training=TrainingEvidence(
            run_id="fixture-training",
            dataset_sha256=dataset.manifest.content_sha256,
            split_manifest_sha256=dataset.manifest.split_manifest_sha256,
            labels=labels.references.identity(),
            validation_references=validation.references.identity(),
            seeds=(11,),
            selected_seed=11,
            selection_metric="decoded_segment_macro_f1/iou-0.50",
            validation_segment_macro_f1=0.0,
        ),
        build_id="test",
        environment_sha256="a" * 64,
        members=tuple(
            BundleMember(path=role, role=role, size_bytes=info.size_bytes, sha256=info.sha256)
            for role, info in objects.items()
        ),
    )
    manifest_info = put(
        service, tmp_path, "models/fake/manifest.json", json_bytes(manifest.model_dump(mode="json"))
    )
    runtime = InferenceRuntime()
    return service.database.register_model(
        principal(),
        ModelRecord(
            model_version_id=manifest.model_version_id,
            architecture_id="baseline",
            bundle_sha256=manifest_info.sha256,
            manifest=manifest_info,
            members={str(role): info for role, info in objects.items()},
            inference_runtime=runtime,
            inference_policy_sha256=content_hash(runtime.model_dump(mode="json")),
            created_at=datetime.now(UTC),
        ),
    )


def training(dataset: DatasetRecord, *, benchmark_id: str | None = "fresh") -> TrainingSpec:
    return TrainingSpec(
        dataset_id=dataset.dataset_id,
        labels_reference_set_id=f"{dataset.dataset_id}-train",
        validation_reference_set_id=f"{dataset.dataset_id}-validation",
        model_version_id="new-candidate",
        architecture_id="baseline",
        parameters={"regularization": [1.0]},
        policy=TrainingPolicy(optimizer="lbfgs", seeds=(11,)),
        training_runtime=TrainingRuntime(),
        inference_runtime=InferenceRuntime(),
        analysis_profile_id=DEFAULT_ANALYSIS_PROFILE,
        build_id="test",
        benchmark_selection_id=benchmark_id,
    )


def reserved(service: BenchmarkService, tmp_path: Path) -> tuple[DatasetRecord, DatasetRecord]:
    development = dataset(service, tmp_path, "development", 1)
    final = dataset(service, tmp_path, "final", 10)
    references(service, tmp_path, final, "test")
    service.register_dataset_history(principal(), development.dataset_id)
    service.attest(
        principal(),
        ("benchmark-fixtures",),
        "Only deliberate fixtures in this isolated database were inventoried.",
    )
    service.reserve(principal(), "fresh", final.dataset_id, f"{final.dataset_id}-test")
    return development, final


def test_preparation_reviews_full_inventory_and_commits_all_changes_together(
    service: BenchmarkService, tmp_path: Path
) -> None:
    owner = principal()
    old, _ = reserved(service, tmp_path)
    service.start_selection(owner, "fresh")
    dev = dataset(service, tmp_path, "new-dev", 30, source_namespace="new-market")
    final = dataset(service, tmp_path, "new-final", 50, source_namespace="new-final-market")
    sealed = references(service, tmp_path, final, "test")
    review = service.preparation_inventory(owner, dev.dataset_id, final.dataset_id)
    assert review.dataset_count == 1
    assert set(review.source_namespaces) == {"benchmark-fixtures", "new-market", "new-final-market"}
    request = TrainingPreparation(
        dataset_id=dev.dataset_id,
        final_dataset_id=final.dataset_id,
        final_reference_set_id=sealed.references.reference_set_id,
        expected_registry_revision=review.revision,
        inventory_statement="All fixture sources are registered.",
    )
    with pytest.raises(Forbidden):
        service.prepare_selection(principal(role="user"), request)
    with pytest.raises(NotFound):
        service.preparation_inventory(principal("another"), dev.dataset_id, final.dataset_id)
    missing_reference = request.model_copy(update={"final_reference_set_id": "absent"})
    with pytest.raises(NotFound):
        service.prepare_selection(owner, missing_reference)
    assert service.get_registry(owner).revision == review.revision
    assert catalog(service).list_datasets(owner, development_only=True) == (old,)

    changed = service.attest(
        owner, ("benchmark-fixtures", "elsewhere"), "External sources inventoried."
    )
    with pytest.raises(Conflict, match="changed"):
        service.prepare_selection(owner, request)
    assert service.get_registry(owner) == changed
    review = service.preparation_inventory(owner, dev.dataset_id, final.dataset_id)
    request = request.model_copy(update={"expected_registry_revision": review.revision})
    prepared = service.prepare_selection(owner, request)
    assert prepared.reservation.inventory_attestation.source_namespaces == review.source_namespaces
    assert "elsewhere" in review.source_namespaces
    assert service.prepare_selection(owner, request) == prepared
    benchmark = prepared.binding.benchmark_id
    assert "fresh" in service.selection_benchmarks(owner, old.dataset_id)
    assert benchmark in service.selection_benchmarks(owner, dev.dataset_id)
    assert prepared.reservation.opened_at is None
    saved = model(service, tmp_path, dev)
    service.freeze(owner, benchmark, saved.model_version_id)
    with pytest.raises(Conflict, match="completed model selection"):
        service.prepare_selection(owner, request)


def test_metadata_lifecycle_never_reads_final_payload_and_blocks_selection_after_freeze(
    service: BenchmarkService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    development, final = reserved(service, tmp_path)
    registered = model(service, tmp_path, development)
    seen: list[str] = []
    materialize = service.store.materialize

    def guarded(
        key: str,
        destination: Path,
        *,
        expected_sha256: str,
        expected_size_bytes: int,
        expected_version_id: str | None = None,
        checkpoint: Callable[[], None] | None = None,
    ) -> ObjectInfo:
        seen.append(key)
        assert key == "models/fake/manifest.json", (
            "benchmark lifecycle read observations, weights or references"
        )
        return materialize(
            key,
            destination,
            expected_sha256=expected_sha256,
            expected_size_bytes=expected_size_bytes,
            expected_version_id=expected_version_id,
            checkpoint=checkpoint,
        )

    monkeypatch.setattr(service.store, "materialize", guarded)
    assert service.selection_benchmarks(principal(), development.dataset_id) == ()
    with pytest.raises(Forbidden):
        service.authorize_selection(principal(), training(development), development)
    service.start_selection(principal(), "fresh")
    assert service.selection_benchmarks(principal(), development.dataset_id) == ("fresh",)
    assert service.selection_benchmarks(principal(), final.dataset_id) == ()
    service.authorize_selection(principal(), training(development), development)
    with pytest.raises(Forbidden):
        service.authorize_final_evaluation(principal(), "fresh", registered.model_version_id)
    frozen = service.freeze(principal(), "fresh", registered.model_version_id)
    assert frozen.reservation.freeze is not None and len(frozen.reservation.members) == 1
    assert service.selection_benchmarks(principal(), development.dataset_id) == ()
    assert frozen.reservation.members[0].experiment_id == final.manifest.members[-1].snapshot_id
    with pytest.raises(Forbidden):
        service.authorize_selection(principal(), training(development), development)
    with pytest.raises(Forbidden):
        service.authorize_final_evaluation(principal(), "fresh", registered.model_version_id)
    opened = service.open(principal(), "fresh")
    assert service.selection_benchmarks(principal(), development.dataset_id) == ()
    grant = service.authorize_final_evaluation(principal(), "fresh", registered.model_version_id)
    assert grant.dataset_id == final.dataset_id and grant.partition == "test"
    assert grant.bundle_sha256 == registered.bundle_sha256
    assert grant.choices_sha256 == frozen.reservation.freeze.choices_sha256
    assert opened.reservation.opened_at == grant.opened_at
    assert seen == ["models/fake/manifest.json"]
    assert registered.quality_status == "validation_only"
    with pytest.raises(Conflict):
        service.open(principal(), "fresh")


def test_current_attestation_and_exact_registered_development_identity_are_required(
    service: BenchmarkService, tmp_path: Path
) -> None:
    development, _ = reserved(service, tmp_path)
    service.start_selection(principal(), "fresh")
    with pytest.raises(Forbidden):
        service.authorize_selection(
            principal(), training(development, benchmark_id=None), development
        )
    other = dataset(service, tmp_path, "other", 20)
    with pytest.raises(Forbidden):
        service.authorize_selection(principal(), training(other), other)
    state = service.register_dataset_history(principal(), other.dataset_id)
    assert state.registry.history_attestation is None
    assert service.selection_benchmarks(principal(), development.dataset_id) == ()
    with pytest.raises(Forbidden):
        service.authorize_selection(principal(), training(development), development)
    service.attest(
        principal(),
        ("benchmark-fixtures",),
        "Renewed fixture inventory after another complete dataset.",
    )
    service.authorize_selection(principal(), training(development), development)
    assert service.selection_benchmarks(principal(), other.dataset_id) == ("fresh",)
    assert (
        service.register_dataset_history(principal(), other.dataset_id).revision
        == service.get_registry(principal()).revision
    )


def test_development_binding_without_journal_evidence_is_not_an_empty_selection(
    service: BenchmarkService, tmp_path: Path
) -> None:
    reserved(service, tmp_path)
    owner = principal()
    extra = dataset(service, tmp_path, "unrecorded", 30)
    assert service.selection_benchmarks(owner, extra.dataset_id) == ()
    revision = service.get_registry(owner).revision
    with service.database.connection() as connection:
        connection.execute(
            """
            INSERT INTO regimex_benchmark_history_datasets
                (dataset_id, owner_id, dataset_sha256, registered_revision)
            VALUES (%s, %s, %s, %s)
            """,
            (extra.dataset_id, owner.owner_id, extra.manifest.content_sha256, revision),
        )
    with pytest.raises(Conflict, match="history"):
        service.selection_benchmarks(owner, extra.dataset_id)
    with pytest.raises(Conflict, match="history"):
        service.register_dataset_history(owner, extra.dataset_id)


def test_selection_options_are_owner_scoped_and_development_filter_precedes_pagination(
    service: BenchmarkService, tmp_path: Path
) -> None:
    owner, other = principal(), principal("other")
    development, _ = reserved(service, tmp_path)
    other_development = dataset(service, tmp_path, "other-development", 21, owner=other.owner_id)
    other_final = dataset(service, tmp_path, "other-final", 40, owner=other.owner_id)
    sealed = references(service, tmp_path, other_final, "test")
    service.register_dataset_history(other, other_development.dataset_id)
    service.attest(other, ("benchmark-fixtures",), "Both owners' fixture datasets inventoried.")
    service.reserve(other, "private", other_final.dataset_id, sealed.references.reference_set_id)
    service.start_selection(other, "private")
    service.start_selection(owner, "fresh")
    assert service.selection_benchmarks(owner, development.dataset_id) == ("fresh",)
    assert service.selection_benchmarks(other, other_development.dataset_id) == ("private",)
    with pytest.raises(NotFound):
        service.selection_benchmarks(other, development.dataset_id)
    with pytest.raises(Forbidden):
        service.selection_benchmarks(principal(role="user"), development.dataset_id)

    dataset(service, tmp_path, "a-unregistered", 50)
    list_datasets = catalog(service).list_datasets
    assert list_datasets(owner, limit=1)[0].dataset_id == "a-unregistered"
    assert list_datasets(owner, development_only=True, limit=1) == (development,)
    assert list_datasets(owner, development_only=True, limit=1, offset=1) == ()
    assert list_datasets(other, development_only=True) == (other_development,)


def test_benchmark_ownership_and_default_final_reference_denial(
    service: BenchmarkService, tmp_path: Path
) -> None:
    _, final = reserved(service, tmp_path)
    actions: tuple[Callable[[], object], ...] = (
        lambda: service.get_benchmark(principal("other"), "fresh"),
        lambda: service.start_selection(principal("other"), "fresh"),
        lambda: service.open(principal("other"), "fresh"),
    )
    for action in actions:
        with pytest.raises(NotFound):
            action()
    with pytest.raises(Forbidden):
        service.get_registry(principal(role="user"))
    with pytest.raises(Forbidden):
        catalog(service).get_reference_set(principal(), f"{final.dataset_id}-test")


def test_selection_options_offer_only_benchmarks_compatible_with_current_training(
    service: BenchmarkService, tmp_path: Path
) -> None:
    development, _ = reserved(service, tmp_path)
    owner = principal()
    older = dataset(service, tmp_path, "older-final", 20)
    sealed = references(service, tmp_path, older, "test", decoder_version="historical-decoder")
    service.reserve(owner, "earlier-profile", older.dataset_id, sealed.references.reference_set_id)
    service.start_selection(owner, "earlier-profile")
    service.start_selection(owner, "fresh")
    assert service.selection_benchmarks(owner, development.dataset_id) == ("fresh",)
    assert service.selection_benchmarks(owner, development.dataset_id, "direction-32/2.3") == ()
    references(service, tmp_path, development, "train")
    references(service, tmp_path, development, "validation")
    for incompatible in (
        training(development, benchmark_id="earlier-profile"),
        training(development).model_copy(update={"analysis_profile_id": "direction-32/2.3"}),
    ):
        with pytest.raises(Conflict, match="incompatible direction semantics"):
            service.authorize_selection(owner, incompatible, development)
        with pytest.raises(Conflict, match="incompatible direction semantics"):
            catalog(service).submit(owner, incompatible, idempotency_key="wrong-profile")
    assert catalog(service).list_runs(owner, kind="training") == ()


@pytest.mark.parametrize(
    "partition", ["train", "validation", "test", "external", "development", "final-review"]
)
def test_reservation_checks_whole_B_against_every_prior_partition(
    service: BenchmarkService, tmp_path: Path, partition: str
) -> None:
    final = dataset(service, tmp_path, "final", 10)
    references(service, tmp_path, final, "test")
    first = final.manifest.members[0]
    historical = BenchmarkMember(
        source_namespace=first.source_namespace,
        experiment_id="renamed",
        group_id="old-group",
        seed=999,
        observation_hashes=first.observation_hashes,
    )
    service.import_history(
        principal(),
        DatasetHistory(
            dataset_id="imported",
            dataset_sha256="c" * 64,
            recorded_at=datetime.now(UTC),
            memberships=(
                PartitionMembership.model_validate({"partition": partition, "member": historical}),
            ),
        ),
    )
    service.attest(
        principal(), ("benchmark-fixtures",), "Fixture-only historical metadata inventory."
    )
    with pytest.raises(Conflict, match="overlaps"):
        service.reserve(principal(), "fresh", final.dataset_id, f"{final.dataset_id}-test")
    assert service.get_registry(principal()).registry.benchmarks == ()


def test_old_native_manifests_remain_readable_but_cannot_enter_new_selection(
    service: BenchmarkService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.data_catalog import DatasetManifest

    owner = principal()
    development = dataset(service, tmp_path, "old-dev", 1, unknown_native_seed=True)
    final = dataset(service, tmp_path, "old-final", 10, unknown_native_seed=True)
    verified = dataset(service, tmp_path, "verified", 20)
    references(service, tmp_path, development, "train")
    references(service, tmp_path, development, "validation")
    references(service, tmp_path, final, "test")
    service.register_dataset_history(owner, development.dataset_id)
    service.register_dataset_history(owner, verified.dataset_id)
    service.attest(owner, ("benchmark-fixtures",), "All development exposures in this fixture.")
    request = training(development)
    expected = "no registered seed"
    with pytest.raises(Conflict, match=expected):
        service.reserve(owner, "fresh", final.dataset_id, "old-final-test")
    assert service.get_registry(owner).registry.benchmarks == ()

    # Simulate a reservation and accepted training request created before seed admission.
    with monkeypatch.context() as previous:
        previous.setattr(DatasetManifest, "require_native_seed_groups", lambda self: None)
        service.reserve(owner, "fresh", final.dataset_id, "old-final-test")
    with pytest.raises(Conflict, match=expected):
        service.start_selection(owner, "fresh")
    assert service.get_benchmark(owner, "fresh").reservation.selection_started_at is None
    with monkeypatch.context() as previous:
        previous.setattr(DatasetManifest, "require_native_seed_groups", lambda self: None)
        service.start_selection(owner, "fresh")
        original = catalog(service).submit(owner, request, idempotency_key="old-training")
    assert service.selection_benchmarks(owner, verified.dataset_id) == ()
    assert service.selection_benchmarks(owner, development.dataset_id) == ()
    with pytest.raises(Conflict, match=expected):
        service.authorize_selection(owner, training(verified), verified)
    assert catalog(service).submit(owner, request, idempotency_key="old-training") == original
    with pytest.raises(Conflict, match=expected):
        catalog(service).submit(owner, request, idempotency_key="new-training")
    assert catalog(service).get_dataset(owner, development.dataset_id) == development
    assert service.get_benchmark(owner, "fresh").binding.dataset_id == final.dataset_id


def test_old_reservation_keeps_its_original_seed_scope_and_exact_test_members(
    service: BenchmarkService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def historical_member(member: SnapshotMember) -> BenchmarkMember:
        return benchmark_member(member).model_copy(update={"seed_namespace": None})

    with monkeypatch.context() as previous:
        previous.setattr(
            "regimex.application.benchmark_service.benchmark_member", historical_member
        )
        _, final = reserved(service, tmp_path)

    view = service.start_selection(principal(), "fresh")
    saved = view.reservation.members[0]
    assert saved.seed is not None and saved.seed_namespace is None
    assert "seed_namespace" not in saved.model_dump(mode="json")
    with service.database.connection() as connection:
        for replacement in (
            (),
            (saved.model_copy(update={"seed": saved.seed + 1}),),
            (saved.model_copy(update={"seed_namespace": "another-generator"}),),
            (saved.model_copy(update={"observation_hashes": ("0" * 64,)}),),
            (saved.model_copy(update={"group_id": "another-group"}),),
        ):
            reservation = view.reservation.model_copy(update={"members": replacement})
            with pytest.raises(Conflict, match="reserved test population"):
                service.repository.require_reserved_seed_groups(
                    connection, view.model_copy(update={"reservation": reservation}), final
                )


def test_training_intake_and_freeze_share_a_transactional_gate(
    service: BenchmarkService, tmp_path: Path
) -> None:
    development, _ = reserved(service, tmp_path)
    registered = model(service, tmp_path, development)
    service.start_selection(principal(), "fresh")
    run = catalog(service).submit(
        principal(), training(development), idempotency_key="training", request_sha256="a" * 64
    )
    with pytest.raises(Conflict, match="pending"):
        service.freeze(principal(), "fresh", registered.model_version_id)
    service.database.cancel_operation(principal(), run.run_id)
    service.freeze(principal(), "fresh", registered.model_version_id)
    with pytest.raises(Forbidden):
        catalog(service).submit(
            principal(),
            training(development).model_copy(update={"model_version_id": "later"}),
            idempotency_key="later",
            request_sha256="b" * 64,
        )
    with service.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM procrastinate_jobs").fetchone() == (1,)


def test_hash_chain_is_preserved_under_concurrent_attestations_and_rewrite_is_rejected(
    service: BenchmarkService, tmp_path: Path
) -> None:
    from regimex.infrastructure.benchmark_journal import RegistryChange, audit_registry

    reserved(service, tmp_path)

    def attest(index: int) -> int:
        return service.attest(
            principal(), ("benchmark-fixtures",), f"Fixture inventory assertion {index}."
        ).revision

    with ThreadPoolExecutor(max_workers=4) as executor:
        revisions = tuple(executor.map(attest, range(4)))
    assert len(set(revisions)) == 4
    previous = None
    with service.database.connection() as connection:
        rows = connection.execute(
            "SELECT document,sha256 FROM regimex_benchmark_revisions ORDER BY revision"
        ).fetchall()
        for index, row in enumerate(rows):
            revision = RegistryChange.model_validate_json(json_bytes(row[0]))
            assert revision.revision == index and revision.previous_sha256 == previous
            assert content_hash(revision.model_dump(mode="json")) == row[1]
            previous = row[1]
        assert audit_registry(connection).sha256 == previous
    psycopg = pytest.importorskip("psycopg")
    with (
        pytest.raises(psycopg.Error, match="immutable"),
        service.database.connection() as connection,
    ):
        connection.execute(
            "UPDATE regimex_benchmark_revisions SET sha256=%s WHERE revision=0", ("0" * 64,)
        )


def test_final_reference_ingress_requires_fresh_unreserved_data(
    service: BenchmarkService, tmp_path: Path
) -> None:
    from regimex.infrastructure.benchmark_repository import BenchmarkRepository

    development, final = reserved(service, tmp_path)
    fresh = dataset(service, tmp_path, "future-final", 30)
    with service.database.connection() as connection:
        BenchmarkRepository.validate_final_reference_import(connection, principal().owner_id, fresh)
    for exposed in (development, final):
        with pytest.raises(Forbidden), service.database.connection() as connection:
            BenchmarkRepository.validate_final_reference_import(
                connection, principal().owner_id, exposed
            )


def test_final_evaluation_grants_reject_any_change_to_frozen_model_policy_or_dataset(
    service: BenchmarkService, tmp_path: Path
) -> None:
    from regimex.infrastructure.benchmark_repository import BenchmarkRepository

    development, final = reserved(service, tmp_path)
    registered = model(service, tmp_path, development)
    service.start_selection(principal(), "fresh")
    service.freeze(principal(), "fresh", registered.model_version_id)
    service.open(principal(), "fresh")
    final_refs = catalog(service).get_reference_set(principal(), "final-test", allow_test=True)
    spec = EvaluationSpec(
        model_version_id=registered.model_version_id,
        dataset_id=final.dataset_id,
        reference_set_id="final-test",
        partition="test",
        benchmark_id="fresh",
    )
    for changed_model, changed_dataset in (
        (registered.model_copy(update={"inference_policy_sha256": "0" * 64}), final),
        (registered.model_copy(update={"bundle_sha256": "0" * 64}), final),
        (registered, development),
    ):
        with pytest.raises(Forbidden), service.database.connection() as connection:
            BenchmarkRepository.validate_final_evaluation(
                connection,
                principal().owner_id,
                spec,
                changed_model,
                changed_dataset,
                final_refs,
            )


def test_history_chain_detects_tampering_even_if_database_owner_disables_the_trigger(
    service: BenchmarkService, tmp_path: Path
) -> None:
    from psycopg.types.json import Jsonb

    reserved(service, tmp_path)
    with service.database.connection() as connection:
        row = connection.execute(
            "SELECT revision,document FROM regimex_benchmark_revisions "
            "ORDER BY revision DESC LIMIT 1"
        ).fetchone()
        assert row is not None
        document = json.loads(json_bytes(row[1]))
        document["registry_sha256"] = "0" * 64
        # A database owner can bypass triggers. Hash verification still detects
        # accidental/document-only edits; coordinated privileged rewriting is
        # outside a local hash chain's guarantees.
        connection.execute("ALTER TABLE regimex_benchmark_revisions DISABLE TRIGGER USER")
        connection.execute(
            "UPDATE regimex_benchmark_revisions SET document=%s WHERE revision=%s",
            (Jsonb(document), row[0]),
        )
        connection.execute("ALTER TABLE regimex_benchmark_revisions ENABLE TRIGGER USER")
    with pytest.raises(Conflict, match="integrity"):
        service.get_registry(principal())


def test_read_verifies_checkpoint_and_tail_while_audit_verifies_earlier_revisions(
    service: BenchmarkService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from regimex.infrastructure import benchmark_journal

    monkeypatch.setattr(benchmark_journal, "_CHECKPOINT_INTERVAL", 2)
    reserved(service, tmp_path)
    service.start_selection(principal(), "fresh")
    head = service.get_registry(principal())
    with service.database.connection() as connection:
        assert benchmark_journal.audit_registry(connection) == head
        assert connection.execute(
            "SELECT revision FROM regimex_benchmark_checkpoint"
        ).fetchone() == (2,)
        connection.execute("ALTER TABLE regimex_benchmark_revisions DISABLE TRIGGER USER")
        connection.execute("UPDATE regimex_benchmark_revisions SET document='{}' WHERE revision=1")
        connection.execute("ALTER TABLE regimex_benchmark_revisions ENABLE TRIGGER USER")
    assert service.get_registry(principal()) == head
    with service.database.connection() as connection, pytest.raises(Conflict, match="integrity"):
        benchmark_journal.audit_registry(connection)
    with service.database.connection() as connection:
        connection.execute("UPDATE regimex_benchmark_checkpoint SET registry='{}'")
    with pytest.raises(Conflict, match="checkpoint failed integrity"):
        service.get_registry(principal())


def test_migration_adopts_a_full_snapshot_without_changing_its_identity(
    service: BenchmarkService,
) -> None:
    from psycopg.types.json import Jsonb

    from regimex.benchmarks import BenchmarkRegistry, attest_history
    from regimex.infrastructure.benchmark_journal import audit_registry

    registry = attest_history(
        BenchmarkRegistry(),
        source_namespaces=("fixture",),
        attested_by="admin",
        statement="Historical inventory.",
        at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    snapshot = RegistryRevision(revision=0, previous_sha256=None, registry=registry)
    old_document = snapshot.model_dump(mode="json")
    old_sha = content_hash(old_document)
    with service.database.connection() as connection:
        before_workspace_search(connection)
        connection.execute("DROP TABLE regimex_benchmark_checkpoint")
        connection.execute("UPDATE alembic_version SET version_num='0019_attempt_history'")
        connection.execute(
            "INSERT INTO regimex_benchmark_revisions VALUES (0,%s,NULL,%s)",
            (old_sha, Jsonb(old_document)),
        )
    service.database.migrate()
    with service.database.connection() as connection:
        assert connection.execute(
            "SELECT revision FROM regimex_benchmark_checkpoint"
        ).fetchone() == (0,)
        assert audit_registry(connection).sha256 == old_sha
    updated = service.attest(principal(), ("fixture",), "Complete inventory after upgrade.")
    with service.database.connection() as connection:
        assert audit_registry(connection) == updated
        assert connection.execute(
            "SELECT previous_sha256 FROM regimex_benchmark_revisions WHERE revision=1"
        ).fetchone() == (old_sha,)


def test_source_run_identity_prevents_a_renamed_resampled_benchmark(
    service: BenchmarkService, tmp_path: Path
) -> None:
    development = dataset(service, tmp_path, "development", 1)
    final = dataset(service, tmp_path, "final", 10, run_id="development-0")
    references(service, tmp_path, final, "test")
    service.register_dataset_history(principal(), development.dataset_id)
    service.attest(principal(), ("benchmark-fixtures",), "Complete fixture history.")
    with pytest.raises(Conflict, match="overlaps"):
        service.reserve(principal(), "fresh", final.dataset_id, "final-test")


def test_concurrent_training_intake_and_freeze_cannot_both_succeed(
    service: BenchmarkService, tmp_path: Path
) -> None:
    development, _ = reserved(service, tmp_path)
    registered = model(service, tmp_path, development)
    service.start_selection(principal(), "fresh")

    def freeze() -> bool:
        try:
            service.freeze(principal(), "fresh", registered.model_version_id)
            return True
        except Conflict:
            return False

    def submit() -> bool:
        try:
            catalog(service).submit(
                principal(),
                training(development),
                idempotency_key="racing",
                request_sha256="a" * 64,
            )
            return True
        except Forbidden:
            return False

    with ThreadPoolExecutor(max_workers=2) as executor:
        freezing, submitting = executor.submit(freeze), executor.submit(submit)
        assert freezing.result() != submitting.result()


def test_renewed_attestation_cannot_drop_immutable_reserved_or_frozen_source_scope(
    service: BenchmarkService, tmp_path: Path
) -> None:
    development = dataset(
        service, tmp_path, "development", 1, source_namespace="development-source"
    )
    final = dataset(service, tmp_path, "final", 10, source_namespace="final-source")
    references(service, tmp_path, final, "test")
    service.register_dataset_history(principal(), development.dataset_id)
    original_scope = ("development-source", "final-source")
    service.attest(principal(), original_scope, "Original isolated fixture inventory.")
    reserved = service.reserve(principal(), "fresh", final.dataset_id, "final-test")
    registered = model(service, tmp_path, development)
    extra = dataset(service, tmp_path, "extra", 30, source_namespace="new-source")
    service.register_dataset_history(principal(), extra.dataset_id)
    incomplete_scope = ("development-source", "new-source")
    complete_scope = (*original_scope, "new-source")

    def attest(scope: tuple[str, ...]) -> None:
        service.attest(principal(), scope, "Renewed isolated fixture inventory.")

    incomplete = service.attest(
        principal(), incomplete_scope, "Incomplete benchmark-source inventory."
    )
    assert incomplete.registry.history_attestation is not None
    assert "final-source" not in incomplete.registry.history_attestation.source_namespaces
    assert reserved.reservation.inventory_attestation.source_namespaces == original_scope
    with pytest.raises(Forbidden, match="scope"):
        service.start_selection(principal(), "fresh")
    attest(complete_scope)
    service.start_selection(principal(), "fresh")
    attest(incomplete_scope)
    assert service.selection_benchmarks(principal(), development.dataset_id) == ()
    with pytest.raises(Forbidden, match="scope"):
        service.authorize_selection(principal(), training(development), development)
    with pytest.raises(Forbidden, match="scope"):
        service.freeze(principal(), "fresh", registered.model_version_id)
    attest(complete_scope)
    assert service.selection_benchmarks(principal(), development.dataset_id) == ("fresh",)
    frozen = service.freeze(principal(), "fresh", registered.model_version_id)
    assert frozen.reservation.freeze is not None
    assert frozen.reservation.freeze.inventory_attestation.source_namespaces == complete_scope
    attest(incomplete_scope)
    with pytest.raises(Forbidden, match="scope"):
        service.open(principal(), "fresh")
    attest(complete_scope)
    service.open(principal(), "fresh")
    attest(incomplete_scope)
    with pytest.raises(Forbidden, match="scope"):
        service.authorize_final_evaluation(principal(), "fresh", registered.model_version_id)
    attest(complete_scope)
    assert (
        service.authorize_final_evaluation(
            principal(), "fresh", registered.model_version_id
        ).partition
        == "test"
    )


def test_freezing_requires_all_registered_weights_to_match_the_manifest(
    service: BenchmarkService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from regimex.infrastructure.object_store import ObjectIntegrityError

    development, _ = reserved(service, tmp_path)
    registered = model(service, tmp_path, development)
    missing_weights = {role: info for role, info in registered.members.items() if role != "weights"}
    monkeypatch.setattr(
        service.database,
        "get_model",
        lambda _: registered.model_copy(update={"members": missing_weights}),
    )
    with pytest.raises(ObjectIntegrityError, match="membership"):
        service.freeze(principal(), "fresh", registered.model_version_id)


def test_benchmark_cards_bind_reservation_and_freeze_to_catalog_rows(
    service: BenchmarkService, tmp_path: Path
) -> None:
    from psycopg import sql
    from psycopg.types.json import Jsonb

    development, _ = reserved(service, tmp_path)
    registered = model(service, tmp_path, development)
    service.start_selection(principal(), "fresh")
    service.freeze(principal(), "fresh", registered.model_version_id)
    with service.database.connection() as writer:
        service.repository.lock(writer)
        assert service.get_benchmark(principal(), "fresh").frozen_choice is not None
    for table, field, changed in (
        ("regimex_benchmark_bindings", "dataset_id", "other-split"),
        ("regimex_benchmark_bindings", "reference_sha256", "9" * 64),
        ("regimex_benchmark_choices", "model_version_id", "other-model"),
        ("regimex_benchmark_choices", "bundle_sha256", "9" * 64),
    ):
        with service.database.connection() as connection:
            name = sql.Identifier(table)
            connection.execute(sql.SQL("ALTER TABLE {} DISABLE TRIGGER USER").format(name))
            connection.execute(
                sql.SQL(
                    "UPDATE {} SET document=jsonb_set(document,%s,%s) WHERE benchmark_id='fresh'"
                ).format(name),
                ([field], Jsonb(changed)),
            )
            with pytest.raises(Conflict):
                service.repository.view(
                    connection, service.repository.load(connection), principal().owner_id, "fresh"
                )
            connection.rollback()


def test_exposure_import_after_reservation_checks_unexposed_partitions(
    service: BenchmarkService, tmp_path: Path
) -> None:
    owner = principal()
    _, final = reserved(service, tmp_path)
    prior = service.get_registry(owner)
    member = next(item for item in final.manifest.members if item.partition == "train")
    history = DatasetHistory(
        dataset_id="outside",
        dataset_sha256="c" * 64,
        recorded_at=datetime.now(UTC),
        memberships=(PartitionMembership(partition="external", member=benchmark_member(member)),),
    )
    with pytest.raises(Conflict, match="overlaps"):
        service.import_history(owner, history)
    assert service.get_registry(owner) == prior


@pytest.mark.parametrize("recorded", ["current", "unscoped", "moved-partition"])
def test_imported_history_can_bind_identical_local_dataset_without_duplicate_exposure(
    service: BenchmarkService, tmp_path: Path, recorded: str
) -> None:
    owner = principal()
    local = dataset(service, tmp_path, "returning", 1)

    def recorded_member(item: SnapshotMember) -> PartitionMembership:
        member = benchmark_member(item)
        if recorded != "current":
            member = member.model_copy(update={"seed_namespace": None})
        partition = (
            "external"
            if recorded == "moved-partition" and item.partition == "train"
            else item.partition
        )
        return PartitionMembership(partition=partition, member=member)

    history = DatasetHistory(
        dataset_id=local.dataset_id,
        dataset_sha256=local.manifest.content_sha256,
        recorded_at=datetime.now(UTC),
        memberships=tuple(recorded_member(item) for item in local.manifest.members),
    )
    imported = service.import_history(owner, history)
    if recorded == "moved-partition":
        with pytest.raises(Conflict, match="imported exposure history differs"):
            service.register_dataset_history(owner, local.dataset_id)
        assert service.get_registry(owner) == imported
        return
    assert service.register_dataset_history(owner, local.dataset_id) == imported
    assert service.register_dataset_history(owner, local.dataset_id) == imported
    with service.database.connection() as connection:
        assert connection.execute(
            "SELECT dataset_id FROM regimex_benchmark_history_datasets"
        ).fetchall() == [(local.dataset_id,)]
