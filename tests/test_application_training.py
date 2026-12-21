"""Registered training, independent validation and saved candidate verification."""

import json
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import Mock, patch

import pytest
from pydantic import JsonValue
from support.experiments import with_boolean_step

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from regimex.application.training import (
    SharedSelectionEvaluator,
    TrainingRequest,
    TrainingSession,
    observation_inputs,
    train_candidate,
)
from regimex.application.training_progress import PROGRESS_FILENAME, record_training_progress
from regimex.backends.baseline import BaselineBackend
from regimex.benchmarks import DirectionSemantics
from regimex.data_catalog import (
    DatasetManifest,
    Partition,
    RawTrainingData,
    ReferencePayload,
    ReferenceSet,
    SourceSnapshot,
    SplitGroup,
    TrainingCatalog,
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
from regimex.evaluation import segment_macro_f1
from regimex.exports import ExportPayloadV2, seal_export
from regimex.features import DoubleArray
from regimex.model_bundles import ModelBundle, verify_model_bundle
from regimex.model_contracts import FitResult, LoadedPredictor, ObservationInputs
from regimex.model_registry import (
    ArchitectureRegistry,
    InferenceRuntime,
    TrainingPolicy,
    TrainingRuntime,
    baseline_descriptor,
)
from regimex.segmentation import DECODER_VERSION
from regimex.storage import digest

PROFILE = AnalysisConfig()


def source(index: int, *, inactive: bool = False) -> SourceSnapshot:
    # Deliberate direction fixtures test implementation, not simulator realism or quality.
    value = json.loads((Path(__file__).parent / "fixtures" / "experiment-v2.json").read_text())
    value.pop("content_sha256")
    identifier = f"fixture-{index}"
    for name in ("snapshot_id", "run_id", "configuration_id"):
        value["source"][name] = identifier
    value["producer"]["name"] = "training-behavior-fixture"
    value["time_grid"].update(origin=0.0, bin_width=1.0, completed_horizon=192.0, step_count=192)
    template = value["observations"][0]
    initial = 100.0 + index * 10
    value["instruments"][0]["initial_price"] = initial
    value["observations"] = [
        {
            **template,
            "step": step,
            "last_price": initial + (step if step < 64 else 128 - step if step < 128 else 0),
            "trade_count": 1,
            "trade_volume": 1.0,
            "price_state": "observed",
        }
        for step in range(192)
    ]
    if inactive:
        for row in value["observations"]:
            row.update(last_price=initial, trade_count=0, trade_volume=0.0, price_state="carried")
    return SourceSnapshot(
        source_namespace="behavior-fixtures",
        split_group=SplitGroup(namespace="fixture-seeds", group_id=identifier, seed=index),
        export=seal_export(ExportPayloadV2.model_validate_json(json.dumps(value))),
    )


def training_catalog(*, inactive_validation: bool = False) -> TrainingCatalog:
    sources = (source(0), source(1, inactive=inactive_validation), source(2))
    partitions: tuple[Partition, ...] = ("train", "validation", "test")
    dataset = seal_dataset(
        "training-fixture",
        tuple(
            create_snapshot_member(item, partition)
            for item, partition in zip(sources, partitions, strict=True)
        ),
    )
    sets: list[ReferenceSet] = []
    documents: dict[str, DirectionAnnotations] = {}
    for member, item in zip(dataset.members[:2], sources[:2], strict=True):
        human = member.partition == "validation"
        rows = item.export.observations
        directions: tuple[tuple[int, int, Direction | None], ...] = (
            (0, 64, Direction.GROWTH),
            (64, 128, Direction.DECLINE),
            (128, 192, Direction.SIDEWAYS),
        )
        if human and inactive_validation:
            directions = ((0, len(rows), None),)
        document = DirectionAnnotations(
            experiment_id=member.snapshot_id,
            policy="human-directions/1.0" if human else "retrospective-directions/3.0",
            policy_config=PROFILE.model_dump(mode="json"),
            reference_kind="human" if human else "automatic",
            reviewer="fixture-reviewer" if human else None,
            intervals=tuple(
                DirectionInterval(
                    instrument_id="A/Q",
                    start=start,
                    stop=stop,
                    direction=direction,
                    status="observed" if direction is not None else "no_trades",
                    statistics=summarize_interval(rows, start, stop),
                )
                for start, stop, direction in directions
            ),
        )
        documents[member.snapshot_id] = document
        sets.append(
            seal_reference_set(
                ReferencePayload(
                    reference_set_id=f"{member.partition}-reference",
                    dataset_sha256=dataset.content_sha256,
                    partition=member.partition,
                    kind=document.reference_kind,
                    policy=document.policy,
                    semantics=DirectionSemantics(
                        profile_sha256=analysis_profile_hash(PROFILE),
                        decoder_version=DECODER_VERSION,
                    ),
                    analysis_profile=PROFILE,
                    reviewer=document.reviewer,
                    blind_review=human,
                    independent=human,
                    members=(create_reference_member(member, document),),
                )
            )
        )

    def read_snapshot(member: object) -> SourceSnapshot:
        for candidate, item in zip(dataset.members, sources, strict=True):
            if candidate == member:
                assert candidate.partition != "test", "training opened test observations"
                return item
        raise AssertionError("unknown snapshot request")

    def read_reference(reference: ReferenceSet, member: object) -> DirectionAnnotations:
        assert reference.partition != "test", "training opened final references"
        return documents[reference.members[0].snapshot_id]

    return TrainingCatalog(
        dataset,
        sets[0],
        sets[1],
        snapshot_reader=read_snapshot,
        reference_reader=read_reference,
    )


def prepared_data(*, inactive_validation: bool = False) -> tuple[RawTrainingData, DatasetManifest]:
    catalog = training_catalog(inactive_validation=inactive_validation)
    return catalog.load(), catalog.dataset


def request() -> TrainingRequest:
    return TrainingRequest(
        run_id="fixture-run",
        model_version_id="candidate-1",
        architecture_id="baseline",
        parameters={"regularization": [1.0], "context_sizes": [4, 16]},
        policy=TrainingPolicy(optimizer="lbfgs", seeds=(11,)),
        training_runtime=TrainingRuntime(threads=1),
        verification_runtime=InferenceRuntime(threads=1),
        analysis_profile_id=DEFAULT_ANALYSIS_PROFILE,
        build_id="fixture-build",
    )


def test_training_from_catalog_verifies_the_same_bundle_as_standalone_data(tmp_path: Path) -> None:
    from unittest.mock import patch

    from regimex.exports import ExportObservation

    catalog = training_catalog()
    registry = ArchitectureRegistry((baseline_descriptor(),))
    with patch.object(
        ExportObservation, "model_validate", wraps=ExportObservation.model_validate
    ) as parse:
        digests = [
            train_candidate(
                data, request(), tmp_path / name, registry=registry, worker_id="fixture-worker"
            ).manifest_sha256
            for name, data in (("catalog", catalog), ("standalone", catalog.load()))
        ]
        assert parse.call_count == 0
    assert digests[0] == digests[1]


def test_training_session_prepares_once_and_keeps_fits_independent(tmp_path: Path) -> None:
    from regimex.mixed_scores import MIXED_SELECTION_PROTOCOL

    registry = ArchitectureRegistry((baseline_descriptor(),))
    with patch(
        "regimex.application.training.observation_inputs", wraps=observation_inputs
    ) as group:
        session = TrainingSession(training_catalog(), registry=registry)
        first = session.fit(request(), tmp_path / "first", worker_id="local")
        alternate = request().model_copy(update={"parameters": {"regularization": [0.1]}})
        changed = session.fit(alternate, tmp_path / "second", worker_id="local")
        last = session.fit(request(), tmp_path / "last", worker_id="local")
        assert group.call_count == 2  # Train and validation, independent of the number of fits.
    assert first.manifest_sha256 == last.manifest_sha256 != changed.manifest_sha256
    with pytest.raises(ValueError, match="selection protocol"):
        session.fit(
            request().model_copy(update={"selection_protocol": MIXED_SELECTION_PROTOCOL}),
            tmp_path / "mixed",
            worker_id="local",
        )
    assert not (tmp_path / "mixed").exists()
    with pytest.raises(ValueError, match="analysis profile"):
        session.fit(
            request().model_copy(update={"analysis_profile_id": "direction-32/2.3"}),
            tmp_path / "different-profile",
            worker_id="local",
        )
    assert not (tmp_path / "different-profile").exists()


@pytest.mark.parametrize("fault", ["wrong dtype", "different values", "wrong shape"])
def test_session_verifies_restored_values_without_decoding_them_again(
    tmp_path: Path, fault: str
) -> None:
    original = BaselineBackend.load_bundle

    def broken_load(
        backend: BaselineBackend, path: Path, *, manifest_sha256: str, runtime: InferenceRuntime
    ) -> LoadedPredictor:
        real = original(backend, path, manifest_sha256=manifest_sha256, runtime=runtime)
        restored = Mock(wraps=real)
        for field in ("architecture_id", "implementation_version", "class_names", "analysis"):
            setattr(restored, field, getattr(real, field))

        def faulty_predictions(
            inputs: ObservationInputs, *, runtime: InferenceRuntime
        ) -> DoubleArray:
            values = real.predict(inputs, runtime=runtime)
            if fault == "wrong dtype":
                return cast(DoubleArray, values.astype(np.float32))
            if fault == "wrong shape":
                return values[:-1]
            return cast(DoubleArray, np.roll(values, 1, axis=1))

        restored.predict.side_effect = faulty_predictions
        return restored

    session = TrainingSession(
        training_catalog(), registry=ArchitectureRegistry((baseline_descriptor(),))
    )
    output = tmp_path / "changed"
    with (
        patch.object(BaselineBackend, "load_bundle", broken_load),
        pytest.raises(ValueError, match=r"float64|invalid class scores|predictions changed"),
    ):
        session.fit(request(), output, worker_id="local")
    assert not output.exists()


@pytest.mark.parametrize("changed", ["step", "threads"])
def test_training_rejects_boolean_integers_before_fitting(tmp_path: Path, changed: str) -> None:
    data, _ = prepared_data()
    job = request()
    if changed == "step":
        sample, *other = data.train
        copied = sample.model_copy(update={"export": with_boolean_step(sample.export)})
        data = data.model_copy(update={"train": (copied, *other)})
    else:
        runtime = job.training_runtime.model_copy(update={"threads": True})
        job = job.model_copy(update={"training_runtime": runtime})
    with pytest.raises(ValueError, match=changed):
        train_candidate(
            data,
            job,
            tmp_path / "candidate",
            registry=ArchitectureRegistry((baseline_descriptor(),)),
            worker_id="fixture-worker",
        )
    assert not (tmp_path / "candidate").exists()


def test_standalone_training_rechecks_copied_data(tmp_path: Path) -> None:
    data, _ = prepared_data()
    changed = data.model_copy(
        update={"validation": data.train, "validation_references": data.labels}
    )
    with pytest.raises(ValueError, match="duplicate snapshot identities"):
        train_candidate(
            changed,
            request(),
            tmp_path / "candidate",
            registry=ArchitectureRegistry((baseline_descriptor(),)),
            worker_id="fixture-worker",
        )
    assert not (tmp_path / "candidate").exists()


def test_training_uses_generic_registry_shared_selection_and_independent_references(
    tmp_path: Path,
) -> None:
    data, dataset = prepared_data()
    registry = ArchitectureRegistry((baseline_descriptor(),))
    with record_training_progress(tmp_path) as record:
        result = train_candidate(
            data,
            request(),
            tmp_path / "candidate",
            registry=registry,
            worker_id="fixture-worker",
            on_history=record,
        )
        history = [
            json.loads(row) for row in (tmp_path / PROGRESS_FILENAME).read_bytes().splitlines()
        ]
        assert (
            history == json.loads((tmp_path / "candidate/history.json").read_bytes())["candidates"]
        )
    assert result.dataset_sha256 == dataset.content_sha256
    assert result.quality_status == "validation_only"
    assert result.fit_statistics.fit_seconds > 0
    assert result.fit_statistics.verification_predict_seconds is not None
    assert result.fit_statistics.verification_predict_seconds > 0
    assert result.fit_statistics.peak_rss_bytes is None
    assert (result.fit_statistics.train_rows, result.fit_statistics.validation_rows) == (192, 192)
    bundle = verify_model_bundle(
        tmp_path / "candidate",
        manifest_sha256=result.manifest_sha256,
        architecture_id="baseline",
        implementation_version=baseline_descriptor().implementation_version,
    )
    assert bundle.training.labels.kind == "automatic"
    assert bundle.training.validation_references.kind == "human"
    assert (
        bundle.training.validation_references.content_sha256 == result.validation_reference_sha256
    )
    assert bundle.training.validation_segment_macro_f1 == result.validation_segment_macro_f1
    loaded = BaselineBackend().load_bundle(
        tmp_path / "candidate",
        manifest_sha256=result.manifest_sha256,
        runtime=request().verification_runtime,
    )
    inputs = observation_inputs(data.validation)
    probabilities = loaded.predict(inputs, runtime=request().verification_runtime)
    evaluator = SharedSelectionEvaluator(
        inputs, (data.validation[0].annotations.intervals,), PROFILE, "human"
    )
    assert evaluator(probabilities) == result.validation_segment_macro_f1
    selected = max(history, key=lambda row: row["validation_segment_macro_f1"])
    report = evaluator.evaluate(probabilities)
    agreement = report["interval_agreement"]
    assert isinstance(agreement, dict)
    assert selected["validation_interval_agreement"] == agreement["macro"]
    assert not hasattr(inputs, "labels") and not hasattr(inputs.info[0], "seed")


def test_unavailable_training_journal_does_not_interrupt_fitting(tmp_path: Path) -> None:
    attempt = tmp_path / "missing"
    with record_training_progress(attempt) as record:
        record({"epoch": 1, "training_loss": 1.0})
        attempt.mkdir()
        record({"epoch": 2, "training_loss": 0.9})
    assert not (attempt / PROGRESS_FILENAME).exists()


@pytest.mark.parametrize("shape", [(191, 3), (192, 2)])
def test_shared_evaluator_rejects_lost_timestamps_and_wrong_class_shape(
    shape: tuple[int, ...],
) -> None:
    data, _ = prepared_data()
    evaluator = SharedSelectionEvaluator(
        observation_inputs(data.validation),
        (data.validation[0].annotations.intervals,),
        PROFILE,
        "human",
    )
    with pytest.raises(ValueError, match="invalid class scores"):
        evaluator(np.full(shape, 1 / 3, dtype=np.float64))


def test_training_requires_an_observed_validation_interval_before_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, _ = prepared_data(inactive_validation=True)

    def unexpected_fit(*args: object, **kwargs: object) -> FitResult:
        pytest.fail("The backend started fitting without a scorable validation reference.")

    monkeypatch.setattr(BaselineBackend, "fit", unexpected_fit)
    output = tmp_path / "candidate"
    with pytest.raises(ValueError, match="validation interval with an observed direction"):
        train_candidate(
            data,
            request(),
            output,
            registry=ArchitectureRegistry((baseline_descriptor(),)),
            worker_id="test",
        )
    assert not output.exists()


def test_failed_restoration_never_exposes_a_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, _ = prepared_data()

    def broken_load(*args: object, **kwargs: object) -> LoadedPredictor:
        raise ValueError("codec restoration failed")

    monkeypatch.setattr(BaselineBackend, "load_bundle", broken_load)
    with pytest.raises(ValueError, match="codec restoration failed"):
        train_candidate(
            data,
            request(),
            tmp_path / "candidate",
            registry=ArchitectureRegistry((baseline_descriptor(),)),
            worker_id="test",
        )
    assert not (tmp_path / "candidate").exists()
    assert not list(tmp_path.glob(".candidate-*"))


def test_candidate_must_fit_the_inference_cache_including_metadata(tmp_path: Path) -> None:
    from regimex.resource_limits import ResourceBudgetExceeded

    dataset, _ = prepared_data()
    registry = ArchitectureRegistry((baseline_descriptor(),))
    spec = request()
    reference = tmp_path / "reference"
    train_candidate(dataset, spec, reference, registry=registry, worker_id="test")
    total = sum(path.stat().st_size for path in reference.rglob("*") if path.is_file())
    limited = spec.model_copy(
        update={
            "verification_runtime": InferenceRuntime(threads=1, model_cache_budget_bytes=total - 1)
        }
    )
    output = tmp_path / "too-large"
    with pytest.raises(ResourceBudgetExceeded, match="inference cache budget"):
        train_candidate(dataset, limited, output, registry=registry, worker_id="test")
    assert not output.exists()


def test_unverified_backend_score_is_rejected_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, _ = prepared_data()
    original = BaselineBackend.fit

    def misreported_fit(*args: object, **kwargs: object) -> FitResult:
        fitted = original(*args, **kwargs)  # type: ignore[arg-type]
        return replace(fitted, validation_score=-0.5)

    monkeypatch.setattr(BaselineBackend, "fit", misreported_fit)
    with pytest.raises(ValueError, match="selection score differs"):
        train_candidate(
            data,
            request(),
            tmp_path / "candidate",
            registry=ArchitectureRegistry((baseline_descriptor(),)),
            worker_id="test",
        )
    assert not (tmp_path / "candidate").exists()


def test_evaluator_scores_the_shared_decoded_intervals() -> None:
    data, _ = prepared_data()
    evaluator = SharedSelectionEvaluator(
        observation_inputs(data.validation),
        (data.validation[0].annotations.intervals,),
        PROFILE,
        "human",
    )
    # Class order is sideways, growth, decline; every direction spans 64 steps.
    probabilities = np.full((192, 3), 0.001, dtype=np.float64)
    for start, stop, column in ((0, 64, 1), (64, 128, 2), (128, 192, 0)):
        probabilities[start:stop, column] = 0.998
    assert evaluator(cast(DoubleArray, probabilities)) == 1.0
    assert (
        evaluator.evaluate(probabilities, include_validation_diagnostics=True)[
            "validation_examples"
        ]
        == {}
    )
    flat = np.full((192, 3), 0.001, dtype=np.float64)
    flat[:, 0] = 0.998
    assert evaluator(cast(DoubleArray, flat)) < 1.0
    examples = evaluator.evaluate(flat, include_validation_diagnostics=True)["validation_examples"]
    assert isinstance(examples, dict) and set(examples) == {"sideways", "growth", "decline"}
    growth = examples["growth"]
    assert isinstance(growth, dict)
    assert (growth["missed_start"], growth["missed_stop"], growth["window_start"]) == (0, 64, 0)
    assert growth["prices"] == [row.last_price for row in evaluator.inputs.observations[0][:96]]
    assert growth["prediction"] == [{"start": 0, "stop": 192, "label": "sideways"}]
    assert growth["reference"] == [
        {"start": 0, "stop": 64, "label": "growth"},
        {"start": 64, "stop": 128, "label": "decline"},
    ]


@pytest.mark.parametrize("inactive", [False, True])
def test_checkpoint_score_matches_pooled_report_without_boundary_diagnostics(
    inactive: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, _ = prepared_data(inactive_validation=inactive)
    snapshots = (*data.train, *data.validation)
    inputs = observation_inputs(snapshots)
    evaluator = SharedSelectionEvaluator(
        inputs, tuple(item.annotations.intervals for item in snapshots), PROFILE, "human"
    )
    monkeypatch.setattr(
        "regimex.segmentation.observation_blocks",
        lambda *_: pytest.fail("evaluation rescanned an immutable observation grid"),
    )
    flat = np.zeros((inputs.row_count, 3), dtype=np.float64)
    flat[:, 0] = 1
    _, full_intervals = evaluator._decode(flat)
    assert all(
        isinstance(item, DirectionInterval) for sequence in full_intervals for item in sequence
    )
    expected = segment_macro_f1(evaluator.references, full_intervals)
    monkeypatch.setattr(
        "regimex.segmentation.summarize_interval",
        lambda *_: pytest.fail("evaluation recalculated interval statistics"),
    )
    report = evaluator.evaluate(flat)
    assert report["segment_macro_f1"] == expected
    agreement = report["interval_agreement"]
    assert isinstance(agreement, dict)
    monkeypatch.setattr(
        "regimex.evaluation._interval_diagnostics",
        lambda *_: pytest.fail("checkpoint scoring computed full-report diagnostics"),
    )
    assert evaluator(flat) == expected
    with patch.object(
        SharedSelectionEvaluator,
        "_decode",
        autospec=True,
        side_effect=SharedSelectionEvaluator._decode,
    ) as decode:
        measured = evaluator.checkpoint_scores(flat)
        decode.assert_called_once()
    assert measured.validation_segment_macro_f1 == expected
    assert measured.validation_interval_agreement == agreement["macro"]
    # A reused grid still checks newly supplied scores, even on an unavailable step.
    flat[-1, 0] = np.nan
    with pytest.raises(ValueError, match="invalid class scores"):
        evaluator(flat)


type EvaluationInput = tuple[dict[str, JsonValue], Mock, ModelBundle]


@pytest.fixture
def evaluation_input(tmp_path: Path) -> EvaluationInput:
    from datetime import UTC, datetime
    from uuid import uuid4

    from test_model_bundles import bundle

    from regimex.admin_contracts import (
        AnnotationObject,
        CatalogBinding,
        DatasetRecord,
        EvaluationSpec,
        ReferenceSetRecord,
    )
    from regimex.infrastructure.object_store import ObjectInfo
    from regimex.service_contracts import ModelRecord

    catalog = training_catalog()
    ids = tuple(uuid4() for _ in catalog.dataset.members)
    dataset = DatasetRecord(
        dataset_id=catalog.dataset.dataset_id,
        owner_id="owner",
        manifest=catalog.dataset,
        snapshot_ids=ids,
        created_at=datetime.now(UTC),
    )
    member = dataset.manifest.members[1]
    source = catalog.snapshot_reader(member)
    assert isinstance(source, SourceSnapshot)
    (tmp_path / "snapshot.json").write_text(source.export.model_dump_json())
    binding = CatalogBinding(
        snapshot_id=ids[1], source_namespace=member.source_namespace, split_group=member.split_group
    )
    references = catalog.validation_references
    reference_member = references.members[0]
    document = catalog.reference_reader(references, reference_member)
    (tmp_path / "annotation.json").write_text(document.model_dump_json())
    annotation = AnnotationObject(
        source_namespace=member.source_namespace,
        snapshot_id=member.snapshot_id,
        object=ObjectInfo(
            key="annotation.json",
            size_bytes=(tmp_path / "annotation.json").stat().st_size,
            sha256=reference_member.annotations_sha256,
            version_id="one",
        ),
    )
    registered = ReferenceSetRecord(
        dataset_id=dataset.dataset_id,
        owner_id="owner",
        references=references,
        annotations=(annotation,),
        created_at=dataset.created_at,
    )
    manifest = bundle(tmp_path / "model")
    manifest = manifest.model_copy(
        update={
            "analysis_profile_sha256": references.semantics.profile_sha256,
            "decoder_version": references.semantics.decoder_version,
            "training": manifest.training.model_copy(
                update={"validation_dataset_sha256": dataset.manifest.content_sha256}
            ),
        }
    )
    assert manifest.training.dataset_sha256 != dataset.manifest.content_sha256
    runtime = InferenceRuntime(threads=1)
    manifest_path = tmp_path / "model" / "manifest.json"
    manifest_sha256 = digest(manifest_path)
    model = ModelRecord(
        model_version_id=manifest.model_version_id,
        bundle_sha256=manifest_sha256,
        manifest=ObjectInfo(
            key="model/manifest.json",
            size_bytes=manifest_path.stat().st_size,
            sha256=manifest_sha256,
            version_id="one",
        ),
        members={},
        inference_runtime=runtime,
        inference_policy_sha256=runtime.policy_sha256,
        created_at=dataset.created_at,
        architecture_id="baseline",
    )
    predictor = Mock(analysis=references.analysis_profile)
    predictor.predict.return_value = np.tile([1.0, 0.0, 0.0], (member.step_count, 1))
    spec = EvaluationSpec(
        dataset_id=dataset.dataset_id,
        reference_set_id=references.reference_set_id,
        model_version_id=model.model_version_id,
        partition="validation",
    )
    payload: dict[str, JsonValue] = {
        "owner_id": "owner",
        "spec": spec.model_dump(mode="json"),
        "inputs": {
            "dataset": dataset.model_dump(mode="json"),
            "model": model.model_dump(mode="json"),
            "reference_sets": [registered.model_dump(mode="json")],
            "snapshots": [{"path": "snapshot.json", "binding": binding.model_dump(mode="json")}],
            "annotations": [
                {
                    "path": "annotation.json",
                    "snapshot_id": member.snapshot_id,
                    "source_namespace": member.source_namespace,
                }
            ],
        },
    }
    return payload, predictor, manifest


def test_worker_evaluates_a_separate_pinned_validation_population(
    tmp_path: Path, evaluation_input: EvaluationInput
) -> None:
    from regimex.application.admin_computation import compute

    payload, predictor, manifest = evaluation_input
    with patch(
        "regimex.application.analysis_computation.restore_predictor",
        return_value=(predictor, manifest),
    ):
        result = compute(payload, tmp_path)
    path = tmp_path / "output/evaluation.json"
    assert result == {"report_path": "output/evaluation.json", "report_sha256": digest(path)}
    report = json.loads(path.read_bytes())
    assert report["dataset_sha256"] == manifest.training.validation_population_sha256


@pytest.mark.parametrize(
    "damage",
    [
        "owner",
        "dataset",
        "duplicate",
        "missing",
        "model",
        "runtime",
        "publication",
        "wrong_snapshot_receipt",
        "missing_snapshot",
        "missing_annotation",
        "extra_annotation",
    ],
)
def test_worker_rejects_mismatched_inputs_before_loading_weights(
    tmp_path: Path, evaluation_input: EvaluationInput, damage: str
) -> None:
    from uuid import UUID

    from regimex.admin_contracts import PublicationSpec
    from regimex.application.admin_computation import compute

    payload, predictor, manifest = evaluation_input
    inputs = payload["inputs"]
    assert isinstance(inputs, dict)
    records, model = inputs["reference_sets"], inputs["model"]
    assert isinstance(records, list) and isinstance(records[0], dict) and isinstance(model, dict)
    if damage == "owner":
        records[0]["owner_id"] = "another-owner"
    elif damage == "dataset":
        records[0]["dataset_id"] = "another-dataset"
    elif damage == "duplicate":
        records.append(records[0])
    elif damage == "missing":
        records.clear()
    elif damage == "runtime":
        model["inference_policy_sha256"] = "b" * 64
    elif damage == "wrong_snapshot_receipt":
        files = inputs["snapshots"]
        assert isinstance(files, list) and isinstance(files[0], dict)
        files[0]["snapshot_id"] = str(UUID(int=999))
    elif damage == "missing_snapshot":
        inputs["snapshots"] = []
    elif damage == "missing_annotation":
        inputs["annotations"] = []
    elif damage == "extra_annotation":
        paths = inputs["annotations"]
        assert isinstance(paths, list) and isinstance(paths[0], dict)
        paths.append({**paths[0], "source_namespace": "another-source"})
    else:
        model["model_version_id"] = "another-version"
        if damage == "publication":
            payload["inputs"] = {"model": model}
            payload["spec"] = PublicationSpec(
                model_version_id=manifest.model_version_id,
                evaluation_run_id=UUID(int=42),
            ).model_dump(mode="json")
    with patch(
        "regimex.application.analysis_computation.restore_predictor",
        return_value=(predictor, manifest),
    ) as restore:
        with pytest.raises(ValueError):
            compute(payload, tmp_path)
        restore.assert_not_called()
    assert not (tmp_path / "output").exists()


def test_mixed_checkpoint_checks_source_alignment_before_selection() -> None:
    from regimex.evaluation import MixedIntervalEvaluator
    from regimex.mixed_scores import ReferenceSource

    data, _ = prepared_data()
    samples = (*data.train, *data.validation)
    inputs = observation_inputs(samples)
    identities = tuple(info.experiment_id for info in inputs.info)
    source: ReferenceSource = "simulator"
    sources = (source,) * len(identities)
    mixed = MixedIntervalEvaluator(sources, identities[::-1])
    with pytest.raises(ValueError, match="align"):
        SharedSelectionEvaluator(
            inputs, tuple(s.annotations.intervals for s in samples), PROFILE, "automatic", mixed
        )


def test_mixed_source_assignment_rejects_reordered_snapshots() -> None:
    from regimex.application.training import mixed_interval_evaluator
    from regimex.controlled_drift import drift_annotations, drift_export
    from regimex.data_catalog import LabeledSnapshot, ValidatedAnnotations
    from regimex.directions import MIXED_DIRECTION_POLICY
    from regimex.exports import SnapshotGrid
    from regimex.market_export import sample_snapshot
    from regimex.market_identity import DRIFT_SOURCE_ID
    from regimex.segmentation import annotate

    exports = (
        sample_snapshot(seed=7, steps=96, instruments=1),
        sample_snapshot(seed=12, steps=96, instruments=2),
        drift_export(13, 96),
    )
    snapshots = []
    for export in exports:
        document = (
            drift_annotations(export, PROFILE)
            if export.source.source_id == DRIFT_SOURCE_ID
            else annotate(SnapshotGrid.from_export(export), PROFILE)
        )
        snapshots.append(
            LabeledSnapshot(
                source_namespace="mixed-fixture",
                snapshot_id=export.source.snapshot_id,
                export=export,
                annotations=ValidatedAnnotations(
                    experiment_id=document.experiment_id,
                    policy=MIXED_DIRECTION_POLICY,
                    analysis_profile=PROFILE,
                    reference_kind="automatic",
                    reviewer=None,
                    intervals=document.intervals,
                ),
            )
        )
    samples = tuple(snapshots)
    inputs = observation_inputs(samples)
    mixed = mixed_interval_evaluator(samples, inputs)
    assert mixed.sources == ("simulator", "simulator", "simulator", "known_direction")
    reordered = mixed_interval_evaluator(samples[::-1], observation_inputs(samples[::-1]))
    assert reordered.source_by_group == mixed.source_by_group
    # All grids have the same size, but the first and last sources cannot trade places.
    with pytest.raises(ValueError, match="align"):
        mixed_interval_evaluator(samples[::-1], inputs)
