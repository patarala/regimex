"""A run keeps its selection evidence even when the history cannot be previewed."""

from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest
from pydantic import JsonValue
from test_model_bundles import bundle
from test_operations import NOW, queued

from regimex.admin_contracts import (
    AdminRunRecord,
    EpochProgress,
    ImportedTrainingSpec,
    TrainingMetrics,
    TrainingSpec,
    legacy_repeat_outcomes,
)
from regimex.application.training_metrics import (
    RepeatSummary,
    build_training_metrics,
    repeat_summary,
)
from regimex.backends.epoch_history import EpochRecord
from regimex.contracts import MAX_INPUT_BYTES
from regimex.infrastructure.object_store import ObjectIntegrityError
from regimex.mixed_scores import MIXED_SELECTION_PROTOCOL, MixedIntervalScores, SourceIntervalScore
from regimex.model_bundles import BundleMember, ModelBundle, RepeatOutcome
from regimex.model_registry import (
    FixedUpdatePolicy,
    InferenceRuntime,
    TrainingPolicy,
    TrainingRuntime,
)
from regimex.operations import start_attempt, succeed
from regimex.service_contracts import Conflict, NotFound
from regimex.storage import json_bytes


@pytest.mark.parametrize("schema", [EpochRecord, EpochProgress])
def test_checkpoint_agreement_requires_a_scored_epoch(
    schema: type[EpochRecord | EpochProgress],
) -> None:
    loss_only = {"seed": 1, "epoch": 2, "training_loss": 0.3}
    scored = {**loss_only, "validation_segment_macro_f1": 0.0}
    for row in (loss_only, scored):
        assert "validation_interval_agreement" not in schema.model_validate(row).model_dump()
    with pytest.raises(ValueError, match="scored validation checkpoint"):
        schema.model_validate({**loss_only, "validation_interval_agreement": 0.0})
    with pytest.raises(ValueError, match="validation_interval_agreement"):
        schema.model_validate({**scored, "validation_interval_agreement": 1.01})
    assert (
        schema.model_validate({**scored, "validation_interval_agreement": 0.0}).model_dump()[
            "validation_interval_agreement"
        ]
        == 0.0
    )


@pytest.fixture
def spec() -> TrainingSpec:
    return TrainingSpec(
        dataset_id="dataset-1",
        labels_reference_set_id="train-1",
        validation_reference_set_id="validation-1",
        model_version_id="baseline-1",
        architecture_id="baseline",
        parameters={},
        policy=TrainingPolicy(optimizer="lbfgs", seeds=(11, 23)),
        training_runtime=TrainingRuntime(),
        inference_runtime=InferenceRuntime(),
        analysis_profile_id="direction-32/2.0",
        build_id="build-1",
    )


def manifest_with_history(root: Path, path: str, size: int) -> ModelBundle:
    manifest = bundle(root)
    members = tuple(
        member.model_copy(update={"path": path, "size_bytes": size})
        if member.role == "history"
        else member
        for member in manifest.members
    )
    return manifest.model_copy(update={"members": members})


@pytest.mark.parametrize(
    ("path", "size"), [("history.bin", 10), ("history.json", MAX_INPUT_BYTES + 1)]
)
def test_unavailable_history_keeps_summary_without_reading_member(
    tmp_path: Path, spec: TrainingSpec, path: str, size: int
) -> None:
    manifest = manifest_with_history(tmp_path / "bundle", path, size)

    def unexpected_read(member: BundleMember) -> bytes:
        pytest.fail(f"Attempted to load {member.path}")

    metrics = build_training_metrics(spec, manifest, read_history=unexpected_read)
    assert metrics.selected_seed == manifest.training.selected_seed
    assert metrics.validation_segment_macro_f1 == manifest.training.validation_segment_macro_f1
    assert metrics.history is None and metrics.history_note
    assert metrics.repeat_outcomes == ()


@pytest.mark.parametrize(
    "invalid", [b'{"score": NaN}', b'{"score": 1e999}', b'{"score":0,"score":1}', b"invalid"]
)
def test_invalid_history_cannot_be_committed(
    tmp_path: Path, spec: TrainingSpec, invalid: bytes
) -> None:
    manifest = manifest_with_history(tmp_path / "bundle", "history.json", len(invalid))
    with pytest.raises(ObjectIntegrityError, match="history is invalid JSON"):
        build_training_metrics(spec, manifest, read_history=lambda _: invalid)


def imported_spec(
    manifest: ModelBundle, architecture: str, policy: TrainingPolicy | FixedUpdatePolicy
) -> ImportedTrainingSpec:
    return ImportedTrainingSpec(
        origin="external",
        architecture_id=architecture,
        model_version_id=manifest.model_version_id,
        build_id=manifest.build_id,
        implementation_version=manifest.implementation_version,
        analysis_profile_id=manifest.analysis_profile,
        evidence=manifest.training,
        weights=next(member for member in manifest.members if member.role == "weights"),
        inference_runtime=InferenceRuntime(),
        configuration={"training_policy": policy.model_dump(mode="json")},
    )


def test_plugin_completion_is_available_without_a_chart_or_recorded_policy(tmp_path: Path) -> None:
    manifest = bundle(tmp_path / "bundle")
    outcomes = (
        RepeatOutcome(seed=11, step=8, best_step=5, reason="early_stopping"),
        RepeatOutcome(seed=23, step=12, best_step=12, reason="epoch_limit"),
    )
    evidence = manifest.training.model_copy(update={"repeat_outcomes": outcomes})
    manifest = manifest.model_copy(update={"architecture_id": "test-plugin", "training": evidence})
    spec = imported_spec(manifest, "test-plugin", TrainingPolicy(optimizer="adamw"))
    spec = spec.model_copy(update={"configuration": None})

    def unexpected_read(member: BundleMember) -> bytes:
        pytest.fail(f"Attempted to read the binary history {member.path}")

    metrics = build_training_metrics(spec, manifest, read_history=unexpected_read)
    assert metrics.history is None and metrics.repeat_outcomes == outcomes


@pytest.mark.parametrize("architecture", ("tcn", "segment-moe", "persistence"))
def test_imported_epoch_history_records_each_repeats_stopping_reason(
    tmp_path: Path, architecture: str
) -> None:
    history: dict[str, JsonValue] = {
        "epochs": [
            {"seed": 11, "epoch": 1},
            {"seed": 11, "epoch": 2},
            {"seed": 23, "epoch": 1},
            {"seed": 23, "epoch": 2},
            {"seed": 23, "epoch": 3},
        ]
    }
    payload = json_bytes(history)
    manifest = manifest_with_history(tmp_path / "bundle", "history.json", len(payload))
    policy = TrainingPolicy(optimizer="adamw", seeds=(11, 23), epochs=3, patience=1)
    spec = imported_spec(manifest, architecture, policy)
    metrics = build_training_metrics(spec, manifest, read_history=lambda _: payload)
    assert metrics.repeat_outcomes == (
        RepeatOutcome(seed=11, step=2, reason="early_stopping"),
        RepeatOutcome(seed=23, step=3, reason="epoch_limit"),
    )
    assert not legacy_repeat_outcomes(spec.model_copy(update={"configuration": None}), history)


def test_imported_update_history_records_the_update_limit(tmp_path: Path) -> None:
    manifest = bundle(tmp_path / "bundle")
    policy = FixedUpdatePolicy(seeds=(11, 23), updates=1, validation_updates=(1,))
    spec = imported_spec(manifest, "tcn", policy)
    history: dict[str, JsonValue] = {
        "updates": [{"seed": 11, "update": 1}, {"seed": 23, "update": 1}]
    }
    assert legacy_repeat_outcomes(spec, history) == (
        RepeatOutcome(seed=11, step=1, reason="update_limit"),
        RepeatOutcome(seed=23, step=1, reason="update_limit"),
    )


def test_incomplete_or_rewound_histories_cannot_invent_stopping_reasons(tmp_path: Path) -> None:
    manifest = bundle(tmp_path / "bundle")
    spec = imported_spec(
        manifest, "tcn", FixedUpdatePolicy(seeds=(11, 23), updates=5, validation_updates=(5,))
    )
    assert not legacy_repeat_outcomes(
        spec, {"updates": [{"seed": 11, "update": 5}, {"seed": 23, "update": 2}]}
    )
    spec = imported_spec(
        manifest, "tcn", TrainingPolicy(optimizer="adamw", seeds=(11, 23), epochs=3)
    )
    for steps in ((3, 2), (4,), (0,)):
        epochs: list[JsonValue] = [{"seed": 11, "epoch": step} for step in steps]
        epochs.append({"seed": 23, "epoch": 3})
        assert not legacy_repeat_outcomes(spec, {"epochs": epochs})


def completed(spec: TrainingSpec | ImportedTrainingSpec) -> AdminRunRecord:
    if isinstance(spec, ImportedTrainingSpec):
        job = queued(
            kind="training", model=None, stage="imported", state="succeeded", result_sha256="b" * 64
        )
    else:
        token = uuid4()
        job = succeed(
            start_attempt(queued(kind="training", model=None), token, NOW), token, "b" * 64, NOW
        )
    # Older receipts need not carry the validation score.
    return AdminRunRecord(run_id=job.operation_id, operation=job, spec=spec, output={})


@pytest.fixture
def epoch_run(spec: TrainingSpec) -> AdminRunRecord:
    policy = TrainingPolicy(optimizer="adamw", epochs=4, validation_interval=2, patience=1)
    return completed(spec.model_copy(update={"architecture_id": "tcn", "policy": policy}))


def epoch_rows() -> list[dict[str, JsonValue]]:
    return [
        {"seed": seed, "epoch": epoch, "validation_segment_macro_f1": value}
        for seed, scores in ((11, [0.6, 0.5]), (23, [0.7, 0.9, None, 0.8]), (47, [0, 0]))
        for epoch, value in enumerate(scores, 1)
    ]


@pytest.fixture
def result(spec: TrainingSpec) -> TrainingMetrics:
    return TrainingMetrics(
        model_version_id=spec.model_version_id,
        selected_seed=23,
        validation_segment_macro_f1=0.9,
        history={"epochs": [*epoch_rows()]},
        repeat_outcomes=(
            RepeatOutcome(seed=11, step=2, reason="early_stopping", best_step=1),
            RepeatOutcome(seed=23, step=4, reason="epoch_limit", best_step=2),
            RepeatOutcome(seed=47, step=2, reason="early_stopping", best_step=1),
        ),
    )


@pytest.mark.parametrize("architecture", ["tcn", "segment-moe", "persistence", "routed-experts"])
def test_summary_counts_each_seeds_earliest_best_once_including_zero(
    epoch_run: AdminRunRecord, result: TrainingMetrics, architecture: str
) -> None:
    spec = epoch_run.spec.model_copy(update={"architecture_id": architecture})
    run = epoch_run.model_copy(update={"spec": spec, "weights_deletion_id": uuid4()})
    expected = RepeatSummary(count=3, minimum=0, median=0.6, maximum=0.9)
    assert repeat_summary(result, read_run=lambda: run) == expected
    # Some earlier runs have stopping reasons without checkpoint steps. Others have neither.
    legacy = tuple(row.model_copy(update={"best_step": None}) for row in result.repeat_outcomes)
    for outcomes in (legacy, ()):
        saved = result.model_copy(update={"repeat_outcomes": outcomes})
        assert repeat_summary(saved, read_run=lambda: run) == expected
    assert "repeat_summary" not in result.model_dump()


def test_imported_fixed_updates_use_scheduled_checks_and_the_first_winning_seed(
    tmp_path: Path,
) -> None:
    manifest = bundle(tmp_path / "bundle")
    policy = FixedUpdatePolicy(seeds=(11, 23), updates=3, validation_updates=(2, 3))
    spec = imported_spec(manifest, "tcn", policy)
    run = completed(spec)
    rows: list[dict[str, JsonValue]] = [
        {"seed": seed, "update": update, "validation_segment_macro_f1": score}
        for seed, scores in ((11, [None, 0.5, 0.25]), (23, [None, 0, 0.25]))
        for update, score in enumerate(scores, 1)
    ]
    metrics = TrainingMetrics(
        model_version_id=spec.model_version_id,
        selected_seed=11,
        validation_segment_macro_f1=0.5,
        history={"updates": [*rows]},
    )
    assert repeat_summary(metrics, read_run=lambda: run) == RepeatSummary(
        count=2, minimum=0.25, median=0.375, maximum=0.5
    )
    for invalid_spec in (
        spec.model_copy(update={"configuration": None}),
        spec.model_copy(update={"configuration": {"training_policy": {}}}),
        spec.model_copy(update={"architecture_id": "segment-moe"}),
    ):
        invalid = run.model_copy(update={"spec": invalid_spec})
        assert repeat_summary(metrics, read_run=Mock(return_value=invalid)) is None
    rows[-1]["validation_segment_macro_f1"] = 0.5
    tied = metrics.model_copy(update={"history": {"updates": rows}})
    assert repeat_summary(tied, read_run=lambda: run) == RepeatSummary(
        count=2, minimum=0.5, median=0.5, maximum=0.5
    )
    assert (
        repeat_summary(tied.model_copy(update={"selected_seed": 23}), read_run=lambda: run) is None
    )
    truncated = metrics.model_copy(update={"history": {"updates": rows[:-1]}})
    assert repeat_summary(truncated, read_run=lambda: run) is None


@pytest.mark.parametrize("invalid", [None, False, "0", -1, 1.01, float("inf"), float("nan")])
def test_scheduled_scores_must_be_defined_numbers(
    epoch_run: AdminRunRecord, result: TrainingMetrics, invalid: JsonValue
) -> None:
    rows = epoch_rows()
    rows[-1]["validation_segment_macro_f1"] = invalid
    saved = result.model_copy(update={"history": {"epochs": rows}})
    assert repeat_summary(saved, read_run=lambda: epoch_run) is None


def test_partial_or_inconsistent_search_cannot_produce_a_range(
    epoch_run: AdminRunRecord, result: TrainingMetrics
) -> None:
    rows = epoch_rows()
    for changed in (
        rows[:-1],
        [*rows, None],
        [*rows[:4], *rows[5:]],
        rows[::-1],
        [None, *rows[1:]],
        [*rows[:-1], {"seed": 47, "epoch": 2}],
        [*rows[:4], {**rows[4], "validation_segment_macro_f1": 0.25}, *rows[5:]],
        [*rows[:4], {**rows[4], "seed": 11}, *rows[5:]],
        [rows[0], {**rows[1], "epoch": 1}, *rows[2:]],
        [{**rows[0], "epoch": True}, *rows[1:]],
        [{**rows[0], "validation_segment_macro_f1": 0.9}, *rows[1:]],
    ):
        saved = result.model_copy(update={"history": {"epochs": changed}})
        assert repeat_summary(saved, read_run=lambda: epoch_run) is None
    a, b, c = result.repeat_outcomes
    for change in (
        {"repeat_outcomes": (a, b)},
        {"repeat_outcomes": (a.model_copy(update={"reason": "epoch_limit"}), b, c)},
        {"repeat_outcomes": (a, b, c.model_copy(update={"best_step": 2}))},
        {"selected_seed": 11},
        {"validation_segment_macro_f1": 0.99},
        {"model_version_id": "different"},
        {"history": {"epochs": rows, "updates": []}},
    ):
        assert repeat_summary(result.model_copy(update=change), read_run=lambda: epoch_run) is None
    for architecture in ("baseline", "adaptive", "plugin"):
        spec = epoch_run.spec.model_copy(update={"architecture_id": architecture})
        run = epoch_run.model_copy(update={"spec": spec})
        assert repeat_summary(result, read_run=Mock(return_value=run)) is None


def test_mixed_summary_requires_the_recorded_protocol_and_equal_source_score(
    epoch_run: AdminRunRecord, result: TrainingMetrics
) -> None:
    spec = epoch_run.spec.model_copy(update={"selection_protocol": MIXED_SELECTION_PROTOCOL})
    run = epoch_run.model_copy(update={"spec": spec})
    assert repeat_summary(result, read_run=lambda: run) is None
    source = SourceIntervalScore(group_count=2, interval_macro_f1=0.9)
    mixed = MixedIntervalScores(
        simulator=source, known_direction=source, pooled_macro_f1=0.8, equal_source_macro_f1=0.9
    )
    metrics = result.model_copy(update={"mixed_validation": mixed})
    assert repeat_summary(metrics, read_run=lambda: epoch_run) is None
    assert repeat_summary(metrics, read_run=lambda: run) == RepeatSummary(
        count=3, minimum=0, median=0.6, maximum=0.9
    )
    unavailable = mixed.model_copy(update={"known_direction": None, "equal_source_macro_f1": None})
    assert (
        repeat_summary(
            result.model_copy(update={"mixed_validation": unavailable}), read_run=lambda: run
        )
        is None
    )


def test_optional_summary_skips_unavailable_histories_but_preserves_access_errors(
    result: TrainingMetrics,
) -> None:
    def denied() -> AdminRunRecord:
        raise NotFound()

    def legacy() -> AdminRunRecord:
        raise Conflict("Unavailable schedule")

    histories: tuple[JsonValue, ...] = (None, {}, {"fits": []}, {"epochs": [*epoch_rows()[:2]]})
    for history in histories:
        assert (
            repeat_summary(result.model_copy(update={"history": history}), read_run=denied) is None
        )
    with pytest.raises(NotFound):
        repeat_summary(result, read_run=denied)
    assert repeat_summary(result, read_run=legacy) is None
