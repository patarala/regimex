"""Fixed budgets and native update artifacts preserve selection and restoration."""

import json
from pathlib import Path
from typing import cast

import pytest
from pydantic import JsonValue, RootModel

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from test_application_training import prepared_data
from test_tcn_application import registry, request
from test_tcn_backend import inputs, provenance, rehash

from regimex.admin_api import TrainingRunRequest
from regimex.admin_contracts import AdminSpec, TrainingSpec
from regimex.application.training import observation_inputs, train_candidate
from regimex.backends.tcn import (
    FixedUpdateTCNConfiguration,
    TCNBackend,
    TCNPredictor,
    prepare_observations,
)
from regimex.contracts import MAX_STEPS
from regimex.directions import AnalysisConfig
from regimex.features import DoubleArray
from regimex.model_contracts import FitResult, ObservationInputs, TrainingInputs
from regimex.model_registry import (
    FixedUpdatePolicy,
    InferenceRuntime,
    RegistryError,
    TCNParameters,
    TrainingPolicy,
    TrainingRuntime,
    baseline_descriptor,
    tcn_descriptor,
)
from regimex.service_settings import ServiceSettings
from regimex.storage import write_json
from regimex.temporal import fit_tcn, predict_tcn
from regimex.temporal_updates import fit_tcn_updates


def fitted_updates(
    *, batch_size: int = 2, updates: int = 4
) -> tuple[TCNBackend, FitResult, ObservationInputs]:
    backend = TCNBackend()
    training, validation = inputs("train"), inputs("validation")
    targets = np.repeat(np.arange(3), (24, 32, 28)).astype(np.int64)
    targets[::11] = -1
    result = backend.fit(
        TrainingInputs(training, targets),
        validation,
        parameters=TCNParameters(channels=4, dilations=(1, 2)),
        policy=FixedUpdatePolicy(
            seeds=(11, 23), updates=updates, validation_updates=(2, updates), batch_size=batch_size
        ),
        analysis=AnalysisConfig(min_duration=4),
        runtime=TrainingRuntime(threads=1),
        evaluator=lambda probabilities: float(probabilities[:, 0].mean()),
    )
    return backend, result, validation


@pytest.mark.parametrize(
    "extra",
    [
        {"epochs": 30},
        {"patience": 5},
        {"validation_interval": 2},
        {"optimizer": "lbfgs"},
        {"updates": "4"},
        {"validation_updates": [2, 2, 4]},
        {"validation_updates": [4, 2]},
        {"validation_updates": [2]},
        {"seeds": [11, 11]},
        {"updates": 16_001, "validation_updates": [16_001], "seeds": [11, 23]},
    ],
)
def test_fixed_policy_rejects_ineffective_fields_and_invalid_schedules(
    extra: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        FixedUpdatePolicy.model_validate_json(
            json.dumps({"updates": 4, "validation_updates": [2, 4], **extra})
        )


def test_backend_capability_is_explicit_and_defaults_remain_epochs() -> None:
    policy = FixedUpdatePolicy(updates=4, validation_updates=(2, 4))
    tcn_descriptor().validate_training_policy(policy)
    assert isinstance(tcn_descriptor().default_training_policy, TrainingPolicy)
    assert tcn_descriptor().describe().supported_training_budgets == ("epochs", "updates")
    with pytest.raises(RegistryError, match="training budgets"):
        baseline_descriptor().validate_training_policy(policy)
    descriptor = tcn_descriptor().model_copy(update={"supported_training_budgets": ("epochs",)})
    with pytest.raises(RegistryError, match="training budgets"):
        descriptor.validate_training_policy(policy)


def test_fixed_policy_candidate_uses_shared_training_and_exact_bundle_restore(
    tmp_path: Path,
) -> None:
    data, _ = prepared_data()
    original = request()
    policy = FixedUpdatePolicy(seeds=(11,), updates=4, validation_updates=(2, 4), batch_size=1)
    intake = original.model_copy(update={"policy": policy})
    history: list[dict[str, JsonValue]] = []
    result = train_candidate(
        data,
        intake,
        tmp_path / "bundle",
        registry=registry(),
        worker_id="fixture",
        on_history=history.append,
    )
    saved = json.loads((tmp_path / "bundle/history.json").read_bytes())["updates"]
    endings = [(row["update"], row.pop("stop_reason")) for row in history if "stop_reason" in row]
    assert endings == [(4, "update_limit")]
    best = max(
        (row for row in saved if row["validation_segment_macro_f1"] is not None),
        key=lambda row: row["validation_segment_macro_f1"],
    )["update"]
    assert history[-1].pop("best_step") == best
    manifest = json.loads((tmp_path / "bundle" / "manifest.json").read_bytes())
    assert manifest["training"]["repeat_outcomes"] == [
        {"seed": 11, "step": 4, "best_step": best, "reason": "update_limit"}
    ]
    assert history == [{k: v for k, v in row.items() if v is not None} for row in saved]
    assert [row["update"] for row in history if "validation_segment_macro_f1" in row] == [2, 4]
    assert [row["update"] for row in history if "validation_interval_agreement" in row] == [2, 4]
    restored = TCNBackend().load_bundle(
        tmp_path / "bundle",
        manifest_sha256=result.manifest_sha256,
        runtime=original.verification_runtime,
    )
    assert isinstance(restored.configuration, FixedUpdateTCNConfiguration)
    assert restored.configuration.codec_version == "temporal-tcn/3.0"
    assert restored.implementation_version == "0.2.0"
    assert restored.predict(
        observation_inputs(data.validation), runtime=original.verification_runtime
    ).shape == (192, 3)


def test_update_artifact_roundtrip_retains_exact_numeric_state(tmp_path: Path) -> None:
    prior_rng = torch.random.get_rng_state().clone()
    backend, result, validation = fitted_updates()
    assert torch.equal(torch.random.get_rng_state(), prior_rng)
    sha = backend.write_bundle(
        result,
        tmp_path / "bundle",
        provenance=provenance(result),
        analysis=result.predictor.analysis,
    )
    restored = backend.load_bundle(
        tmp_path / "bundle", manifest_sha256=sha, runtime=InferenceRuntime(threads=1)
    )
    np.testing.assert_array_equal(
        restored.predict(validation, runtime=InferenceRuntime(threads=1)),
        result.predictor.predict(validation, runtime=InferenceRuntime(threads=1)),
    )
    history = json.loads((tmp_path / "bundle/history.json").read_bytes())
    assert "epochs" not in history and len(history["updates"]) == 8
    assert [(row["seed"], row["update"]) for row in history["updates"]] == [
        (seed, step) for seed in (11, 23) for step in range(1, 5)
    ]
    assert set(result.selected_settings) == {"update"}


@pytest.mark.parametrize(
    "damage",
    [
        "omission",
        "schedule",
        "batch",
        "padding",
        "overlong",
        "selected_update",
        "pass_labels",
        "seed_labels",
        "pass_steps",
        "longest_sequence",
        "labeled_sequences",
    ],
)
def test_rehashed_inconsistent_update_history_cannot_load(tmp_path: Path, damage: str) -> None:
    backend, result, _ = fitted_updates()
    root = tmp_path / "bundle"
    backend.write_bundle(
        result, root, provenance=provenance(result), analysis=result.predictor.analysis
    )
    if damage == "selected_update":
        value = json.loads((root / "validation.json").read_bytes())
        value["selected_update"] = 3
        write_json(root / "validation.json", value)
    else:
        value = json.loads((root / "history.json").read_bytes())
        if damage == "omission":
            value["updates"].pop()
        elif damage == "schedule":
            value["updates"][0]["validation_segment_macro_f1"] = 0.5
        elif damage == "padding":
            singleton = next(row for row in value["updates"] if row["trained_sequences"] == 1)
            singleton["padding_rows"] = 1
        elif damage == "overlong":
            row = value["updates"][0]
            row.update(real_rows=(MAX_STEPS + 1) * row["trained_sequences"], padding_rows=0)
        elif damage == "pass_labels":
            value["updates"][0]["eligible_rows"] -= 1
        elif damage == "seed_labels":
            for row in value["updates"]:
                if row["seed"] == 23:
                    row["eligible_rows"] -= 1
        elif damage == "pass_steps":
            singleton = next(row for row in value["updates"] if row["trained_sequences"] == 1)
            singleton["real_rows"] += 1
        elif damage == "longest_sequence":
            # A legal rectangle in isolation, but its longest sequence is absent on later passes.
            pair = value["updates"][0]
            pair["padding_rows"] = pair["real_rows"] - 2
        elif damage == "labeled_sequences":
            # Every pass has lengths (2, 2, 4) and four labels. The first pair
            # needs two labeled sequences under seed 11, but only one under 23.
            labels = (3, 1) * 2 + (1, 3) * 2
            for row, count in zip(value["updates"], labels, strict=True):
                row.update(real_rows=4, padding_rows=0, eligible_rows=count)
        else:
            value["updates"][0]["batch_in_pass"] = 100
        write_json(root / "history.json", value)
    with pytest.raises(ValueError):
        backend.load_bundle(root, manifest_sha256=rehash(root), runtime=InferenceRuntime(threads=1))


@pytest.mark.parametrize("damage", ["real_rows", "eligible_rows", "duplicate"])
def test_single_sequence_updates_preserve_lengths_and_labels_across_passes(
    tmp_path: Path, damage: str
) -> None:
    backend, result, _ = fitted_updates(batch_size=1, updates=5)
    root = tmp_path / "bundle"
    sha = backend.write_bundle(
        result, root, provenance=provenance(result), analysis=result.predictor.analysis
    )
    backend.load_bundle(root, manifest_sha256=sha, runtime=InferenceRuntime(threads=1))
    history = json.loads((root / "history.json").read_bytes())
    updates = history["updates"]
    if damage == "duplicate":
        # A partial pass cannot draw the same unique sequence twice.
        first, second = updates[3:5]
        second.update(real_rows=first["real_rows"], eligible_rows=first["eligible_rows"])
    else:
        # Keep the totals and longest sequence unchanged in the first complete pass.
        short, medium, _ = sorted(updates[:3], key=lambda row: row["real_rows"])
        short[damage] += 1
        medium[damage] -= 1
    write_json(root / "history.json", history)
    with pytest.raises(ValueError, match="training population"):
        backend.load_bundle(root, manifest_sha256=rehash(root), runtime=InferenceRuntime(threads=1))


def test_update_history_preserves_labels_across_skipped_batches_and_partial_passes(
    tmp_path: Path,
) -> None:
    lengths = (8, 9, 10, 11, 12)
    training = inputs("train", lengths)
    targets = np.repeat(np.array([-1, -1, 0, 1, 2]), lengths).astype(np.int64)
    backend = TCNBackend()
    result = backend.fit(
        TrainingInputs(training, targets),
        inputs("validation"),
        parameters=TCNParameters(channels=4, dilations=(1,)),
        policy=FixedUpdatePolicy(seeds=(11, 23), updates=6, validation_updates=(6,), batch_size=2),
        analysis=AnalysisConfig(min_duration=4),
        runtime=TrainingRuntime(threads=1),
        evaluator=lambda _: 0.5,
    )
    root = tmp_path / "bundle"
    sha = backend.write_bundle(
        result, root, provenance=provenance(result), analysis=result.predictor.analysis
    )
    backend.load_bundle(root, manifest_sha256=sha, runtime=InferenceRuntime(threads=1))
    history = json.loads((root / "history.json").read_bytes())
    # Unlabeled sequences can share a supervised batch or disappear with a skipped one.
    passes = [
        [r for r in history["updates"] if r["seed"] == 11 and r["pass_index"] == index]
        for index in (1, 2, 3)
    ]
    assert [sum(r["real_rows"] for r in rows) for rows in passes] == [42, 33, 38]
    assert [sum(r["eligible_rows"] for r in rows) for rows in passes] == [33, 33, 21]
    # Even an unfinished pass cannot use more labels than a completed one.
    for row in passes[-1]:
        row["eligible_rows"] = row["real_rows"]
    write_json(root / "history.json", history)
    with pytest.raises(ValueError, match="training population"):
        backend.load_bundle(root, manifest_sha256=rehash(root), runtime=InferenceRuntime(threads=1))


def test_one_complete_pass_matches_existing_epoch_optimizer_exactly() -> None:
    _, fitted, _ = fitted_updates()
    predictor = cast(TCNPredictor, fitted.predictor)
    prepared = prepare_observations(inputs("synthetic"), predictor.preprocessor)
    targets = np.repeat(np.arange(3), (24, 32, 28)).astype(np.int64)
    parameters = TCNParameters(channels=4, dilations=(1, 2))
    runtime = TrainingRuntime(threads=1)
    old, _, _ = fit_tcn(
        prepared,
        targets,
        prepared,
        parameters=parameters,
        policy=TrainingPolicy(optimizer="adamw", seeds=(11,), epochs=1, batch_size=3),
        runtime=runtime,
        scorer=lambda _probabilities: 0.5,
    )
    new, _, _ = fit_tcn_updates(
        prepared,
        targets,
        prepared,
        parameters=parameters,
        policy=FixedUpdatePolicy(seeds=(11,), updates=1, validation_updates=(1,), batch_size=3),
        runtime=runtime,
        scorer=lambda _probabilities: 0.5,
    )
    for name, tensor in old.state_dict().items():
        torch.testing.assert_close(new.state_dict()[name], tensor, rtol=0, atol=0)
    np.testing.assert_array_equal(predict_tcn(new, prepared), predict_tcn(old, prepared))


def test_updates_ignore_unlabelled_batches_and_restore_first_tie(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, fitted, _ = fitted_updates()
    predictor = cast(TCNPredictor, fitted.predictor)
    prepared = prepare_observations(
        inputs("synthetic", lengths=(8, 9, 10, 11)), predictor.preprocessor
    )
    targets = np.repeat(np.asarray([-1, 0, 1, 2]), (8, 9, 10, 11)).astype(np.int64)
    observed, calls = [], []
    original = torch.optim.AdamW.step

    def step(optimizer: object, *args: object, **kwargs: object) -> object:
        calls.append(1)
        return original(optimizer, *args, **kwargs)

    def score(probabilities: DoubleArray) -> float:
        observed.append(probabilities.copy())
        return 0.5

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    model, history, seed = fit_tcn_updates(
        prepared,
        targets,
        prepared,
        parameters=TCNParameters(channels=4, dilations=(1,)),
        policy=FixedUpdatePolicy(
            seeds=(11, 23), updates=4, validation_updates=(2, 4), batch_size=1
        ),
        runtime=TrainingRuntime(threads=1),
        scorer=score,
    )
    assert len(calls) == len(history) == 8 and len(observed) == 4 and seed == 11
    np.testing.assert_array_equal(predict_tcn(model, prepared), observed[0])


def test_service_exposes_an_explicit_update_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REGIMEX_DATABASE_DSN_FILE", raising=False)
    monkeypatch.setenv("REGIMEX_DATABASE_DSN", "postgresql://fixture")
    monkeypatch.setenv("REGIMEX_MAX_TRAINING_UPDATES", "1200")
    assert ServiceSettings.from_env().max_training_updates == 1200


@pytest.mark.parametrize("fixed", [False, True])
def test_training_intake_and_queue_roundtrip_keep_budget_type(fixed: bool) -> None:
    policy = (
        FixedUpdatePolicy(seeds=(11,), updates=4, validation_updates=(2, 4))
        if fixed
        else TrainingPolicy(optimizer="adamw", seeds=(11,))
    )
    body = TrainingRunRequest(
        dataset_id="development",
        labels_reference_set_id="training-labels",
        validation_reference_set_id="validation-references",
        architecture_id="tcn",
        parameters={},
        policy=policy,
        benchmark_selection_id="reserved",
    )
    parsed = TrainingRunRequest.model_validate_json(body.model_dump_json())
    spec = TrainingSpec.model_validate(
        {**parsed.model_dump(), "model_version_id": "candidate", "build_id": "source-fixture"}
    )
    restored = RootModel[AdminSpec].model_validate_json(spec.model_dump_json()).root
    assert isinstance(restored, TrainingSpec)
    assert type(restored.policy) is type(policy)
    assert restored == spec


@pytest.mark.parametrize("score", [float("nan"), -0.1, 1.1])
def test_fixed_budget_rejects_invalid_checkpoint_score(score: float) -> None:
    training, validation = inputs("train"), inputs("validation")
    with pytest.raises(ValueError, match="validation score"):
        TCNBackend().fit(
            TrainingInputs(training, np.repeat(np.arange(3), (24, 32, 28)).astype(np.int64)),
            validation,
            parameters=TCNParameters(channels=4, dilations=(1,)),
            policy=FixedUpdatePolicy(seeds=(11,), updates=1, validation_updates=(1,)),
            analysis=AnalysisConfig(min_duration=4),
            runtime=TrainingRuntime(threads=1),
            evaluator=lambda _probabilities: score,
        )
