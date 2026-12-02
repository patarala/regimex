"""Frozen TCN widths share their supervision, update budget and confirmation design."""

import json
from importlib import import_module
from pathlib import Path
from statistics import mean
from types import ModuleType, SimpleNamespace

import pytest

from regimex.data_catalog import DatasetManifest, create_snapshot_member
from regimex.directions import PREVIOUS_DIRECTION_POLICY
from regimex.model_registry import BASELINE_DEFAULT_POLICY, LogisticParameters, TCNParameters
from regimex.storage import digest


@pytest.fixture
def comparison(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module("confirm_tcn_widths")


def test_original_training_replays_both_label_populations(
    comparison: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = import_module("compare_tcn_widths")
    calls = []

    def references(
        partition: str, *, profile: object, policy: str
    ) -> tuple[str, dict[str, object]]:
        calls.append((partition, profile, policy))
        return partition, {}

    monkeypatch.setattr(script, "load_training_data", lambda *a, **kw: None)
    script.training_data(SimpleNamespace(dataset=None, snapshot=None, references=references))
    assert calls == [
        (p, script.PROFILE, PREVIOUS_DIRECTION_POLICY) for p in ("train", "validation")
    ]


def test_selected_reference_policy_and_training_population_are_replayed(
    comparison: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_data_catalog import dataset
    from test_model_bundles import bundle

    development, _ = dataset()
    root = tmp_path / "baseline"
    base = bundle(root)
    labels = base.training.labels.model_copy(update={"policy": PREVIOUS_DIRECTION_POLICY})
    training = base.training.model_copy(
        update={
            "labels": labels,
            "validation_references": labels,
            "dataset_sha256": development.content_sha256,
            "split_manifest_sha256": development.split_manifest_sha256,
        }
    )
    baseline_config = SimpleNamespace(
        parameters=comparison.BASELINE_PARAMETERS, training_policy=BASELINE_DEFAULT_POLICY
    )
    monkeypatch.setattr(comparison, "WIDTHS", ())
    monkeypatch.setattr(
        comparison.BaselineBackend,
        "load_bundle",
        lambda *a, **kw: SimpleNamespace(
            analysis=comparison.PROFILE, configuration=baseline_config
        ),
    )

    def write_model(changes: dict[str, str]) -> None:
        model = base.model_copy(update={"training": training.model_copy(update=changes)})
        path = root / "manifest.json"
        path.write_text(model.model_dump_json())
        (tmp_path / "baseline-validation.json").write_text(
            json.dumps(
                {
                    "bundle_sha256": digest(path),
                    "interval_macro_f1": training.validation_segment_macro_f1,
                }
            )
        )

    write_model({})
    assert comparison.load_models(tmp_path, development)[2] == PREVIOUS_DIRECTION_POLICY
    baseline_config.parameters = LogisticParameters(context_sizes=(8, 16))
    with pytest.raises(ValueError, match="baseline recipe"):
        comparison.load_models(tmp_path, development)
    baseline_config.parameters = comparison.BASELINE_PARAMETERS
    for changes in ({"validation_dataset_sha256": "a" * 64}, {"split_manifest_sha256": "b" * 64}):
        write_model(changes)
        with pytest.raises(ValueError, match="development population"):
            comparison.load_models(tmp_path, development)


def test_width_receipt_reconciles_best_checkpoint_and_seed_mean(
    comparison: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = [
        dict(seed=seed, update=32, interval_macro_f1=value)
        for seed, value in [(11, 0.75), (23, 0.6), (47, 0.5)]
    ]
    monkeypatch.setattr(comparison, "best_checkpoints", lambda _: scores)
    model = SimpleNamespace(
        configuration=SimpleNamespace(
            parameters=comparison.width_parameters(32), training_policy=comparison.POLICY
        )
    )
    manifest = SimpleNamespace(
        architecture_id="tcn",
        training=SimpleNamespace(selected_seed=11, validation_segment_macro_f1=0.75),
    )
    receipt = {"channels": 32, "per_seed": scores, "mean_interval_macro_f1": mean([0.75, 0.6, 0.5])}
    comparison.check_selection(Path("tcn-32-channels"), receipt, model, manifest)
    with pytest.raises(ValueError, match="validation checkpoints"):
        comparison.check_selection(
            Path("tcn-32-channels"),
            {**receipt, "per_seed": list(reversed(scores))},
            model,
            manifest,
        )
    model.configuration.parameters = TCNParameters(
        channels=32, side_slopes=True, dilations=(1, 3), dropout=0.8, interval_weight_power=1
    )
    with pytest.raises(ValueError, match="registered architecture"):
        comparison.check_selection(Path("tcn-32-channels"), receipt, model, manifest)
    model.configuration.parameters = comparison.width_parameters(32)
    manifest.training.selected_seed = 47
    with pytest.raises(ValueError, match="validation checkpoints"):
        comparison.check_selection(Path("tcn-32-channels"), receipt, model, manifest)


def test_confirmation_resamples_experiments_at_the_registered_lengths(
    comparison: ModuleType,
) -> None:
    lengths = dict(a=256, b=512, c=512, d=256, e=512)
    draws = list(comparison.length_stratified_draws(lengths, 60, 1729))
    assert draws == list(
        comparison.length_stratified_draws(dict(reversed(lengths.items())), 60, 1729)
    )
    groups = list(lengths.values())
    assert all([groups[i] for i in draw].count(256) == 2 and len(draw) == 5 for draw in draws)
    assert any(len(set(draw)) < len(draw) for draw in draws)


def test_invalid_external_exposure_cannot_certify_a_fresh_cohort(
    comparison: ModuleType, tmp_path: Path
) -> None:
    from test_data_catalog import dataset, snapshot

    development, _ = dataset()
    fresh = SimpleNamespace(
        content_sha256="c" * 64, members=(create_snapshot_member(snapshot(19), "validation"),)
    )
    path = tmp_path / "exposure.json"
    for seeds, identities in [(["19"], []), ([], ["BAD"]), ([True], [])]:
        path.write_text(json.dumps({"excluded_seeds": seeds, "identity_keys_sha256": identities}))
        with pytest.raises(ValueError, match="Exposure"):
            comparison.audit_population(development, fresh, path)


def test_interrupted_confirmation_can_resume_with_the_same_frozen_plan(
    comparison: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_data_catalog import dataset

    development: DatasetManifest = dataset()[0]
    (tmp_path / "dataset.json").write_text(development.model_dump_json())
    monkeypatch.setattr(comparison, "DATASET_SHA256", development.content_sha256)
    monkeypatch.setattr(
        comparison, "load_models", lambda *args: ({}, {}, PREVIOUS_DIRECTION_POLICY)
    )

    def interrupted(output: Path, *args: object) -> None:
        (output / "partial.json").write_text("{}")
        raise OSError("temporary storage failure")

    monkeypatch.setattr(comparison, "score_confirmation", interrupted)
    with pytest.raises(OSError, match="storage failure"):
        comparison.confirm(tmp_path, None)
    assert not (tmp_path / "confirmation").exists()
    receipt = (tmp_path / "confirmation-opening/opened.json").read_bytes()
    assert PREVIOUS_DIRECTION_POLICY.encode() in receipt
    monkeypatch.setattr(comparison, "score_confirmation", lambda *args: {})
    comparison.confirm(tmp_path, None)
    assert (tmp_path / "confirmation/plan.json").exists()
    assert (tmp_path / "confirmation-opening/opened.json").read_bytes() == receipt
