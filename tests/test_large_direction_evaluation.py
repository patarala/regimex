"""Keep final experiment access bound to a frozen, reproducible challenger."""

from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from regimex.directions import PREVIOUS_DIRECTION_POLICY
from regimex.storage import digest, write_json


@pytest.fixture
def trial(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module("evaluate_large_direction")


def test_offline_candidate_replay_verifies_saved_inputs_before_packaging(
    trial: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("REGIMEX_TRAINING_TOKEN_FILE", raising=False)
    trial.package_candidates(tmp_path, tmp_path, mixed=False)
    assert list(tmp_path.iterdir()) == []
    selection = tmp_path / "selection"
    selection.mkdir()
    write_json(tmp_path / "protocol.json", {"protocol": "frozen"})
    write_json(
        selection / "freeze.json",
        {
            "inputs": {"fitted/forest.npz": "0" * 64},
            "protocol_sha256": digest(tmp_path / "protocol.json"),
        },
    )
    monkeypatch.setattr(trial, "evidence_files", lambda _: {"fitted/forest.npz": "1" * 64})
    with pytest.raises(ValueError, match="weights or protocol differ"):
        trial.package_candidates(tmp_path, tmp_path, mixed=False, explicit=True)
    assert not (tmp_path / "training-candidates").exists()


def test_forest_receipt_without_feature_version_is_rejected_before_loading_weights(
    trial: ModuleType, tmp_path: Path
) -> None:
    name = "multiscale-large"
    population = tmp_path / "reservation.json"
    training = tmp_path / "train" / "reservation.json"
    training.parent.mkdir()
    write_json(population, {"population": "fixture"})
    write_json(training, {"training": "fixture"})
    fitted = tmp_path / "fitted"
    fitted.mkdir()
    weights = fitted / f"{name}.npz"
    weights.write_bytes(b"must not be loaded")
    write_json(
        fitted / f"{name}.json",
        {
            "parameters": trial.CANDIDATES[name].model_dump(mode="json"),
            "seed": trial.SEED,
            "weights_sha256": digest(weights),
            "population_receipt_sha256": digest(population),
            "training_receipt_sha256": digest(training),
            "dataset_sha256": "a" * 64,
            "references_sha256": "b" * 64,
        },
    )
    with pytest.raises(ValueError, match="explicit feature version"):
        trial.load_fit(
            tmp_path,
            name,
            SimpleNamespace(content_sha256="a" * 64),
            SimpleNamespace(content_sha256="b" * 64),
        )


def test_frozen_challenger_can_be_measured_when_release_wins_validation(
    trial: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    validation = {name: {"interval_macro_f1": 0.8} for name in (trial.CONTROL, *trial.CHALLENGERS)}
    validation[trial.CONTROL]["interval_macro_f1"] = 0.9
    winner = trial.choose(validation, (trial.CONTROL, *trial.CHALLENGERS))
    new = trial.choose(validation, trial.CHALLENGERS)
    assert winner == trial.CONTROL and new == trial.CHALLENGERS[0]
    selection = tmp_path / "selection"
    selection.mkdir()
    protocol = tmp_path / "protocol.json"
    write_json(protocol, trial.protocol())
    frozen = {
        "control_bundle_sha256": trial.BUNDLE_SHA,
        "bundle_sha256": "0" * 64,
        "protocol_sha256": digest(protocol),
        "inputs": {},
        "implementation": {},
        "validation_winner": winner,
        "challenger": new,
        "validation": validation,
    }
    write_json(selection / "freeze.json", frozen)
    monkeypatch.setattr(trial, "implementation", dict)
    monkeypatch.setattr(trial, "evidence_files", lambda _: {})
    monkeypatch.setattr(
        trial, "AdaptiveBackend", lambda: SimpleNamespace(load_bundle=lambda *a, **k: None)
    )
    monkeypatch.setattr(
        trial,
        "development",
        lambda _: (None, {"validation": SimpleNamespace(policy="retrospective-directions/3.0")}),
    )
    monkeypatch.setattr(trial, "PartitionCorpus", lambda *args: None)

    def measure(corpus: object, references: object, models: dict[str, object]) -> None:
        assert references is None and list(models) == [trial.CONTROL, new]
        assert trial.read(tmp_path / "opened.json") == {
            "freeze_sha256": digest(selection / "freeze.json")
        }
        raise RuntimeError("stop at first prediction")

    monkeypatch.setattr(trial, "measure", measure)
    with pytest.raises(RuntimeError, match="first prediction"):
        trial.score(tmp_path, tmp_path, tmp_path)
    # A failed attempt may resume only against the same freeze.
    write_json(selection / "freeze.json", {**frozen, "other": True})
    with pytest.raises(ValueError, match="different inputs"):
        trial.score(tmp_path, tmp_path, tmp_path)
    (tmp_path / "opened.json").unlink()
    write_json(
        selection / "freeze.json",
        {**frozen, "bundle_sha256": trial.BUNDLE_SHA, "challenger": "other"},
    )
    with pytest.raises(ValueError, match="inputs changed"):
        trial.score(tmp_path, tmp_path, tmp_path)
    assert not (tmp_path / "opened.json").exists()


def test_partition_loader_limits_shared_catalog_to_its_own_locations(
    trial: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roles = ("train", "validation", "test")
    members = tuple(
        SimpleNamespace(partition=role, source_namespace=role, snapshot_id=role) for role in roles
    )
    dataset = SimpleNamespace(content_sha256="shared", members=members)
    locations = {"validation": "exports/1.json"}

    def load_corpus(corpus: SimpleNamespace, path: Path, expected_digest: str) -> None:
        assert expected_digest == "shared" and path == tmp_path / "validation"
        corpus.dataset = dataset
        corpus.locations = locations

    monkeypatch.setattr(trial.Corpus, "__init__", load_corpus)
    assert trial.PartitionCorpus(tmp_path, "validation", dataset).members == (members[1],)
    locations["test"] = "exports/2.json"
    with pytest.raises(ValueError, match="differ from the registered split"):
        trial.PartitionCorpus(tmp_path, "validation", dataset)


def test_mixed_selection_uses_both_populations_and_falls_back_only_for_diagnostics(
    trial: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    mixed = import_module("evaluate_mixed_direction")
    base, second, rejected, previous = mixed.CHALLENGERS
    scores = {name: {"interval_macro_f1": 0.8} for name in mixed.ORDER}
    scores[base]["interval_macro_f1"] = 0.85
    scores[second]["interval_macro_f1"] = 0.9
    scores[rejected]["interval_macro_f1"] = 0.95
    scores[previous]["interval_macro_f1"] = 0.79
    controlled = {
        name: {"interval": {"pooled": {"macro_f1": f1}}, "pass": True}
        for name, f1 in zip(mixed.ORDER, (0.79, 0.80, 0.75, 0.83, 0.80), strict=True)
    }

    def gate(control: object, candidate: dict[str, object]) -> dict[str, object]:
        return {"pooled": True, "stability": True, "per_class": {"sideways": candidate["pass"]}}

    monkeypatch.setattr(mixed, "gate", gate)
    controlled[rejected]["pass"] = False
    winner, eligible, _ = mixed.rank(scores, controlled)
    assert eligible and winner == second
    for name in mixed.CHALLENGERS:
        controlled[name]["pass"] = False
    fallback, eligible, _ = mixed.rank(scores, controlled)
    assert not eligible and fallback == second


def test_ensemble_requires_strict_native_gain_and_controlled_gates(
    trial: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ensemble = import_module("evaluate_ensemble_direction")
    native = {name: {"interval_macro_f1": 0.80} for name in ensemble.ORDER}
    transfer = {name: name for name in ensemble.ORDER}

    def gate(control: str, candidate: str) -> dict[str, object]:
        return {
            "pooled": True,
            "stability": candidate != "blend-125",
            "per_class": {"growth": True},
        }

    monkeypatch.setattr(ensemble, "gate", gate)
    native["blend-125"]["interval_macro_f1"] = 0.85
    winner, _ = ensemble.select(native, transfer)
    assert winner is None
    monkeypatch.setattr(ensemble, "decision", lambda *_: {"challenger": None})
    with pytest.raises(ValueError, match="remain reserved"):
        ensemble.score(tmp_path, tmp_path, tmp_path, tmp_path)
    assert not (tmp_path / "opened.json").exists()
    for name in ("blend-250", "blend-500"):
        native[name]["interval_macro_f1"] = 0.84
    winner, _ = ensemble.select(native, transfer)
    assert winner == "blend-250"


def test_scored_masks_must_match_their_original_reservation(
    trial: ModuleType, tmp_path: Path
) -> None:
    from regimex.data_catalog import SourceSnapshot, create_snapshot_member
    from regimex.market_export import sample_snapshot
    from regimex.market_identity import market_seed_group

    missing = import_module("evaluate_missing_data")
    pristine = sample_snapshot(seed=7, steps=256, instruments=1)
    path = tmp_path / "market.json"
    write_json(path, pristine.model_dump(mode="json"))
    member = create_snapshot_member(
        SourceSnapshot(source_namespace="local", split_group=market_seed_group(7), export=pristine),
        "validation",
    )
    variants = missing.prepare_masked_members([path], [member])
    result, masked = next(missing.registered_views([path], [member], variants))
    assert result == pristine
    assert [raw.content_sha256 for raw in masked.values()] == [v.export_sha256 for v in variants]

    (tmp_path / "price_gap" / path.name).write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="differs from its registered dataset member"):
        list(missing.registered_views([path], [member], variants))


@pytest.mark.parametrize("mixed", [False, True])
def test_transfer_cannot_audit_an_unreserved_native_dataset(
    trial: ModuleType, tmp_path: Path, mixed: bool
) -> None:
    from test_data_catalog import dataset

    module = import_module(
        "check_mixed_direction_transfer" if mixed else "check_large_direction_transfer"
    )
    native, _ = dataset()
    (tmp_path / "dataset.json").write_text(native.model_dump_json())
    write_json(tmp_path / "reservation.json", {"dataset_sha256": "3" * 64})
    write_json(tmp_path / "plan.json", module.protocol() if mixed else module.design())
    with pytest.raises(ValueError, match="Native dataset differs"):
        if mixed:
            module.score("validation", *(tmp_path,) * 5)
        else:
            module.score(*(tmp_path,) * 4)


def test_mixed_selection_requires_transfer_scores_for_its_reserved_population(
    trial: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mixed = import_module("evaluate_mixed_direction")
    write_json(tmp_path / "protocol.json", mixed.protocol())
    write_json(tmp_path / "plan.json", {"groups": [1, 2]})
    write_json(tmp_path / "reservation.json", {"dataset_sha256": "1" * 64})
    write_json(
        tmp_path / "native-validation.json",
        {
            "protocol_sha256": digest(tmp_path / "protocol.json"),
            "inputs": {},
            "implementation": {},
            "weights_sha256": {},
            "scores": {},
        },
    )
    write_json(
        tmp_path / "validation.json",
        {
            "plan_sha256": digest(tmp_path / "plan.json"),
            "weights_sha256": {},
            "dataset_sha256": "2" * 64,
            "results": {},
        },
    )
    monkeypatch.setattr(mixed, "input_digests", lambda *_: {})
    monkeypatch.setattr(mixed, "implementation", dict)
    monkeypatch.setattr(mixed, "weights", lambda *_: {})
    with pytest.raises(ValueError, match="do not share frozen model and population identities"):
        mixed.checked_decision(*(tmp_path,) * 5)


def test_baseline_common_point_f1_requires_a_classifiable_step(
    trial: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from test_data_catalog import snapshot

    baseline = import_module("compare_baseline_context")
    from regimex import export_robustness

    monkeypatch.setattr(export_robustness, "WINDOW", (0, 6))
    source = export_robustness.masked_export(snapshot(1).export, "execution_gap")
    model = SimpleNamespace(
        predict=lambda inputs, runtime: np.tile([1.0, 0.0, 0.0], (inputs.row_count, 1))
    )
    score = baseline.compare(
        [(source, baseline.masked_export(source, baseline.GAP))],
        model,
        policy=PREVIOUS_DIRECTION_POLICY,
    )
    assert score["common_steps"] == 0
    assert score["pristine_common_point_f1"] is score["gap_common_point_f1"] is None


def test_missing_data_counts_known_zero_executions_without_trade_totals(
    trial: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from test_data_catalog import snapshot

    from regimex.exports import ExportPayloadV2, seal_export

    audit = import_module("evaluate_missing_data")
    original = snapshot(1).export.model_dump(mode="json", exclude={"content_sha256"})
    original["observations"][0].update(trade_count=None, trade_volume=None)
    original["capabilities"]["trade_aggregates"] = "partial"
    source = seal_export(ExportPayloadV2.model_validate_json(trial.json_bytes(original)))
    monkeypatch.setattr(audit, "WINDOW", (0, 6))
    models = {
        "model": SimpleNamespace(
            analysis=audit.PROFILE,
            predict=lambda inputs, runtime: np.tile([1.0, 0.0, 0.0], (inputs.row_count, 1)),
        )
    }
    result = audit.evaluate(
        [(source, {s: audit.masked_export(source, s) for s in audit.SCENARIOS})], models
    )
    for metrics in result["models"]["model"].values():
        assert sum(metrics["groups"]["window_original_zero"]["pristine"].values()) == 1


def test_synthetic_confirmation_cannot_certify_an_unknown_seed(trial: ModuleType) -> None:
    from test_data_catalog import dataset, snapshot

    from regimex.data_catalog import create_snapshot_member

    confirmation = import_module("confirm_tcn_widths")
    manifest, _ = dataset()
    candidate = snapshot(19)
    missing = candidate.model_copy(
        update={"split_group": candidate.split_group.model_copy(update={"seed": None})}
    )
    cohort = SimpleNamespace(
        members=(create_snapshot_member(missing, "validation"),), content_sha256="b" * 64
    )
    with pytest.raises(ValueError, match="generator seed for every member"):
        confirmation.audit_population(manifest, cohort, None)


def test_large_population_member_must_replay_the_reserved_generator_grid(
    trial: ModuleType, tmp_path: Path
) -> None:
    from test_data_catalog import snapshot

    from regimex.data_catalog import create_snapshot_member

    preparation = import_module("prepare_large_direction")
    member = create_snapshot_member(snapshot(2), "train")
    row = {
        "partition": "train",
        "seed": member.split_group.seed,
        "steps": member.step_count,
        "instruments": len(member.instrument_ids),
    }
    directory = tmp_path / "train" / "members"
    directory.mkdir(parents=True)
    (directory / f"{member.split_group.seed}.json").write_text(member.model_dump_json())
    assert preparation.registered_member(tmp_path, row) == member
    with pytest.raises(ValueError, match="reserved seed, partition or grid"):
        preparation.registered_member(tmp_path, {**row, "steps": member.step_count + 1})


def test_missing_frozen_reference_policy_is_detected_before_opening_a_snapshot(
    trial: ModuleType,
) -> None:
    corpus = SimpleNamespace(exchange_policy=None)
    with pytest.raises(ValueError, match="frozen exchange reference policy"):
        list(trial.samples(corpus, None))


def test_price_only_perturbation_covers_every_step(
    trial: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from test_data_catalog import snapshot

    audit = import_module("evaluate_missing_data")
    source = snapshot(1).export
    monkeypatch.setattr(audit, "WINDOW", (0, 1))
    models = {
        "model": SimpleNamespace(
            analysis=audit.PROFILE,
            predict=lambda inputs, runtime: np.tile([1.0, 0.0, 0.0], (inputs.row_count, 1)),
        )
    }
    views = (source, {s: audit.masked_export(source, s) for s in audit.SCENARIOS})
    result = audit.evaluate([views], models)["models"]["model"]
    gap = result["price_gap"]["groups"]["window"]["pristine"]
    price_only = result["price_only"]["groups"]["window"]["pristine"]
    assert sum(gap.values()) == len(source.instruments)
    assert sum(price_only.values()) == len(source.observations)
    with pytest.raises(ValueError, match="repeated pristine export"):
        audit.evaluate([views, views], models)


def test_masked_member_must_replay_its_actual_scenario(trial: ModuleType, tmp_path: Path) -> None:
    from test_data_catalog import snapshot

    from regimex.data_catalog import create_snapshot_member

    audit = import_module("evaluate_missing_data")
    original = snapshot(1)
    member = create_snapshot_member(original, "test")
    path = tmp_path / "source.json"
    write_json(path, original.export.model_dump(mode="json"))
    (wrong,) = audit.prepare_masked_members([path], [member], scenarios=["price_only"])
    target = tmp_path / "price_gap"
    target.mkdir()
    (tmp_path / "price_only" / path.name).replace(target / path.name)
    with pytest.raises(ValueError, match="reserved scenario"):
        list(audit.registered_views([path], [member], [wrong], scenarios=["price_gap"]))
