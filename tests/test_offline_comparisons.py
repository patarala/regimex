"""Regression cases for scientific comparisons, using synthetic counts and local receipts."""

import json
import subprocess
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from regimex.directions import DIRECTION_POLICY_4_2, PREVIOUS_DIRECTION_POLICY
from regimex.storage import digest, write_json

pytestmark = pytest.mark.usefixtures("script_path")


@pytest.fixture
def script_path(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def panels(tmp_path: Path) -> tuple[ModuleType, list[Path]]:
    mod = import_module("check_label_comparison")
    files = []
    for index, size in enumerate((*map(str, mod.LENGTHS), "stress")):
        shapes = mod.STRESS if size == "stress" else mod.SHAPES
        views = ["stress"] if size == "stress" else ["complete", "masked"]
        records = [
            {
                "seed": index,
                "shape": shape,
                "view": view,
                "counts": {name: [[1, 0, 0]] * 3 for name in ("current", "combined")},
            }
            for shape in shapes
            for view in views
        ]
        path = tmp_path / f"{size}.json"
        write_json(
            path,
            {
                "steps": size,
                "groups": 1,
                "methods": ["current", "combined"],
                "class_order": list(mod.DIRECTION_NAMES),
                "files": {"a.py": "a" * 64},
                "records": records,
            },
        )
        files.append(path)
    return mod, files


@pytest.mark.parametrize(
    "change",
    [
        "fingerprint",
        "counts",
        "references",
        "methods",
        "seed",
        "count",
        "grid",
        "steps",
        "schedule",
        "paired_grid",
    ],
)
def test_label_panel_evidence_must_be_comparable(
    panels: tuple[ModuleType, list[Path]], change: str
) -> None:
    mod, files = panels
    path = files[-1] if change == "paired_grid" else files[0]
    data = json.loads(path.read_bytes())
    match change:
        case "schedule":
            data["first_seed"] = data["records"][0]["seed"] + 1
        case "paired_grid":
            first = data["records"][0]
            first["steps"] = mod.STRESS_LENGTHS[0]
            data["records"].append({**first, "view": "dense", "steps": mod.STRESS_LENGTHS[-1]})
        case "seed":
            data["records"][0]["seed"] = "0"
        case "count":
            data["groups"] = True
        case "grid":
            data["records"][0]["steps"] = 1024
        case "steps":
            for counts in data["records"][0]["counts"].values():
                counts[:] = [[200, 0, 0]] * 3
        case "fingerprint":
            data["files"]["a.py"] = "b" * 64
        case "counts":
            data["records"][0]["counts"]["combined"][0][1] = -1
        case "references":
            data["records"][0]["counts"]["combined"][0][2] = 2
        case "methods":
            data["methods"] = ["current", "other"]
    write_json(path, data)
    with pytest.raises(
        ValueError, match=r"implementations|counts|reference intervals|methods|seed|grid"
    ):
        mod.compare(files, "combined", "current")


def test_label_panel_singleton_keeps_point_estimates_without_claiming_uncertainty(
    panels: tuple[ModuleType, list[Path]],
) -> None:
    mod, files = panels
    scores = mod.compare(files, "combined", "current")
    assert scores["known_drift"]["combined"] == 1
    assert all(value["paired_95_percent"] is None for value in scores.values())


def test_earlier_sideways_interval_precedes_later_overlay_in_joint_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from support.evaluation import intervals, rows

    from regimex.directions import Direction

    mod = import_module("check_pause_overlay_on_tcn")
    overlay = import_module("confirm_pause_precision")
    obs = rows(12)
    spans = intervals(obs, [(0, 4, Direction.SIDEWAYS), (4, 12, Direction.GROWTH)])
    expected = [mod.Bounds(0, 4), mod.Bounds(6, 9)]
    case = SimpleNamespace(parents=spans[1:], rows=obs, expected=expected, market="x", shape="a")
    monkeypatch.setattr(mod, "cases", lambda *_: [case])
    monkeypatch.setattr(mod, "STEPS", 12)
    monkeypatch.setattr(mod, "observed_inputs", lambda _: SimpleNamespace(observations=[obs]))
    monkeypatch.setattr(mod, "decode", lambda *_: spans)
    monkeypatch.setattr(mod, "scan_trend_pauses", lambda *_: None)
    monkeypatch.setattr(overlay, "predict", lambda *_: {"candidate": expected[1:]})
    predictor = SimpleNamespace(analysis=None, predict=lambda *a, **k: np.zeros((12, 3)))
    scores = mod.evaluate_group(0, 1, predictor, ["candidate"])
    assert scores[-1]["matched"] == 2


def test_coarse_grid_accepts_the_smallest_positive_tick() -> None:
    from test_data_catalog import snapshot

    from regimex.data_catalog import SnapshotGrid

    mod = import_module("check_label_stability")
    grid = SnapshotGrid.from_export(snapshot(1).export)
    tick = 10 ** -grid.instruments[0].units.price_decimal_places
    tiny = tuple(row.model_copy(update={"last_price": tick}) for row in grid.observations)
    rounded, changed, known = mod.quantize(replace(grid, observations=tiny))
    assert changed == known == len(tiny)
    assert all(r.last_price == 2 * tick for r in rounded.observations)


@pytest.mark.parametrize("invalid", ["duplicated", "length", "unequal", "impossible", "fraction"])
def test_pause_comparison_requires_paired_experiments_and_counts(
    monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    mod = import_module("confirm_pause_targets")
    monkeypatch.setattr(mod, "DRAWS", 10)
    records = [
        {
            "experiment": str(size),
            "steps": size,
            "counts": {name: [0] * 24 for name in ("original", "refined")},
        }
        for size in mod.LENGTHS
    ]
    match invalid:
        case "duplicated":
            records.append(records[0])
        case "length":
            records.append(dict(records[0], experiment="unknown", steps=19))
        case "unequal":
            records[0]["counts"]["refined"][1 * 3 + 2] = 1
        case "impossible":
            records[0]["counts"]["refined"][22] = 1
        case "fraction":
            records[0]["counts"]["refined"][3] = 0.25
    with pytest.raises(ValueError):
        mod.score_groups(records)


def test_partial_pause_bootstrap_support_does_not_narrow_the_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = import_module("confirm_pause_targets")
    monkeypatch.setattr(mod, "DRAWS", 80)
    records = []
    for length in mod.LENGTHS:
        for i in range(2):
            counts = [0] * 24
            if length == mod.LENGTHS[0] and i == 1:
                counts[13] = counts[21] = counts[23] = 1
            records.append(
                {
                    "steps": length,
                    "experiment": f"{length}/{i}",
                    "counts": dict.fromkeys(("original", "refined"), counts),
                }
            )
    slot = mod.score_groups(records)["paired_differences"]["new_pause_recall"]
    assert 0 < slot["defined_draws"] < mod.DRAWS
    assert slot["interval_95pct"] is None


def test_evaluation_retry_requires_same_open_inputs_and_no_completed_report(tmp_path: Path) -> None:
    receipts = import_module("evaluation_receipts")
    with receipts.open_evaluation(tmp_path, {"freeze": "A"}):
        pass
    with receipts.open_evaluation(tmp_path, {"freeze": "A"}):
        pass
    with (
        pytest.raises(ValueError, match="different inputs"),
        receipts.open_evaluation(tmp_path, {"freeze": "B"}),
    ):
        pytest.fail("Used a different binding")
    write_json(tmp_path / "results.json", {})
    with (
        pytest.raises(ValueError, match="already been scored"),
        receipts.open_evaluation(tmp_path, {"freeze": "A"}),
    ):
        pytest.fail("Reopened a completed cohort")


def test_only_one_process_can_score_a_receipt_and_crashes_release_it(tmp_path: Path) -> None:
    receipts = import_module("evaluation_receipts")
    assert receipts.__file__ is not None
    scripts = Path(receipts.__file__).parent
    child = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from evaluation_receipts import open_evaluation
with open_evaluation(Path(sys.argv[2]), {"freeze": "A"}):
    print("locked", flush=True)
    sys.stdin.buffer.read(1)
"""
    with subprocess.Popen(
        [sys.executable, "-c", child, str(scripts), str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert process.stdout and process.stdout.readline() == "locked\n"
            with (
                pytest.raises(ValueError, match="already being scored"),
                receipts.open_evaluation(tmp_path, {"freeze": "A"}),
            ):
                pytest.fail("Ran inference concurrently on the same holdout")
            assert json.loads((tmp_path / "opened.json").read_bytes()) == {"freeze": "A"}
        finally:
            process.kill()
            process.wait(timeout=10)
    with receipts.open_evaluation(tmp_path, {"freeze": "A"}):
        write_json(tmp_path / "results.json", {"ok": True})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["opened.json", "results.json"]


def test_native_overlap_audit_must_use_the_selection_population(tmp_path: Path) -> None:
    receipts = import_module("evaluation_receipts")
    inputs = {}
    for name in ("reservation.json", "dataset.json"):
        write_json(tmp_path / name, {"cohort": "original"})
        inputs[name] = digest(tmp_path / name)
    receipts.check_native_selection(tmp_path, {"inputs": inputs})
    write_json(tmp_path / "reservation.json", {"cohort": "different self-consistent cohort"})
    with pytest.raises(ValueError, match="frozen selection"):
        receipts.check_native_selection(tmp_path, {"inputs": inputs})


def test_ensemble_overlap_binding_cannot_be_attached_retroactively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = import_module("check_ensemble_direction_transfer")
    monkeypatch.setattr(mod, "checked_population", lambda _: ("A", "B"))
    write_json(tmp_path / "plan.json", {})
    write_json(
        tmp_path / "validation.json",
        {
            "plan_sha256": digest(tmp_path / "plan.json"),
            "dataset_sha256": "other",
            "reservation_sha256": "B",
        },
    )
    with pytest.raises(ValueError, match="another population"):
        mod.bind_validation(tmp_path, tmp_path)
    assert not (tmp_path / "population-binding.json").exists()


def test_label_panel_fingerprints_the_annotator_and_matcher() -> None:
    mod = import_module("check_execution_label_quality")
    files = mod.producer_files()
    assert {
        "segmentation.py",
        "trend_fit.py",
        "trend_partition.py",
        "level_shift.py",
        "directions.py",
        "evaluation.py",
        "interval_agreement.py",
        "uv.lock",
    } <= files.keys()


def test_changed_label_evaluator_cannot_stamp_finished_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = import_module("check_execution_label_quality")
    result = tmp_path / "panel.json"
    version = {"interval_agreement.py": "first"}

    def paths(*_: object) -> tuple[()]:
        version["interval_agreement.py"] = "replacement"
        return ()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "labels",
            str(result),
            "--steps",
            "256",
            "--groups",
            "1",
            "--first-seed",
            "1",
            "--methods",
            "current",
        ],
    )
    monkeypatch.setattr(mod, "producer_files", version.copy)
    monkeypatch.setattr(mod, "drift_paths", paths)
    with pytest.raises(ValueError, match="changed during scoring"):
        mod.main()
    assert not result.exists()


@pytest.mark.parametrize("change", ["incomplete", "swapped", "finished", "changed_plan"])
def test_pause_transfer_binds_measurements_before_opening_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    import numpy as np

    mod = import_module("check_pause_target_transfer")
    training = import_module("fit_pause_targets")
    monkeypatch.setattr(mod, "protocol", lambda: {"release": "A"})
    write_json(tmp_path / "plan.json", {"release": "B" if change == "changed_plan" else "A"})
    (tmp_path / "fitted").mkdir()
    freeze = tmp_path / "fitted" / "freeze.json"
    write_json(freeze, {"model": "A"})
    model = SimpleNamespace(predict=lambda *a, **k: None)
    models = {"original": model}
    if change != "incomplete":
        models["refined"] = model
    monkeypatch.setattr(training, "load_predictors", lambda *_: models)
    monkeypatch.setattr(mod, "STRESS", ["mock family"])

    def paths(*_: object) -> SimpleNamespace:
        if change != "swapped":
            pytest.fail("Opened paths despite an incompatible input or completed score")
        assert (tmp_path / "opened.json").exists()
        write_json(freeze, {"model": "B"})
        return SimpleNamespace(inputs=None)

    monkeypatch.setattr(mod, "examples", paths)
    monkeypatch.setattr(
        mod, "experiment_counts", lambda *_: ([], [], np.zeros((1, 20), dtype=np.int64))
    )
    monkeypatch.setattr(mod, "summary", lambda _: {})
    if change == "finished":
        write_json(tmp_path / "results.json", {"already": True})
    with pytest.raises(ValueError, match=r"required|changed|already"):
        mod.score(tmp_path, tmp_path, tmp_path)
    assert (tmp_path / "opened.json").exists() == (change == "swapped")
    assert (tmp_path / "results.json").exists() == (change == "finished")


def test_challenger_cannot_overwrite_the_release_in_the_score_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = import_module("check_large_direction_transfer")
    (tmp_path / "selection").mkdir()
    write_json(tmp_path / "plan.json", mod.design())
    write_json(tmp_path / "dataset.json", {})
    write_json(tmp_path / "prior.json", {"excluded_seeds": list(mod.GROUPS)})
    write_json(
        tmp_path / "reservation.json",
        {"dataset_sha256": "D", "prior_sha256": digest(tmp_path / "prior.json")},
    )
    monkeypatch.setattr(
        mod.DatasetManifest,
        "for_modeling",
        lambda _: SimpleNamespace(content_sha256="D", members=[]),
    )
    write_json(
        tmp_path / "selection" / "freeze.json",
        {
            "control_bundle_sha256": mod.BUNDLE_SHA,
            "challenger": mod.CONTROL,
            "inputs": {p: digest(tmp_path / p) for p in ("dataset.json", "reservation.json")},
        },
    )
    with pytest.raises(ValueError, match="challenger"):
        mod.score(*(tmp_path,) * 4)
    assert not (tmp_path / "opened.json").exists()


@pytest.mark.parametrize("change", ["ensemble_plan", "mixed_plan", "mixed_weights"])
def test_native_validation_cannot_commit_new_inputs_after_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    ensemble = change == "ensemble_plan"
    mod = import_module("evaluate_ensemble_direction" if ensemble else "evaluate_mixed_direction")
    plan = tmp_path / "protocol.json"
    write_json(plan, mod.protocol())
    monkeypatch.setattr(mod, "input_digests", lambda *_: {})
    monkeypatch.setattr(
        mod.native,
        "development",
        lambda *_: (SimpleNamespace(content_sha256="D"), {"validation": {}}),
    )
    monkeypatch.setattr(mod.native, "PartitionCorpus", lambda *_: None)
    weights = {"control": "A"}

    def measurement(*_: object) -> tuple[dict[str, object], dict[str, object]]:
        if change == "mixed_weights":
            weights["control"] = "B"
        else:
            write_json(plan, {"different": True})
        return {}, {}

    if ensemble:
        monkeypatch.setattr(mod, "validation_probabilities", lambda *_: None)
        monkeypatch.setattr(mod.native, "measure_predictions", measurement)
    else:
        monkeypatch.setattr(mod, "implementation", dict)
        monkeypatch.setattr(mod, "weights", lambda *_: weights.copy())
        monkeypatch.setattr(mod, "load_validation_models", lambda *_: {})
        monkeypatch.setattr(mod.native, "measure", measurement)
    with pytest.raises(ValueError, match="changed"):
        mod.validate(*(tmp_path,) * 4)
    assert not (tmp_path / "native-validation.json").exists()


def test_completed_selection_panel_does_not_read_holdout_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = import_module("compare_selection_panels")
    write_json(tmp_path / "selection.json", {})
    write_json(tmp_path / "results.json", {})
    monkeypatch.setattr(mod, "checked", lambda *_: pytest.fail("opened model for completed score"))
    with pytest.raises(ValueError, match="already complete"):
        mod.score(tmp_path, tmp_path)


def test_swapped_selection_cannot_sign_existing_holdout_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = import_module("compare_selection_panels")
    write_json(tmp_path / "selection.json", {"choice": "A"})
    monkeypatch.setattr(mod, "choices", lambda *_: dict.fromkeys(("historical", *mod.PANELS), "A"))
    monkeypatch.setattr(mod, "checked", lambda *_: ({}, {}))
    monkeypatch.setattr(mod, "open_corpus", lambda *_: None)
    monkeypatch.setattr(mod, "COMPARISONS", ())

    def predictions(*_: object) -> dict[str, object]:
        write_json(tmp_path / "selection.json", {"choice": "B"})
        return {}

    monkeypatch.setattr(mod, "predictions", predictions)
    with pytest.raises(ValueError, match="changed during confirmation"):
        mod.score(tmp_path, tmp_path)
    assert not (tmp_path / "results.json").exists()


@pytest.mark.parametrize("invalid", ["negative_target", "probability"])
def test_probability_scores_reject_unusable_evidence(invalid: str) -> None:
    import numpy as np

    mod = import_module("compare_direction_context")
    labels = np.array([0, -2 if invalid == "negative_target" else -1])
    probabilities = np.array([[0.7, 0.2, 0.1], [0.2, 0.4, 0.4]])
    if invalid == "probability":
        probabilities[0] = [2, 0, 0]
    with pytest.raises(ValueError, match=r"metric targets|class scores"):
        mod.probability_metrics(labels, probabilities)


def test_policy_comparison_requires_same_feature_extraction() -> None:
    import numpy as np

    mod = import_module("fit_pause_targets")
    values = np.array([1.0, 0.4])
    left = SimpleNamespace(
        legacy_prices=False, legacy_regression=False, mean=values, scale=values, fill=values
    )
    right = SimpleNamespace(**(vars(left) | {"legacy_prices": True}))
    with pytest.raises(AssertionError):
        mod.check_preprocessing(
            SimpleNamespace(preprocessor=left), SimpleNamespace(preprocessor=right)
        )


@pytest.mark.parametrize("invalid", ["wrong_dtype", "nonfinite"])
def test_pause_checkpoint_loader_validates_numeric_weights(tmp_path: Path, invalid: str) -> None:
    import numpy as np
    from test_tcn_backend import fit

    mod = import_module("fit_pause_targets")
    _, result, _ = fit()
    from regimex.backends.tcn import TCNPredictor

    control = result.predictor
    assert isinstance(control, TCNPredictor)
    model = control.model
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    key = next(iter(weights))
    if invalid == "wrong_dtype":
        weights[key] = weights[key].astype(np.float64)
    else:
        weights[key].flat[0] = np.nan
    np.savez(tmp_path / "weights.npz", **weights)
    with pytest.raises(ValueError, match="TCN weight"):
        mod.load_weights(tmp_path, control)


def write_comparison_corpus(folder: Path) -> str:
    from test_data_catalog import dataset

    manifest, sources = dataset()
    locations: dict[str, dict[str, str]] = {}
    for source in sources:
        key = source.export.source.snapshot_id
        locations.setdefault(source.source_namespace, {})[key] = key + ".json"
        (folder / (key + ".json")).write_text(source.export.model_dump_json())
    write_json(folder / "locations.json", locations)
    write_json(folder / "reservation.json", {"dataset_sha256": manifest.content_sha256})
    (folder / "dataset.json").write_text(manifest.model_dump_json())
    return manifest.content_sha256


def test_profile_comparison_scores_real_references_at_each_length_and_pooled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    profile = import_module("compare_profile_21")
    corpus = profile.Corpus(tmp_path, expected_digest=write_comparison_corpus(tmp_path))
    monkeypatch.setattr(profile, "LENGTHS", (6,))
    model = SimpleNamespace(
        predict=lambda inputs, runtime: np.tile([0.0, 1.0, 0.0], (inputs.row_count, 1))
    )
    report = profile.measure_holdout(
        tmp_path, corpus, {"baseline": model, "tcn": model}, PREVIOUS_DIRECTION_POLICY
    )
    assert report["results"]["6"] == report["results"]["pooled"]
    assert report["results"]["6"]["baseline"] == report["results"]["6"]["tcn"]
    assert report["dataset_sha256"] == corpus.dataset.content_sha256


def test_population_plan_checks_the_labels_used_for_checkpoint_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = import_module("compare_training_populations")
    sampler = import_module("plateau_sampling")
    temporal = import_module("compare_temporal_architectures")
    corpus = mod.Corpus(tmp_path, expected_digest=write_comparison_corpus(tmp_path))
    train = tuple(m for m in corpus.dataset.members if m.partition == "train")
    monkeypatch.setattr(mod, "DATASET_SHA256", corpus.dataset.content_sha256)
    monkeypatch.setattr(mod, "ARMS", ("short-96",))
    monkeypatch.setattr(mod, "augmentation", lambda _: corpus)
    monkeypatch.setattr(mod, "audit_population", lambda *_: {})
    monkeypatch.setattr(mod, "scientific_environment", dict)
    monkeypatch.setattr(
        mod,
        "uniform_cohorts",
        lambda *_: dict.fromkeys(("short-96", "mixed-96", "mixed-192"), train),
    )
    with patch.object(sampler, "annotate", wraps=sampler.annotate) as annotate:
        mod.prepare(tmp_path, tmp_path, tmp_path / "exposure.json")
    assert annotate.call_args.kwargs["policy"] == PREVIOUS_DIRECTION_POLICY
    plan = mod.read(tmp_path / "development" / "plan.json")
    assert plan["reference_policy"] == PREVIOUS_DIRECTION_POLICY
    assert temporal.plan()["reference_policy"] == PREVIOUS_DIRECTION_POLICY
    expected = plan["validation_labels_sha256"]
    data = mod.training_data(corpus, expected_validation_labels_sha256=expected)
    assert data.labels.policy == data.validation_references.policy == PREVIOUS_DIRECTION_POLICY
    references, _ = corpus.references("validation", profile=mod.PROFILE)
    assert references.identity() == data.validation_references
    changed, _ = corpus.references("validation", profile=mod.PROFILE, policy=DIRECTION_POLICY_4_2)
    with pytest.raises(ValueError, match="annotations have changed"):
        mod.training_data(
            corpus, expected_validation_labels_sha256=mod.validation_labels_hash(changed)
        )


@pytest.mark.parametrize("change_during_prediction", [False, True])
def test_population_confirmation_replays_the_policy_on_every_holdout_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change_during_prediction: bool
) -> None:
    import numpy as np

    from regimex.model_contracts import ObservationInputs

    mod = import_module("confirm_training_populations")
    folder = mod.holdout_folder(tmp_path)
    folder.mkdir(parents=True)
    corpus = mod.Corpus(folder, expected_digest=write_comparison_corpus(folder))
    receipt = {"protocol": mod.protocol(), "dataset_sha256": corpus.dataset.content_sha256}
    assert receipt["protocol"]["reference_policy"] == PREVIOUS_DIRECTION_POLICY
    write_json(tmp_path / "confirmation" / "reservation.json", receipt)
    (tmp_path / "fitted").mkdir()
    freeze = tmp_path / "fitted" / "freeze.json"
    write_json(freeze, {})
    calls = 0

    def predict(inp: ObservationInputs, *, runtime: object) -> object:
        nonlocal calls
        calls += 1
        if change_during_prediction:
            freeze.write_text('{"validation_choice": "substituted"}')
        return np.tile([0.0, 1.0, 0.0], (inp.row_count, 1))

    model = SimpleNamespace(predict=predict)
    monkeypatch.setattr(mod, "checked_reservation", lambda *_: receipt)
    monkeypatch.setattr(mod, "frozen_models", lambda *_: ({"short-96": model}, "short-96"))
    monkeypatch.setattr(mod, "CONTRASTS", {})
    monkeypatch.setattr(mod, "LENGTHS", (6,))
    results = tmp_path / "confirmation" / "results.json"
    if change_during_prediction:
        with pytest.raises(ValueError, match="changed"):
            mod.score(tmp_path)
        assert not results.exists()
        return
    mod.score(tmp_path)
    result = mod.read(results)
    for partition in ("train", "validation", "test"):
        references, _ = corpus.references(
            partition, profile=mod.PROFILE, policy=PREVIOUS_DIRECTION_POLICY
        )
        assert result["reference_digests_by_partition"][partition] == references.content_sha256
    with pytest.raises(ValueError, match="already been scored"):
        mod.score(tmp_path)
    assert calls == 1


def test_forest_comparison_uses_the_original_exchange_annotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = import_module("compare_forest_training_mix")
    corpus = mod.Corpus(tmp_path, expected_digest=write_comparison_corpus(tmp_path))
    monkeypatch.setattr(mod, "evaluator", lambda samples: samples)
    samples = next(mod.batches(corpus, corpus.dataset.members))
    assert {s.annotations.policy for s in samples} == {PREVIOUS_DIRECTION_POLICY}


@pytest.mark.parametrize("change", ["configuration", "checkpoint", "policy", "register"])
def test_resuming_training_population_checks_the_completed_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from regimex.backends.tcn import TCNBackend
    from regimex.model_registry import TCNParameters, TrainingRuntime

    mod = import_module("compare_training_populations")
    candidate = {
        "dataset_sha256": "D",
        "policy": mod.POLICY.model_dump(mode="json"),
        "train": {"rows": 200},
    }
    plan = {
        "order": ["sample"],
        "environment": {},
        "augmentation_sha256": "A",
        "parameters": {"channels": 48},
        "reference_policy": PREVIOUS_DIRECTION_POLICY,
        "validation_labels_sha256": "V",
        "validation": {"rows": 50},
        "training_runtime": TrainingRuntime(threads=1).model_dump(mode="json"),
        "candidates": {"sample": candidate},
    }
    out = tmp_path / "fitted" / "sample"
    (out / "bundle").mkdir(parents=True)
    (tmp_path / "development").mkdir()
    (tmp_path / "confirmation").mkdir()
    plan_path = tmp_path / "development" / "plan.json"
    write_json(plan_path, plan)
    write_json(
        tmp_path / "confirmation" / "reservation.json",
        {
            "development_plan_sha256": digest(plan_path),
            "augmentation_sha256": "A",
            "protocol": {"reference_policy": PREVIOUS_DIRECTION_POLICY},
        },
    )
    manifest = {
        "model_version_id": "sample",
        "training": {
            "dataset_sha256": "D",
            "labels": {
                "kind": "automatic",
                "content_sha256": "L",
                "policy": PREVIOUS_DIRECTION_POLICY,
            },
            "validation_references": {
                "kind": "automatic",
                "content_sha256": "R",
                "policy": DIRECTION_POLICY_4_2 if change == "policy" else PREVIOUS_DIRECTION_POLICY,
            },
        },
    }
    write_json(out / "bundle" / "manifest.json", manifest)
    write_json(out / "bundle" / "validation.json", {"score": 0.5})
    history = [{"interval_macro_f1": 0.5}]
    summary = {
        "bundle_sha256": "dummy",
        "per_seed": history,
        "mean_interval_macro_f1": 0.5,
        "selected_checkpoint": {"score": 0.6 if change == "checkpoint" else 0.5},
        "bundle_path": "sample/bundle",
        "dataset_sha256": "D",
        "training_labels_sha256": "L",
        "validation_reference_sha256": "R",
        "validation_labels_sha256": "V",
        "fit_statistics": {"train_rows": 200, "validation_rows": 50},
    }
    write_json(out / "summary.json", summary)
    monkeypatch.setattr(mod, "ARMS", ("sample",))
    monkeypatch.setattr(mod, "scientific_environment", dict)
    monkeypatch.setattr(mod, "per_seed_history", lambda *_: history)
    config = SimpleNamespace(
        parameters=TCNParameters(channels=24 if change == "configuration" else 48),
        training_policy=mod.POLICY,
        analysis=mod.PROFILE,
        training_runtime=TrainingRuntime(threads=1),
    )
    monkeypatch.setattr(
        TCNBackend, "load_bundle", lambda *a, **k: SimpleNamespace(configuration=config)
    )
    registered = []
    monkeypatch.setattr(
        mod, "register_completed_bundle", lambda path, sha: registered.append((path, sha))
    )
    if change == "register":
        mod.fit(tmp_path)
        assert registered == [(out / "bundle", "dummy")]
    else:
        with pytest.raises(ValueError, match=r"configuration|summary|reference policy"):
            mod.fit(tmp_path)
        assert not (tmp_path / "fitted" / "freeze.json").exists()


def test_experiment_length_strata_do_not_depend_on_instrument_order() -> None:
    import numpy as np
    from support.evaluation import intervals, rows

    from regimex.directions import Direction

    mod = import_module("compare_temporal_architectures")
    refs = tuple(intervals(rows(n), [(0, n, Direction.GROWTH)]) for n in (6, 8))
    evaluation = SimpleNamespace(
        inputs=SimpleNamespace(
            info=[SimpleNamespace(experiment_id="same", step_count=n) for n in (6, 8)]
        ),
        references=refs,
        _decode=lambda _: (None, refs),
    )
    with pytest.raises(ValueError, match="different length strata"):
        mod.experiment_counts(evaluation, np.empty((14, 3)))


def test_label_panel_bootstrap_bounds_weight_memory_and_preserves_pairing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from numpy.typing import NDArray

    mod = import_module("check_label_comparison")
    monkeypatch.setattr(mod, "BOOTSTRAP_DRAWS", 31)
    groups = {
        i: {
            ("steady", "complete"): {
                "old": np.array([[i, 2, 3], [1, i, 1], [0, 2, 3]]),
                "new": np.array([[i, 4, 3], [0, 2, 2], [0, 2, 3]]),
            }
        }
        for i in range(8)
    }
    args = groups, ["steady"], ["complete"], ["old", "new"]
    expected = mod.bootstrap_views(*args, np.random.default_rng(42))
    monkeypatch.setattr(mod, "BOOTSTRAP_WEIGHT_BYTES", 8 * 8 * 3)
    rng = np.random.default_rng(42)
    batches = []

    def weights(n: int, probabilities: NDArray[np.float64], size: int) -> NDArray[np.int64]:
        batches.append(size)
        return rng.multinomial(n, probabilities, size=size)

    actual = mod.bootstrap_views(*args, SimpleNamespace(multinomial=weights))
    assert max(batches) == 3 and sum(batches) == 31
    np.testing.assert_array_equal(expected["complete"], actual["complete"])


def test_completed_historical_drift_binding_remains_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = import_module("check_ensemble_direction_transfer")
    monkeypatch.setattr(mod, "checked_population", lambda _: ("A", "B"))
    plan = tmp_path / "plan.json"
    validation = tmp_path / "validation.json"
    binding = tmp_path / "population-binding.json"
    write_json(plan, {})
    write_json(validation, {"plan_sha256": digest(plan)})
    write_json(
        binding,
        {
            "dataset_sha256": "A",
            "reservation_sha256": "B",
            "plan_sha256": digest(plan),
            "validation_sha256": digest(validation),
        },
    )
    original = binding.read_bytes()
    mod.bind_validation(tmp_path, tmp_path)
    assert binding.read_bytes() == original


def test_interrupted_forest_transfer_can_retry_same_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = import_module("check_forest_training_transfer")
    training = import_module("compare_forest_training_mix")
    monkeypatch.setattr(mod, "design", lambda *_: {})
    monkeypatch.setattr(mod, "GROUPS", [3])
    monkeypatch.setattr(training, "read_freeze", lambda _: {"winner": "candidate"})
    monkeypatch.setattr(training, "load_predictors", lambda *_: None)
    write_json(tmp_path / "plan.json", {})
    write_json(tmp_path / "freeze.json", {"result": "candidate"})
    calls = []

    def interrupted(*_: object) -> None:
        calls.append(True)
        raise RuntimeError("interrupted during inference")

    monkeypatch.setattr(mod, "evaluate_group", interrupted)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="during inference"):
            mod.score(*(tmp_path,) * 4)
    assert len(calls) == 2


@pytest.mark.parametrize("kind", ["large", "mixed", "ensemble"])
def test_drift_transfer_rejects_another_consistent_native_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    mod = import_module(f"check_{kind}_direction_transfer")
    (tmp_path / "selection").mkdir()
    groups = mod.GROUPS if kind == "large" else (*mod.GROUPS["validation"], *mod.GROUPS["test"])
    write_json(tmp_path / "prior.json", {"excluded_seeds": list(groups)})
    write_json(tmp_path / "dataset.json", {})
    write_json(
        tmp_path / "reservation.json",
        {"dataset_sha256": "D", "prior_sha256": digest(tmp_path / "prior.json")},
    )
    write_json(tmp_path / "plan.json", mod.protocol() if kind == "mixed" else mod.design())
    write_json(
        tmp_path / "selection" / "freeze.json",
        {
            "inputs": {
                "dataset.json": digest(tmp_path / "dataset.json"),
                "reservation.json": "other",
            }
        },
    )
    monkeypatch.setattr(
        mod.DatasetManifest,
        "for_modeling",
        lambda _: SimpleNamespace(content_sha256="D", members=[]),
    )
    with pytest.raises(ValueError, match="differs from the frozen selection"):
        if kind == "large":
            mod.score(*(tmp_path,) * 4)
        else:
            mod.score("test", *(tmp_path,) * 5)
    assert not list(tmp_path.glob("*opened.json"))


@pytest.mark.parametrize("architecture", ["baseline", "tcn"])
def test_context_and_slope_comparisons_replay_the_frozen_policy_on_a_streamed_holdout(
    tmp_path: Path, architecture: str
) -> None:
    import numpy as np
    from test_model_bundles import bundle

    profile = import_module("compare_profile_21")
    mod = import_module(
        "compare_baseline_context" if architecture == "baseline" else "compare_tcn_slopes"
    )
    corpus = profile.Corpus(tmp_path, expected_digest=write_comparison_corpus(tmp_path))
    root = tmp_path / architecture
    original = bundle(root)
    labels, _ = corpus.references("train", policy=DIRECTION_POLICY_4_2)
    validation, _ = corpus.references("validation", policy=DIRECTION_POLICY_4_2)
    training = original.training.model_copy(
        update={
            "labels": labels.identity(),
            "validation_references": validation.identity(),
            "dataset_sha256": corpus.dataset.content_sha256,
            "split_manifest_sha256": corpus.dataset.split_manifest_sha256,
        }
    )
    saved = original.model_copy(update={"training": training, "architecture_id": architecture})
    path = root / "manifest.json"
    path.write_text(saved.model_dump_json())
    # Older training plans identified the policy only through their frozen bundles.
    request = profile.request(architecture, "historical").model_dump(mode="json")
    write_json(tmp_path / "training-plan.json", {"requests": {architecture: request}})
    write_json(
        tmp_path / "freeze.json",
        {
            "bundles": {architecture: digest(path)},
            "training_plan_sha256": digest(tmp_path / "training-plan.json"),
        },
    )

    plan = mod.protocol(tmp_path, corpus) if architecture == "baseline" else mod.protocol(corpus)
    assert plan["reference_policy"] == DIRECTION_POLICY_4_2
    data = mod.profile_training_data(corpus, policy=plan["reference_policy"])
    assert data.labels == training.labels
    assert data.validation_references == training.validation_references
    export = corpus.snapshot(corpus.dataset.members[-1]).export
    model = SimpleNamespace(
        predict=lambda inp, runtime: np.tile([0.0, 1.0, 0.0], (inp.row_count, 1))
    )
    with patch.object(mod, "annotate", wraps=mod.annotate) as annotate:
        if architecture == "baseline":
            result = mod.compare(iter([(export, export)]), model, policy=plan["reference_policy"])
        else:
            result = mod.compare(
                iter([export]), dict.fromkeys(mod.MODES, model), policy=plan["reference_policy"]
            )
            assert result["paired_bootstrap"]["interval_macro_f1"]["interval_95pct"] is None
    assert result["experiments"] == 1
    assert annotate.call_args.kwargs["policy"] == DIRECTION_POLICY_4_2
    if architecture == "baseline":
        temporal = import_module("compare_temporal_architectures")
        with pytest.raises(ValueError, match="registered reference policy"):
            temporal.baseline(corpus, digest(path))


def test_baseline_preparation_failure_leaves_the_final_cohort_unopened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    baseline = import_module("compare_baseline_context")
    spec = baseline.GenerationSpec(
        dataset_id="baseline-check",
        plan=baseline.RawGenerationPlan(seed=83, experiment_count=3, step_count=128),
    )
    sample = tmp_path / "fixture"
    sample.mkdir()
    generated = baseline.generate_dataset(spec, sample, "baseline-context")
    monkeypatch.setattr(baseline, "GENERATION", spec)
    monkeypatch.setattr(baseline, "FINAL_DATASET_SHA256", generated["manifest"]["content_sha256"])
    plan = {"original_manifest": "abc", "reference_policy": DIRECTION_POLICY_4_2}
    monkeypatch.setattr(baseline, "protocol", lambda *args: plan)
    monkeypatch.setattr(baseline, "Corpus", lambda path: object())
    write_json(tmp_path / "validation-keys.json", [])
    write_json(tmp_path / "plan.json", plan)
    hashes = {}
    for mode in baseline.SummaryMode:
        path = tmp_path / f"{mode}-validation.json"
        write_json(path, {"pristine_interval_f1": 0.6, "gap_interval_f1": 0.6})
        hashes[mode] = digest(path)
    write_json(
        tmp_path / "freeze.json",
        {
            "plan_sha256": digest(tmp_path / "plan.json"),
            "validation_keys_sha256": digest(tmp_path / "validation-keys.json"),
            "validation_sha256": hashes,
            "selected": baseline.ORIGINAL,
            "bundles": {baseline.ORIGINAL: "abc"},
        },
    )
    model = SimpleNamespace(
        predict=lambda inp, runtime: np.tile([0.0, 1.0, 0.0], (inp.row_count, 1))
    )
    monkeypatch.setattr(baseline.BaselineBackend, "load_bundle", lambda *a, **k: model)
    history = tmp_path / "history.json"
    write_json(history, {"excluded_seeds": [], "identity_keys_sha256": []})
    folder = tmp_path / "final"
    with (
        patch.object(baseline, "prepare_masked_members", side_effect=InterruptedError),
        pytest.raises(InterruptedError),
    ):
        baseline.score(tmp_path, tmp_path, history)
    assert not folder.exists()
    baseline.score(tmp_path, tmp_path, history)
    assert baseline.read(folder / "results.json")[baseline.ORIGINAL]["experiments"] == 3
    assert baseline.read(folder / "exposure-index.json")["previous_sha256"] == digest(history)
    with pytest.raises(ValueError, match="already exists"):
        baseline.score(tmp_path, tmp_path, history)


def test_frozen_policy_requires_intact_and_consistent_automatic_references(tmp_path: Path) -> None:
    from test_model_bundles import bundle

    from regimex.model_bundles import BundleIntegrityError

    profile = import_module("compare_profile_21")
    root = tmp_path / "baseline"
    original = bundle(root)
    path = root / "manifest.json"
    committed = digest(path)
    with pytest.raises(ValueError, match="automatic exchange"):
        profile.frozen_reference_policy(root, committed)
    validation = original.training.validation_references.model_copy(
        update={"kind": "automatic", "policy": DIRECTION_POLICY_4_2}
    )
    labels = original.training.labels.model_copy(update={"policy": PREVIOUS_DIRECTION_POLICY})
    training = original.training.model_copy(
        update={"labels": labels, "validation_references": validation}
    )
    path.write_text(original.model_copy(update={"training": training}).model_dump_json())
    with pytest.raises(BundleIntegrityError, match="committed digest"):
        profile.frozen_reference_policy(root, committed)
    with pytest.raises(ValueError, match="automatic exchange"):
        profile.frozen_reference_policy(root, digest(path))
