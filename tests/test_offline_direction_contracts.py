"""Reproducibility and paired-grid contracts for offline direction comparisons."""

from importlib import import_module
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")


@pytest.fixture(autouse=True)
def scripts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_fresh_mixed_market_replays_reserved_exchange_and_labels(tmp_path: Path) -> None:
    from regimex.directions import PREVIOUS_DIRECTION_POLICY, DirectionAnnotations
    from regimex.exports import ExportV2
    from regimex.market_export import sample_snapshot

    preparation = import_module("prepare_large_direction")
    row = {"seed": 7, "steps": 64, "instruments": 1, "partition": "validation"}
    preparation.generate(
        row, output=tmp_path, policy=PREVIOUS_DIRECTION_POLICY, generator_version="4.0"
    )
    folder = tmp_path / "validation"
    data = ExportV2.model_validate_json((folder / "exports/7.json").read_bytes())
    labels = DirectionAnnotations.model_validate_json((folder / "annotations/7.json").read_bytes())
    assert labels.policy == PREVIOUS_DIRECTION_POLICY
    assert data.source.source_version == "4.0"
    assert data.source.run_id != sample_snapshot(seed=7, steps=64, instruments=1).source.run_id


def test_phase_opening_is_exclusive_and_preserves_json_number_types(tmp_path: Path) -> None:
    opening = import_module("evaluation_receipts").open_evaluation
    with (
        opening(tmp_path, {"n": 1}, phase="test"),
        pytest.raises(ValueError, match="already being scored"),
        opening(tmp_path, {"n": 1}, phase="test"),
    ):
        pass
    with (
        pytest.raises(ValueError, match="different inputs"),
        opening(tmp_path, {"n": True}, phase="test"),
    ):
        pass
    with opening(tmp_path, {"n": True}, phase="validation"):
        pass


@pytest.mark.parametrize("kind", ["status", "grid", "mask"])
def test_missing_data_comparison_rejects_misaligned_inputs(kind: str) -> None:
    from regimex.export_robustness import paired_metrics

    original = np.array([0, 1, 2])
    variant = np.array([-1, 1, 2]) if kind == "status" else original
    mask = np.array([False, True, False])
    if kind == "grid":
        variant = variant[:, None]
    window = mask if kind != "mask" else mask.astype(int)
    with pytest.raises(ValueError):
        paired_metrics(original, original, variant, window, mask)


def test_pooled_stratified_draws_match_scalar_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    comparison = import_module("compare_temporal_architectures")
    rng = np.random.default_rng(42)
    draws = 87
    monkeypatch.setattr(comparison, "DRAWS", draws)
    counts = rng.integers(2, 12, size=(9, 20))
    counts[:, 9] = np.minimum(counts[:, 9], counts[:, 10])
    selected = counts.copy()
    selected[:, [1, 4, 7, 12, 15, 18]] += 1
    lengths = np.tile(comparison.LENGTHS, 3)
    ids = list(range(len(lengths)))
    actual = comparison.paired((ids, lengths, counts), (ids, lengths, selected))
    rng = np.random.default_rng(comparison.DRAW_SEED)
    groups = [np.flatnonzero(lengths == n) for n in comparison.LENGTHS]
    samples = np.concatenate([rng.choice(g, (draws, len(g))) for g in groups], axis=1)
    expected: dict[str, list[float]] = {k: [] for k in actual}
    for sample in samples:
        a, b = comparison.summary(counts[sample]), comparison.summary(selected[sample])
        for key in expected:
            expected[key].append(b[key] - a[key])
    for key, values in expected.items():
        assert actual[key]["defined_draws"] == draws
        np.testing.assert_array_equal(
            actual[key]["interval_95pct"], np.quantile(values, [0.025, 0.975])
        )


def test_largest_intercept_change_uses_first_equal_maximum() -> None:
    context = import_module("direction_context_model")
    changes = np.array([1.0, 3.0, 3.0, 2.0, 4.0, 4.0, 1.0, -1.0])
    for width in (*range(1, len(changes) + 1), 128):
        if width == 128:
            changes = np.tile(changes, 256)
        expected = np.argmax(np.lib.stride_tricks.sliding_window_view(changes, width), axis=1)
        np.testing.assert_array_equal(context._rolling_argmax(changes, width), expected)


def test_transformer_ignores_nonfinite_batch_padding() -> None:
    torch = pytest.importorskip("torch")
    encoder = import_module("temporal_candidates").PatchEncoder(2, 8, 0).eval()
    with torch.inference_mode():
        sample = torch.ones(1, 8, 2)
        padded = torch.full((1, 24, 2), float("nan"))
        padded[:, :8] = sample
        expected = encoder(sample, torch.tensor([8]))
        result = encoder(padded, torch.tensor([8]))
    torch.testing.assert_close(result[:, :8], expected)
    assert not result[:, 8:].count_nonzero()


def test_replacement_population_cannot_pass_as_prior_latent_exposure(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    preparation = import_module("prepare_ensemble_direction")
    folder = tmp_path / "latent-training"
    folder.mkdir()
    (folder / "manifest.json").write_text('{"members":[]}')
    with pytest.raises(ValueError, match="fitted mixtures"):
        preparation.added_exposures(tmp_path, 1)


def test_controlled_batch_cannot_reshape_transposed_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    trial = import_module("check_adaptive_gap_transfer")
    monkeypatch.setattr(trial, "pairs", lambda *_: [(None, None, None)])
    monkeypatch.setattr(trial, "inputs_for", lambda *_: None)
    monkeypatch.setattr(trial, "references", lambda *_: None)
    wrong = np.full((3, 2 * trial.STEPS), 1 / 3)
    with pytest.raises(ValueError, match="class scores"):
        trial.evaluate_group(0, 0, lambda _: {"model": wrong}, {"model": trial.Totals()})


def test_overlapping_decoded_intervals_cannot_pass_as_fully_covered() -> None:
    pytest.importorskip("torch")
    from support.evaluation import intervals, rows

    from regimex.directions import Direction

    audit = import_module("evaluate_missing_data")
    spans = intervals(rows(12), [(0, 8, Direction.GROWTH), (8, 12, Direction.DECLINE)])
    overlap = spans[1].model_copy(update={"start": 6})
    with pytest.raises(ValueError, match="overlaps or gaps"):
        audit.dense_states([spans[0], overlap], 12)


def test_completed_drift_measurement_needs_each_candidates_finite_rates() -> None:
    pytest.importorskip("torch")
    trial = import_module("check_adaptive_gap_transfer")
    data = {
        "interval": {
            "pooled": {
                "macro_f1": 0.5,
                "per_class": {name: {"f1": 0.5} for name in trial.DIRECTION_NAMES},
            }
        },
        "changed": {"pooled": {"fraction": False}},
    }
    with pytest.raises(ValueError, match="finite rates"):
        trial.gate(data, data)


def test_short_and_singleton_baseline_evidence() -> None:
    pytest.importorskip("torch")
    baseline = import_module("compare_baseline_context")
    counts = np.ones((3, 3), dtype=np.int64)
    group = {"pristine": counts, baseline.GAP: counts}
    assert set(baseline.paired_intervals([group], [group])["interval_f1_delta_95pct"].values()) == {
        None
    }
    changed = {"pristine": 2 * counts, baseline.GAP: counts}
    with pytest.raises(ValueError, match="reference support"):
        baseline.paired_intervals([group], [changed])


def test_exactly_attainable_direction_context_coverage() -> None:
    context = import_module("direction_context_model")
    n = 100
    step = np.arange(n, dtype=float)
    known = step < 55
    prices = np.where(known, step / n, np.nan)
    y = np.nan_to_num(prices)
    moments = np.column_stack((known, step * known, y, step**2 * known, step * y, y**2))
    prefix = np.vstack((np.zeros(6), np.cumsum(moments, axis=0)))
    _, scores = context._window_features(prefix, prices, n, 0.001, 0.55)
    assert np.isfinite(scores).all()


@pytest.mark.parametrize("rate", [True, float("nan"), -0.5])
def test_invalid_panel_scores_cannot_select_an_arm(rate: object) -> None:
    pytest.importorskip("torch")
    panels = import_module("compare_selection_panels")
    scores: dict[str, dict[str, object]] = {
        name: {"interval_macro_f1": 0.5} for name in (*panels.ARMS, "ensemble")
    }
    scores[panels.ARMS[0]]["interval_macro_f1"] = rate
    with pytest.raises(ValueError, match="valid score"):
        panels.ranking(scores)


def test_native_scoring_cannot_bind_a_replaced_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from regimex.storage import write_json

    native = import_module("evaluate_large_direction")
    frozen = {"challenger": "candidate-a", "bundle_sha256": "a" * 64}
    (tmp_path / "selection").mkdir()
    write_json(tmp_path / "selection/freeze.json", {**frozen, "challenger": "candidate-b"})
    monkeypatch.setattr(
        native, "AdaptiveBackend", lambda: SimpleNamespace(load_bundle=lambda *a, **k: None)
    )
    monkeypatch.setattr(
        native,
        "development",
        lambda *_: (None, {"validation": SimpleNamespace(policy="retrospective-directions/3.0")}),
    )
    monkeypatch.setattr(native, "PartitionCorpus", lambda *_: None)
    with pytest.raises(ValueError, match="current freeze"):
        native.score_frozen(
            tmp_path, tmp_path, tmp_path, frozen, validation_qualified=True, evidence=lambda *_: {}
        )
    assert not (tmp_path / "opened.json").exists()


def test_bootstrap_reference_support_does_not_wrap_narrow_counts() -> None:
    pytest.importorskip("torch")
    trial = import_module("compare_temporal_architectures")
    left = np.zeros((1, 20), dtype=np.uint8)
    left[0, [0, 2]] = (250, 6)
    right = np.zeros_like(left)
    with pytest.raises(ValueError, match="reference support"):
        trial.paired((["a"], np.array([256]), left), (["a"], np.array([256]), right))


@pytest.mark.parametrize("phase", ["", "calibration", "holdout/score"])
def test_opening_rejects_unknown_evaluation_phase_before_creating_files(
    tmp_path: Path, phase: str
) -> None:
    opening = import_module("evaluation_receipts").open_evaluation
    with pytest.raises(ValueError, match="phase"), opening(tmp_path, {}, phase=phase):
        pass
    assert list(tmp_path.iterdir()) == []


def test_stability_cannot_compare_different_grids_or_unknown_classes() -> None:
    pytest.importorskip("torch")
    changed = import_module("check_adaptive_gap_transfer").changed_steps
    before = np.zeros(3, dtype=np.int64)
    for after, bounds in [(before[:, None], (0, 1)), (before, (0, 4)), (before + 4, (1, 3))]:
        with pytest.raises(ValueError):
            changed(before, after, bounds)


def test_controlled_measurement_requires_distinct_paths_and_candidates() -> None:
    pytest.importorskip("torch")
    measure = import_module("check_mixed_direction_transfer").measure
    for groups, names in [([1, 1], ["candidate"]), ([1], ["candidate", "candidate"])]:
        with pytest.raises(ValueError, match="distinct"):
            measure(groups, names, lambda _: pytest.fail("Duplicate cohort reached inference"))


def test_dataset_cannot_seal_substituted_annotations_or_exports(tmp_path: Path) -> None:
    from regimex.directions import DIRECTION_POLICY, PREVIOUS_DIRECTION_POLICY

    prepare = import_module("prepare_large_direction")
    row = {"partition": "train", "seed": 7, "steps": 64, "instruments": 1}
    prepare.generate(row, output=tmp_path)
    member = prepare.registered_member(tmp_path, row)
    prepare.check_generated_files(tmp_path, (member,), DIRECTION_POLICY)
    with pytest.raises(ValueError, match="policy"):
        prepare.check_generated_files(tmp_path, (member,), PREVIOUS_DIRECTION_POLICY)
    with pytest.raises(ValueError, match="generator source"):
        prepare.check_generated_files(
            tmp_path, (member.model_copy(update={"source_namespace": "other"}),), DIRECTION_POLICY
        )
    prepare.generate({**row, "seed": 8}, output=tmp_path)
    folder = tmp_path / "train"
    (folder / "exports/8.json").replace(folder / "exports/7.json")
    with pytest.raises(ValueError, match="seed group"):
        prepare.check_generated_files(tmp_path, (member,), DIRECTION_POLICY)
