"""Keep padded patches and neighboring instruments out of Transformer predictions."""

import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def test_paired_comparison_requires_labeled_steps_in_every_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    comparison = importlib.import_module("compare_temporal_architectures")
    monkeypatch.setattr(comparison, "DRAWS", 100)
    counts = np.zeros((2, 20), dtype=np.int64)
    counts[1, 13] = 12  # All labeled sideways steps were missed in this experiment.
    assert comparison.summary(counts[:1])["point_macro_f1"] is None
    assert comparison.summary(counts)["point_macro_f1"] == 0
    cohort = (["unlabeled", "missed"], np.array([256, 256]), counts)
    paired = comparison.paired(cohort, cohort)
    assert 0 < paired["point_macro_f1"]["defined_draws"] < 100
    assert paired["point_macro_f1"]["interval_95pct"] is None


def test_patch_predictions_preserve_partial_patches_and_sequence_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    candidates = importlib.import_module("temporal_candidates")
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(23)
        net = candidates.PatchEncoder(6, 32, dropout=0.15).eval()
        observations = torch.randn(3, 25, 6)
        lengths = torch.tensor([1, 13, 25])
        together = net(observations, lengths)
        assert together.shape == (3, 25, 3)
        for index, steps in enumerate(lengths.tolist()):
            expected = net(observations[index : index + 1, :steps], lengths[index : index + 1])
            torch.testing.assert_close(together[index, :steps], expected[0], rtol=1e-5, atol=2e-6)
            assert not together[index, steps:].count_nonzero()


@pytest.fixture
def temporal_comparison(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    comparison = importlib.import_module("compare_temporal_architectures")
    monkeypatch.setattr(comparison, "DRAWS", 4)
    return comparison


@pytest.mark.parametrize("change", ["winner", "tie", "seed", "update", "score", "mean", "missing"])
def test_unverified_temporal_selection_is_rejected_before_loading_weights(
    temporal_comparison: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    program = temporal_comparison
    directory = tmp_path / "fitted"
    directory.mkdir()
    reservation = {"plan": "example", "dataset_sha256": "sample"}
    program.write(tmp_path / "reservation.json", reservation)
    monkeypatch.setattr(program, "checked_plan", lambda _: reservation)
    preprocessing = directory / "preprocessing.npz"
    preprocessing.write_bytes(b"should remain unopened")
    models = [candidate.name for candidate in program.CANDIDATES]
    seeds = program.POLICY.seeds
    candidates: dict[str, dict[str, Any]] = {
        model: {
            "seed": seeds[0],
            "per_seed": [
                {"seed": seed, "update": program.POLICY.validation_updates[0], "score": 0.8}
                for seed in seeds
            ],
            "mean_score": 0.8,
            "validation": {"interval_macro_f1": 0.8},
        }
        for model in models
    }
    choice = models[0]
    assert program.validation_choice(dict(reversed(candidates.items()))) == choice
    first = candidates[choice]
    if change == "winner":
        choice = "unknown"
    elif change == "tie":
        choice = models[-1]
    elif change == "seed":
        first["seed"] = seeds[-1]
    elif change == "update":
        first["per_seed"][0]["update"] = 1
    elif change == "score":
        first["validation"]["interval_macro_f1"] = 0.9
    elif change == "mean":
        first["mean_score"] = 1.0
    else:
        candidates.pop(models[-1])
    program.write(
        directory / "freeze.json",
        {
            "plan": reservation["plan"],
            "holdout": reservation["dataset_sha256"],
            "reservation": program.sha256(tmp_path / "reservation.json"),
            "preprocessing": program.sha256(preprocessing),
            "validation_choice": choice,
            "candidates": candidates,
        },
    )
    with pytest.raises(ValueError, match="validation"):
        program.score(tmp_path, None)
    assert not (tmp_path / "opened.json").exists()


def test_paired_strata_require_aligned_reference_counts(temporal_comparison: ModuleType) -> None:
    np = pytest.importorskip("numpy")
    counts = np.zeros((2, 20), dtype=np.int64)
    group = (["a", "b"], np.array([256, 512]), counts)
    wrong = counts.copy()
    wrong[1, 2] += 1
    with pytest.raises(ValueError, match="reference support"):
        temporal_comparison.paired(group, (*group[:2], wrong))


def test_unregistered_lengths_cannot_disappear_from_paired_draws(
    temporal_comparison: ModuleType,
) -> None:
    np = pytest.importorskip("numpy")
    unknown = (["a", "b"], np.array([256, 768]), np.zeros((2, 20), dtype=np.int64))
    with pytest.raises(ValueError, match="membership"):
        temporal_comparison.paired(unknown, unknown)


def test_paired_interval_needs_independent_draws_in_each_stratum(
    temporal_comparison: ModuleType,
) -> None:
    np = pytest.importorskip("numpy")
    counts = np.zeros((2, 20), dtype=np.int64)
    group = (["a", "b"], np.array([256, 512]), counts)
    assert temporal_comparison.paired(group, group)["interval_macro_f1"]["interval_95pct"] is None
    single = (["a"], np.array([256]), counts[:1])
    assert temporal_comparison.paired(single, single)["interval_macro_f1"]["interval_95pct"] is None
