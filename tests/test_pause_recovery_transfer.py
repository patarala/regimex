"""The altered price-path challenge keeps execution schedules paired and weights frozen."""

import json
from importlib import import_module
from pathlib import Path

import pytest

from regimex.storage import digest, json_bytes


def test_replay_checks_transfer_reservation_before_loading_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    transfer = import_module("check_pause_recovery_transfer")
    (tmp_path / "plan.json").write_text(json.dumps(transfer.plan()))
    other = tmp_path / "other"
    other.mkdir()
    (other / "plan.json").write_text(json.dumps({"protocol": {"cohorts": {"transfer": [0]}}}))
    with pytest.raises(ValueError, match="different transfer groups"):
        transfer.score(tmp_path, other, tmp_path / "model")
    assert not (tmp_path / "opened.json").exists()


def test_interrupted_transfer_retries_only_the_identical_opening(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    import numpy as np

    from regimex.directions import AnalysisConfig

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    transfer = import_module("check_pause_recovery_transfer")
    comparison = import_module("compare_pause_recovery")
    monkeypatch.setattr(transfer, "FIRST_SEED", 1234)
    monkeypatch.setattr(transfer, "GROUPS", 1)
    previous = tmp_path / "comparison"
    previous.mkdir()
    plan = {"protocol": {"cohorts": {"transfer": [1234]}}}
    (previous / "plan.json").write_bytes(json_bytes(plan))
    inputs = {"plan_sha256": digest(previous / "plan.json"), "methods": [comparison.CONTROL]}
    selected = {"winner": comparison.CONTROL}
    freeze = previous / "freeze.json"
    original = json_bytes({**inputs, **selected, "scores": {}})
    freeze.write_bytes(original)
    monkeypatch.setattr(comparison, "fingerprint", lambda _: dict(inputs))
    monkeypatch.setattr(comparison, "choose", lambda *_: selected)
    (tmp_path / "plan.json").write_bytes(json_bytes(transfer.plan()))

    class Model:
        analysis = AnalysisConfig(version="2.2")
        attempts = 0

        def predict(self, batch: object, *, runtime: object) -> object:
            self.attempts += 1
            if self.attempts == 1:
                raise InterruptedError
            return np.full((8 * transfer.STEPS, 3), 1 / 3)

    model = Model()
    monkeypatch.setattr(transfer.TCNBackend, "load_bundle", lambda *a, **k: model)

    def run() -> None:
        transfer.score(tmp_path, previous, tmp_path / "model")

    with pytest.raises(InterruptedError):
        run()
    opened = (tmp_path / "opened.json").read_bytes()
    assert not (tmp_path / "results.json").exists()
    freeze.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="different inputs"):
        run()
    assert model.attempts == 1
    freeze.write_bytes(original)
    run()
    assert (tmp_path / "opened.json").read_bytes() == opened
    assert len(json.loads((tmp_path / "results.json").read_bytes())["rows"]) == 8
    with pytest.raises(ValueError, match="already been scored"):
        run()
    assert model.attempts == 2


@pytest.mark.parametrize("index", (0, 1))
def test_transfer_shapes_share_executions_and_separate_drift(
    monkeypatch: pytest.MonkeyPatch, index: int
) -> None:
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    transfer = import_module("check_pause_recovery_transfer")
    # Exercise the generator on a fixture seed outside the reserved cohorts.
    panel = list(transfer.paths(1230 + 2 * index, index))
    inputs = transfer.observed_inputs([case[-1] for case in panel])
    assert inputs.row_count == 8 * transfer.STEPS
    for market in transfer.MARKETS:
        cases = {
            shape: (expected, rows) for name, shape, expected, _, rows in panel if name == market
        }
        pauses, reference = cases["pause"]
        assert len(pauses) == 2 and all(32 <= stop - start <= 63 for start, stop in pauses)
        for shape, (expected, rows) in cases.items():
            assert [r.trade_count for r in rows] == [r.trade_count for r in reference]
            if shape != "pause":
                assert not expected
        end_prices = [
            cases[shape][1][-1].last_price for shape in ("pullback", "pause", "slowdown", "steady")
        ]
        assert end_prices == sorted(end_prices, reverse=bool(index)) and len(set(end_prices)) == 4
