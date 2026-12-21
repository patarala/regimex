"""Resume a fresh CPU fit from the last durable step after a simulated worker exit."""

from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import JsonValue

from regimex.application.training_checkpoint import CheckpointFiles, CheckpointRelay
from regimex.directions import AnalysisConfig
from regimex.model_registry import (
    FixedUpdatePolicy,
    InferenceRuntime,
    RoutedExpertsParameters,
    SegmentMoEParameters,
    TCNParameters,
    TrainingPolicy,
    TrainingRuntime,
)
from regimex.training_recovery import TrainingRecovery

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")


class WorkerExit(Exception):
    pass


@dataclass
class MemoryCheckpoint:
    stop_at: int
    saved: int = 0
    data: bytes | None = None
    restored_steps: int = 0

    def load(self) -> bytes | None:
        return self.data

    def due(self) -> bool:
        return True

    def save(self, payload: bytes) -> None:
        self.saved += 1
        self.data = payload
        if self.saved == self.stop_at:
            raise WorkerExit


@pytest.mark.parametrize(
    ("architecture", "cut"),
    [
        ("tcn", 2),
        ("segment-moe", 5),
        ("routed-experts", 6),
        ("updates", 1),
        ("updates", 4),
        ("updates", 9),
        ("updates", 14),
    ],
)
def test_retry_preserves_dropout_shuffling_early_stopping_and_selected_weights(
    architecture: str, cut: int
) -> None:
    from test_tcn_backend import inputs

    from regimex.backends.segment_moe import SegmentMoEBackend
    from regimex.backends.tcn import TCNBackend
    from regimex.model_contracts import FitResult, TrainingInputs

    observations = inputs("train", (48,) * 8)
    labels = np.tile(np.repeat(np.arange(3, dtype=np.int64), 16), 8)
    validation = inputs("validation", (48, 48))
    training = TrainingInputs(observations, labels, group_ids=tuple(str(i // 2) for i in range(8)))
    policy = TrainingPolicy(
        optimizer="adamw", epochs=6, batch_size=2, seeds=(11, 23), validation_interval=2, patience=2
    )
    updates = FixedUpdatePolicy(
        seeds=policy.seeds, updates=7, validation_updates=(3, 5, 7), batch_size=2
    )
    epoch_loss: list[dict[str, JsonValue]] = []
    calls = 0

    def run(recovery: TrainingRecovery | None) -> FitResult:
        def score(probabilities: object) -> float:
            nonlocal calls
            calls += 1
            return calls / 12 if architecture == "tcn" else 0.75

        epoch_loss.clear()
        train = replace(training, recovery=recovery, on_history=epoch_loss.append)
        analysis = AnalysisConfig(min_duration=4)
        runtime = TrainingRuntime(threads=1)
        if architecture == "routed-experts":
            pytest.importorskip("sklearn")
            from regimex.backends.routed_experts import RoutedExpertsBackend

            return RoutedExpertsBackend().fit(
                train,
                validation,
                parameters=RoutedExpertsParameters(trees=3, min_samples_leaf=1),
                policy=policy,
                analysis=analysis,
                runtime=runtime,
                evaluator=score,
            )
        if architecture == "segment-moe":
            return SegmentMoEBackend().fit(
                train,
                validation,
                parameters=SegmentMoEParameters(hidden_width=8),
                policy=policy,
                analysis=analysis,
                runtime=runtime,
                evaluator=score,
            )
        return TCNBackend().fit(
            train,
            validation,
            parameters=TCNParameters(channels=4, dilations=(1, 2), dropout=0.25),
            policy=updates if architecture == "updates" else policy,
            analysis=analysis,
            runtime=runtime,
            evaluator=score,
        )

    initial_rng = torch.random.get_rng_state()
    expected = run(None)
    expected_events = epoch_loss.copy()
    expected_checks = calls
    calls = 0
    state = MemoryCheckpoint(cut)
    with pytest.raises(WorkerExit):
        run(state)
    assert state.data is not None
    actual = run(state)
    assert state.restored_steps == cut
    assert state.saved == len(expected.history) and calls == expected_checks
    assert actual.history == expected.history
    assert actual.repeat_outcomes == expected.repeat_outcomes
    assert actual.selected_seed == expected.selected_seed == (23 if architecture == "tcn" else 11)
    assert actual.selected_settings == expected.selected_settings
    assert epoch_loss == expected_events
    torch.testing.assert_close(torch.random.get_rng_state(), initial_rng)
    runtime = InferenceRuntime(threads=1)
    np.testing.assert_array_equal(
        actual.predictor.predict(validation, runtime=runtime),
        expected.predictor.predict(validation, runtime=runtime),
    )
    for name in ("model", "segment", "temporal"):
        module = getattr(actual.predictor, name, None)
        if module is not None:
            ledger = getattr(expected.predictor, name).state_dict()
            for key, tensor in module.state_dict().items():
                torch.testing.assert_close(tensor, ledger[key], rtol=0, atol=0)


def test_checkpoint_files_are_atomic_bound_and_retry_after_lost_acknowledgement(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    first.mkdir()
    files = CheckpointFiles(first, "one-run")
    assert files.load() is None and files.due()
    writes: list[bytes] = []

    def store(data: bytes) -> None:
        writes.append(data)
        if len(writes) == 1:
            raise ConnectionError

    relay = CheckpointRelay(first, store)
    relay.flush()
    files.save(b"old")
    with pytest.raises(ConnectionError):
        relay.flush()
    relay.flush()
    relay.flush()
    assert len(writes) == 2 and writes[0] == writes[1]
    files.save(b"new")
    relay.flush()
    assert len(writes) == 3 and not files.due()
    second = tmp_path / "second"
    second.mkdir()
    CheckpointRelay(second, store).stage(writes[-1])
    assert CheckpointFiles(second, "one-run").load() == b"new"
    assert CheckpointFiles(second, "other-run").load() is None
    damaged = writes[-1][:-1] + b"!"
    CheckpointRelay(tmp_path, store).stage(damaged)
    assert CheckpointFiles(tmp_path, "one-run").load() is None
    with patch("regimex.application.training_checkpoint.os.replace", side_effect=OSError):
        files.save(b"failed")
    relay.flush()
    assert len(writes) == 3
    limited = CheckpointFiles(first, "one-run", max_bytes=32)
    limited.save(b"too big")
    assert not limited.due()
    relay.flush()
    assert len(writes) == 3


def test_incompatible_or_truncated_state_restarts_before_replaying_any_rows() -> None:
    from regimex.backends.neural_training import NeuralTraining

    policy = TrainingPolicy(optimizer="adamw", epochs=3, seeds=(11,))
    state = MemoryCheckpoint(0)
    search = NeuralTraining(policy, state, None, None)
    model = torch.nn.Linear(4, 3)
    search.start(11, np.random.default_rng(11), model)
    search.record(
        {"seed": 11, "epoch": 1, "training_loss": 1.0, "validation_segment_macro_f1": 0.6}
    )
    data = state.data
    assert data is not None
    for checkpoint, width in [
        (data, 8),
        (data.replace(b'"epoch":1', b'"epoch":3'), 4),
        (data[:-1], 4),
        (data + b"trailing", 4),
        (b"damaged", 4),
    ]:
        retry = MemoryCheckpoint(0, data=checkpoint)
        history: list[dict[str, JsonValue]] = []
        recovery = NeuralTraining(policy, retry, history.append, None)
        fresh = torch.nn.Linear(width, 3)
        expected = fresh.weight.detach().clone()
        rng = torch.random.get_rng_state()
        recovery.start(11, np.random.default_rng(11), fresh)
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        torch.testing.assert_close(fresh.weight, expected)
        assert retry.restored_steps == recovery.step == 0
        assert not history and not recovery.history
