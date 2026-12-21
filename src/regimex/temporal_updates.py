"""TCN fitting with explicit successful-update budgets and checkpoint selection."""

from collections.abc import Callable

import numpy as np
import torch
from pydantic import JsonValue
from torch import nn

from regimex.backends.neural_checkpoint import NeuralRecovery
from regimex.backends.neural_training import NeuralTraining
from regimex.backends.tcn_update_records import UpdateRecord
from regimex.features import IntArray
from regimex.model_bundles import RepeatOutcome
from regimex.model_contracts import HistoryCallback
from regimex.model_registry import FixedUpdatePolicy, TCNParameters, TrainingRuntime
from regimex.prediction_inputs import PreparedPredictionInputs, require_prepared_inputs
from regimex.temporal import (
    Scorer,
    TCNClassifier,
    score_temporal_checkpoint,
    supervised_batch,
    temporal_loss_weights,
    train_batch,
)
from regimex.torch_runtime import configure_torch_threads


def fit_tcn_updates(
    training: PreparedPredictionInputs,
    targets: IntArray,
    validation: PreparedPredictionInputs,
    *,
    parameters: TCNParameters,
    policy: FixedUpdatePolicy,
    runtime: TrainingRuntime,
    scorer: Scorer,
    check_budget: Callable[[], None] | None = None,
    on_history: HistoryCallback | None = None,
    on_repeat_end: Callable[[RepeatOutcome], None] | None = None,
    recovery: NeuralRecovery | None = None,
) -> tuple[TCNClassifier, list[dict[str, JsonValue]], int]:
    def build(features: int) -> TCNClassifier:
        return TCNClassifier(
            features, parameters.channels, parameters.dropout, parameters.dilations
        )

    return fit_temporal_updates(
        training,
        targets,
        validation,
        build=build,
        interval_weight_power=parameters.interval_weight_power,
        smoothing=parameters.smoothing,
        policy=policy,
        runtime=runtime,
        scorer=scorer,
        check_budget=check_budget,
        on_history=on_history,
        on_repeat_end=on_repeat_end,
        recovery=recovery,
    )


@torch.random.fork_rng(devices=[])
def fit_temporal_updates[Network: nn.Module](
    training: PreparedPredictionInputs,
    targets: IntArray,
    validation: PreparedPredictionInputs,
    *,
    build: Callable[[int], Network],
    interval_weight_power: float,
    smoothing: float,
    policy: FixedUpdatePolicy,
    runtime: TrainingRuntime,
    scorer: Scorer,
    check_budget: Callable[[], None] | None = None,
    on_history: HistoryCallback | None = None,
    on_repeat_end: Callable[[RepeatOutcome], None] | None = None,
    recovery: NeuralRecovery | None = None,
) -> tuple[Network, list[dict[str, JsonValue]], int]:
    """Use the same batches, loss and validation selection for each sequence classifier."""
    require_prepared_inputs(training)
    require_prepared_inputs(validation)
    FixedUpdatePolicy.model_validate(policy.model_dump())
    if (
        targets.dtype != np.int64
        or targets.shape != (len(training.values),)
        or not np.isin(targets, [-1, 0, 1, 2]).all()
        or training.values.shape[1] != validation.values.shape[1]
    ):
        raise ValueError("TCN requires aligned direction targets and prepared features")
    configure_torch_threads(runtime.threads)
    torch.use_deterministic_algorithms(True)
    class_weights, weights = temporal_loss_weights(targets, training.offsets, interval_weight_power)
    validation_updates = set(policy.validation_updates)
    fit = NeuralTraining(policy, recovery, on_history, on_repeat_end)
    for seed in policy.seeds:
        if check_budget is not None:
            check_budget()
        torch.default_generator.manual_seed(seed)
        rng = np.random.Generator(np.random.PCG64(seed))
        model = build(training.values.shape[1])
        (optimizer,) = fit.start(seed, rng, model)
        pass_index, consumed = 0, 0
        if fit.step and not fit.finished:
            last = UpdateRecord.model_validate(fit.history[-1])
            pass_index, consumed = last.pass_index - 1, last.batch_in_pass
        while not fit.finished:
            pass_index += 1
            before_pass = fit.step
            fit.start_pass()
            ordering = rng.permutation(len(training.info)).astype(np.int64)
            for batch_index, first in enumerate(range(0, len(ordering), policy.batch_size), 1):
                if batch_index <= consumed:
                    continue
                if check_budget is not None:
                    check_budget()
                selected: IntArray = ordering[first : first + policy.batch_size]
                batch = supervised_batch(training, targets, weights, selected)
                eligible = batch.eligible_rows
                if not eligible:
                    continue
                loss = train_batch(model, optimizer, batch, class_weights, smoothing)
                update = fit.step + 1
                real_rows = int(batch.lengths.sum())
                entry: dict[str, JsonValue] = {
                    "seed": seed,
                    "update": update,
                    "pass_index": pass_index,
                    "batch_in_pass": batch_index,
                    "training_loss": loss,
                    "trained_sequences": len(selected),
                    "real_rows": real_rows,
                    "padding_rows": batch.targets.numel() - real_rows,
                    "eligible_rows": eligible,
                }
                if update in validation_updates:
                    measurements = score_temporal_checkpoint(
                        model, validation, scorer, check_budget
                    )
                    entry.update(measurements.model_dump())
                fit.record(entry)
                if update == policy.updates:
                    break
            if fit.step == before_pass and not consumed:
                raise ValueError("TCN completed a pass without any supervised optimizer update")
            consumed = 0
    if check_budget is not None:
        check_budget()
    fit.select_best()
    return model, fit.history, fit.best_seed
