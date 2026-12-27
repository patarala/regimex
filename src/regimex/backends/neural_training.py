"""One repeat and checkpoint policy for the CPU AdamW training loops."""

import logging
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import torch
from pydantic import JsonValue
from torch import nn

from regimex.backends.checkpoints import ValidationCheckpoints
from regimex.backends.epoch_history import EpochRecord
from regimex.backends.neural_checkpoint import (
    History,
    Models,
    NeuralRecovery,
    Optimizers,
    SavedTraining,
    Weights,
    decode,
    encode,
)
from regimex.backends.tcn_update_records import UpdateRecord
from regimex.model_bundles import RepeatOutcome, RepeatStopReason
from regimex.model_contracts import HistoryCallback
from regimex.model_registry import FixedUpdatePolicy, TrainingPolicy

_LOG = logging.getLogger("regimex.training")
type Policy = TrainingPolicy | FixedUpdatePolicy


def _check_prefix(saved: SavedTraining, policy: Policy) -> None:
    """Reject gaps or impossible scores before replaying anything to the new attempt."""
    repeat = step = 0
    checks = ValidationCheckpoints()
    scored = False
    previous_pass = previous_batch = 0
    updates = set(policy.validation_updates) if isinstance(policy, FixedUpdatePolicy) else set()
    for row in saved.history:
        step += 1
        if isinstance(policy, FixedUpdatePolicy):
            record = UpdateRecord.model_validate(row)
            valid_step = (
                step == record.update
                and (record.pass_index, record.batch_in_pass) > (previous_pass, previous_batch)
                and record.pass_index <= previous_pass + 1
            )
            previous_pass, previous_batch = record.pass_index, record.batch_in_pass
            scheduled = step in updates
        else:
            epoch = EpochRecord.model_validate(row)
            valid_step = step == epoch.epoch
            scheduled = policy.validates(step)
        score = row.get("validation_segment_macro_f1")
        if (
            repeat >= len(policy.seeds)
            or row["seed"] != policy.seeds[repeat]
            or not valid_step
            or scheduled != (score is not None)
        ):
            raise ValueError("Invalid training checkpoint history")
        if score is not None:
            scored = True
            checks.observe(step, cast(float, score))
        if _stop(policy, checks, step):
            repeat += 1
            step = 0
            previous_pass = previous_batch = 0
            checks = ValidationCheckpoints()
    if scored != bool(saved.best):
        raise ValueError("Training checkpoint has inconsistent selection evidence")


def _stop(policy: Policy, checks: ValidationCheckpoints, step: int) -> RepeatStopReason | None:
    if isinstance(policy, FixedUpdatePolicy):
        return "update_limit" if step == policy.updates else None
    return checks.epoch_stop_reason(step, policy)


class NeuralTraining:
    """Keep the live optimizer state separate from the best inference weights."""

    def __init__(
        self,
        policy: Policy,
        recovery: NeuralRecovery | None,
        on_history: HistoryCallback | None,
        on_repeat_end: Callable[[RepeatOutcome], None] | None,
        *,
        check_recovery: Callable[[SavedTraining], None] | None = None,
    ) -> None:
        self.policy = policy
        self.recovery = recovery
        self.on_history = on_history
        self.on_repeat_end = on_repeat_end
        self.check_recovery = check_recovery
        self.history: History = []
        self.best_seed = policy.seeds[0]
        self.best_step = 0
        self.best_score = -1.0
        self._best: Weights = ()
        self._saved: SavedTraining | None = None
        self._pass_state: dict[str, Any] | None = None

    def _load(self) -> None:
        if self.recovery is None:
            return
        self.recovery.store.restored_steps = 0
        data = self.recovery.store.load()
        if data is None:
            return
        try:
            saved = decode(data, self.models, input_signature=self.recovery.input_signature)
            _check_prefix(saved, self.policy)
            if self.check_recovery is not None:
                self.check_recovery(saved)
        except ValueError, RuntimeError, TypeError, KeyError, OverflowError:
            _LOG.warning("Ignoring an invalid neural training checkpoint")
            return
        self._saved = saved
        self._best = saved.best
        self.recovery.store.restored_steps = len(saved.history)

    def start(self, seed: int, rng: np.random.Generator, *models: nn.Module) -> Optimizers:
        self.seed = seed
        self.step = 0
        self.finished = False
        self.checks = ValidationCheckpoints()
        self.rng = rng
        self.models: Models = models
        self.optimizers = tuple(
            torch.optim.AdamW(
                model.parameters(),
                lr=self.policy.learning_rate,
                weight_decay=self.policy.weight_decay,
            )
            for model in models
        )
        self._pass_state = None
        if seed == self.policy.seeds[0]:
            self._load()
        if (saved := self._saved) is not None:
            # Rebuild patience, repeat outcomes and live charts using the same
            # decisions as a continuous fit. Earlier repeats need no training.
            while len(self.history) < len(saved.history):
                row = saved.history[len(self.history)]
                if row["seed"] != seed:
                    break
                self.record(row, replay=True)
            if len(self.history) == len(saved.history):
                if not self.finished:
                    saved.restore(self.models, self.optimizers, rng)
                self._saved = None
        return self.optimizers

    def start_pass(self) -> None:
        # Fixed-update checkpoints can land inside a shuffled pass. Recreate
        # its permutation from the state before the draw, then skip consumed batches.
        if self.recovery is not None:
            self._pass_state = dict(self.rng.bit_generator.state)

    def _save(self) -> None:
        if self.recovery is None or not self.recovery.store.due():
            return
        try:
            data = encode(
                self.models,
                self.optimizers,
                self._best,
                self.history,
                self._pass_state or dict(self.rng.bit_generator.state),
                input_signature=self.recovery.input_signature,
            )
        except ValueError:
            _LOG.warning("Training state cannot be checkpointed within the recovery limits")
            self.recovery = None
            return
        self.recovery.store.save(data)

    def record(self, row: dict[str, JsonValue], *, replay: bool = False) -> None:
        self.step += 1
        score = cast(float | None, row.get("validation_segment_macro_f1"))
        if score is not None:
            self.checks.observe(self.step, score)
            if score > self.best_score:
                self.best_score, self.best_step, self.best_seed = score, self.step, self.seed
                if not replay:
                    self._best = tuple(
                        {name: value.detach().clone() for name, value in model.state_dict().items()}
                        for model in self.models
                    )
        self.history.append(row)
        reason = _stop(self.policy, self.checks, self.step)
        self.finished = reason is not None
        if not replay:
            self._save()
        self.checks.report(
            self.seed,
            self.step,
            row,
            reason,
            on_history=self.on_history,
            on_repeat_end=self.on_repeat_end,
        )

    def select_best(self) -> None:
        for model, weights in zip(self.models, self._best, strict=True):
            model.zero_grad(set_to_none=True)
            model.load_state_dict(weights)
            model.eval()
