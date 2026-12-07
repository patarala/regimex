"""Price-shape representation and a retrospective temporal convolutional classifier."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal, cast

import numpy as np
import torch
from pydantic import JsonValue
from torch import Tensor, nn
from torch.nn import functional as functional

from regimex.backends.checkpoints import ValidationCheckpoints
from regimex.backends.tcn_layout import (
    CONTEXT_SIZES as CONTEXT_SIZES,
)
from regimex.backends.tcn_layout import (
    DEFAULT_DILATIONS,
    SIDE_WINDOW_SIZES,
)
from regimex.backends.tcn_layout import TEMPORAL_NAMES as TEMPORAL_NAMES
from regimex.backends.tcn_layout import TEMPORAL_NUMERIC_NAMES as TEMPORAL_NUMERIC_NAMES
from regimex.backends.tcn_layout import (
    feature_names as feature_names,
)
from regimex.directions import DIRECTION_NAMES
from regimex.features import FEATURE_NAMES, DoubleArray, FloatArray, IntArray, Preprocessor
from regimex.model_bundles import CheckpointScores, RepeatOutcome
from regimex.model_contracts import HistoryCallback, SelectionEvaluator, score_checkpoint
from regimex.model_registry import TCNParameters, TrainingPolicy, TrainingRuntime
from regimex.prediction_inputs import (
    PredictionInputs,
    PreparedPredictionInputs,
    require_prepared_inputs,
    require_raw_inputs,
)
from regimex.torch_runtime import configure_torch_threads

Scorer = SelectionEvaluator

logger = logging.getLogger(__name__)
SELECTION_BATCH_SIZE: Literal[16] = 16


def _context_prefix(price: DoubleArray) -> DoubleArray:
    time = np.arange(len(price), dtype=np.float64)
    observed = np.isfinite(price)
    value = np.where(observed, price, 0.0)
    statistics = np.column_stack(
        (observed, time * observed, time * time * observed, value, value * value, time * value)
    )
    return np.vstack((np.zeros((1, 6)), statistics.cumsum(axis=0)))


def _price_context(
    prefix: DoubleArray,
    left: IntArray,
    right: IntArray,
    *,
    endpoints: tuple[DoubleArray, DoubleArray] | None = None,
) -> DoubleArray:
    """Fit observed prices against their actual steps inside each half-open window."""
    count, sx, sxx, sy, syy, sxy = (prefix[right] - prefix[left]).T
    denominator = np.maximum(count, 1)
    xx = np.maximum(0, sxx - sx * sx / denominator)
    xy = sxy - sx * sy / denominator
    valid = (count >= 2) & (xx > 0)
    width = right - left
    slope = np.divide(xy, xx, out=np.full(len(left), np.nan), where=valid)
    movement: DoubleArray = np.arcsinh(slope * (width - 1) / 0.01)
    if endpoints is None:
        return movement[:, None]
    yy = np.maximum(0, syy - sy * sy / denominator)
    fit = np.divide(xy * xy, xx * yy, out=np.zeros(len(left)), where=valid & (yy > 1e-16))
    first_price, last_price = endpoints
    change = last_price[right] - first_price[left]
    result = np.column_stack(
        (movement, np.clip(fit, 0, 1), np.arcsinh(change / 0.01), count / width)
    )
    result[~valid, :3] = np.nan
    return result


def _legacy_contexts(price: DoubleArray, side_slopes: bool) -> list[DoubleArray]:
    prefix = _context_prefix(price)
    positions = np.arange(len(price), dtype=np.int64)
    # Before each boundary, the count indexes the next observed price in the packed array.
    # Its predecessor is the last price before that boundary. The sentinel covers both ends.
    counts = prefix[:, 0].astype(np.int64)
    known = np.append(price[np.isfinite(price)], np.nan)
    endpoints = known[counts], known[counts - 1]
    contexts = [
        _price_context(
            prefix,
            np.maximum(0, positions - size // 2),
            np.minimum(len(price), positions + (size + 1) // 2),
            endpoints=endpoints,
        )
        for size in CONTEXT_SIZES
    ]
    if side_slopes:
        for size in SIDE_WINDOW_SIZES:
            # Both fits include the current step and stop at this instrument's endpoints.
            for left, right in (
                (np.maximum(0, positions - size + 1), positions + 1),
                (positions, np.minimum(len(price), positions + size)),
            ):
                contexts.append(_price_context(prefix, left, right))
    return contexts


@dataclass(slots=True)
class _WindowMoments:
    count: DoubleArray
    mean_step: DoubleArray
    mean_price: DoubleArray
    xx: DoubleArray
    xy: DoubleArray
    yy: DoubleArray

    def join_halves(self, half_width: int) -> _WindowMoments:
        """Merge adjacent windows using their means and centered sums of products."""
        left, right = slice(None, -half_width), slice(half_width, None)
        count = self.count[left] + self.count[right]
        fraction = self.count[right] / np.maximum(count, 1)
        weight = self.count[left] * fraction
        dx = self.mean_step[right] - self.mean_step[left]
        dy = self.mean_price[right] - self.mean_price[left]
        return _WindowMoments(
            count,
            self.mean_step[left] + fraction * dx,
            self.mean_price[left] + fraction * dy,
            self.xx[left] + self.xx[right] + weight * dx * dx,
            self.xy[left] + self.xy[right] + weight * dx * dy,
            self.yy[left] + self.yy[right] + weight * dy * dy,
        )


def _contexts(price: DoubleArray, side_slopes: bool) -> list[DoubleArray]:
    # All feature windows have power-of-two widths. Padding with zero-weight steps
    # lets the same merges handle instrument edges and missing prices.
    pad = max(CONTEXT_SIZES) // 2
    padded = np.pad(price, pad, constant_values=np.nan)
    observed = np.isfinite(padded)
    zero = np.zeros(len(padded))
    moments = _WindowMoments(
        observed.astype(np.float64),
        np.arange(len(padded), dtype=np.float64),
        np.where(observed, padded, 0),
        zero,
        zero,
        zero,
    )
    known = np.append(padded[observed], np.nan)
    counts = np.r_[0, np.cumsum(observed, dtype=np.int64)]
    first_price, last_price = known[counts], known[counts - 1]
    boundaries = np.clip(np.arange(-pad, len(price) + pad + 1), 0, len(price))
    centered = []
    sides = []
    width = 1
    while width < max(CONTEXT_SIZES):
        moments = moments.join_halves(width)
        width *= 2
        if width not in CONTEXT_SIZES and (not side_slopes or width not in SIDE_WINDOW_SIZES):
            continue
        valid = moments.count >= 2
        slope = np.divide(moments.xy, moments.xx, out=np.full(len(valid), np.nan), where=valid)
        if width in CONTEXT_SIZES:
            offset = pad - width // 2
            start = slice(offset, offset + len(price))
            stop = slice(offset + width, offset + width + len(price))
            length = boundaries[stop] - boundaries[start]
            fit = np.divide(
                moments.xy**2,
                moments.xx * moments.yy,
                out=np.zeros(len(valid)),
                where=valid & (moments.yy > 0),
            )
            change = last_price[stop] - first_price[start]
            centered.append(
                np.column_stack(
                    (
                        np.arcsinh(slope[start] * (length - 1) / 0.01),
                        np.where(valid[start], np.clip(fit[start], 0, 1), np.nan),
                        np.where(valid[start], np.arcsinh(change / 0.01), np.nan),
                        moments.count[start] / length,
                    )
                )
            )
        if side_slopes and width in SIDE_WINDOW_SIZES:
            for offset in (pad - width + 1, pad):
                start = slice(offset, offset + len(price))
                stop = slice(offset + width, offset + width + len(price))
                length = boundaries[stop] - boundaries[start]
                sides.append(np.arcsinh(slope[start] * (length - 1) / 0.01)[:, None])
    return centered + sides


def temporal_price_features(
    channels: FloatArray, *, side_slopes: bool, legacy_regression: bool = False
) -> FloatArray:
    """Price context for one completed instrument, including centered windows."""
    price, returns = channels.astype(np.float64).T
    observed = np.isfinite(price)
    if not observed.any() and np.isnan(channels).all():
        names = feature_names(side_slopes)
        width = len(names) // 2
        result = np.empty((len(price), len(names)), dtype=np.float32)
        for i, name in enumerate(names[:width]):
            coverage = name.endswith("_coverage")
            result[:, i] = 0.0 if coverage else np.nan
            result[:, width + i] = not coverage
        return result
    standardized = np.full(len(price), np.nan)
    scale = np.full(len(price), np.nan)
    if observed.any():
        deviation = float(price[observed].std())
        standardized[observed] = (price[observed] - price[observed].mean()) / max(deviation, 0.001)
        scale[:] = np.log1p(deviation / 0.001)
    result = np.column_stack(
        (
            np.arcsinh(price / 0.01),
            np.arcsinh(returns / 0.001),
            np.arcsinh(np.abs(returns) / 0.001),
            standardized,
            scale,
            *(_legacy_contexts if legacy_regression else _contexts)(price, side_slopes),
        )
    )
    if np.isinf(result).any():
        raise ValueError("temporal representation produced infinite values")
    return np.concatenate((result, np.isnan(result)), axis=1, dtype=np.float32)


def temporal_features(sequences: PredictionInputs, *, side_slopes: bool = False) -> FloatArray:
    """Derive temporal features from raw observation matrices on their original grids."""
    require_raw_inputs(sequences)
    if sequences.values.ndim != 2 or sequences.values.shape[1] != len(FEATURE_NAMES):
        raise ValueError("temporal representation requires raw observation features")
    return np.concatenate(
        [
            temporal_price_features(sequences.values[start:stop, :2], side_slopes=side_slopes)
            for start, stop in pairwise(sequences.offsets)
        ]
    )


@dataclass(frozen=True)
class TemporalPreprocessor(Preprocessor):
    legacy_regression: bool = False
    legacy_prices: bool = False

    def __post_init__(self) -> None:
        # Historical callers selected the first feature version with this flag alone.
        if self.legacy_regression:
            object.__setattr__(self, "legacy_prices", True)

    @classmethod
    def fit(cls, training: FloatArray, *, side_slopes: bool = False) -> TemporalPreprocessor:
        return cls._fit_channels(training, len(feature_names(side_slopes)) // 2)


class _ResidualBlock(nn.Module):
    def __init__(self, hidden: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(hidden, hidden, 3, padding=dilation, dilation=dilation)
        self.mix = nn.Conv1d(hidden, hidden, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: Tensor, mask: Tensor | None) -> Tensor:
        values = values + self.dropout(self.mix(self.conv(values).relu()))
        return values if mask is None else values * mask


class TCNClassifier(nn.Module):
    def __init__(
        self,
        features: int,
        hidden: int,
        dropout: float,
        dilations: tuple[int, ...] = DEFAULT_DILATIONS,
    ) -> None:
        super().__init__()
        self.input = nn.Conv1d(features, hidden, 1)
        self.blocks = nn.ModuleList(
            _ResidualBlock(hidden, dilation, dropout) for dilation in dilations
        )
        self.head = nn.Conv1d(hidden, len(DIRECTION_NAMES), 1)

    def forward(self, batch: Tensor, lengths: Tensor) -> Tensor:
        mask = None
        values = batch.transpose(1, 2)
        # Inspect CPU lengths without synchronizing an accelerator. The complete-grid
        # path also preserves the input device and the mask's broadcasting contract.
        if (
            batch.device.type != "cpu"
            or lengths.device.type != "cpu"
            or lengths.shape != (batch.shape[0],)
            or not bool(torch.all(lengths == batch.shape[1]))
        ):
            mask = (
                torch.arange(batch.shape[1], device=batch.device)[None, :] < lengths[:, None]
            ).unsqueeze(1)
            values = values * mask
        values = self.input(values)
        if mask is not None:
            values = values * mask
        # Re-mask every residual block so padded positions cannot feed back into valid ones.
        for block in self.blocks:
            values = block(values, mask)
        scores = self.head(values)
        if mask is not None:
            scores = scores * mask
        return cast(Tensor, scores.transpose(1, 2))


def _prediction_batch(
    sequences: PreparedPredictionInputs, selected: IntArray
) -> tuple[Tensor, Tensor]:
    require_prepared_inputs(sequences)
    lengths = sequences.offsets[selected + 1] - sequences.offsets[selected]
    width = int(lengths.max())
    if np.all(lengths == width) and (len(selected) == 1 or np.all(np.diff(selected) == 1)):
        start = sequences.offsets[selected[0]]
        stop = sequences.offsets[selected[-1] + 1]
        values = sequences.values[start:stop].reshape(len(selected), width, -1).copy()
        return torch.from_numpy(values), torch.from_numpy(lengths)
    values = np.zeros((len(selected), width, sequences.values.shape[1]), dtype=np.float32)
    for row, index in enumerate(selected):
        start, stop = sequences.offsets[index : index + 2]
        values[row, : stop - start] = sequences.values[start:stop]
    return torch.from_numpy(values), torch.from_numpy(lengths)


def predict_tcn(
    model: nn.Module,
    sequences: PreparedPredictionInputs,
    batch_size: int = SELECTION_BATCH_SIZE,
) -> DoubleArray:
    require_prepared_inputs(sequences)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("prediction batch size must be a positive integer")
    model.eval()
    result = np.empty((len(sequences.values), len(DIRECTION_NAMES)), dtype=np.float64)
    with torch.inference_mode():
        for first in range(0, len(sequences.info), batch_size):
            selected = np.arange(
                first, min(first + batch_size, len(sequences.info)), dtype=np.int64
            )
            batch, lengths = _prediction_batch(sequences, selected)
            probabilities = model(batch, lengths).softmax(dim=2).numpy()
            for row, index in enumerate(selected):
                start, stop = sequences.offsets[index : index + 2]
                result[start:stop] = probabilities[row, : stop - start]
    sideways, growth, decline = result.T
    result /= (sideways + growth + decline)[:, None]
    return result


def score_temporal_checkpoint(
    model: nn.Module,
    validation: PreparedPredictionInputs,
    scorer: Scorer,
    check_budget: Callable[[], None] | None,
) -> CheckpointScores:
    if check_budget is not None:
        check_budget()
    probabilities = predict_tcn(model, validation, batch_size=SELECTION_BATCH_SIZE)
    if check_budget is not None:
        check_budget()
    scores = score_checkpoint(scorer, probabilities)
    if check_budget is not None:
        check_budget()
    return scores


def _interval_weights(targets: IntArray, offsets: IntArray, power: float) -> FloatArray:
    weights = np.ones(len(targets), dtype=np.float32)
    if power:
        for start, stop in pairwise(offsets):
            labels = targets[start:stop]
            boundaries = np.concatenate(([0], np.flatnonzero(np.diff(labels)) + 1, [len(labels)]))
            if len(boundaries) >= 16:
                # The scalar power and the float32 cast are part of the training codec.
                # Runs of equal length receive exactly the same weight.
                lengths = np.diff(boundaries)
                distinct, indices = np.unique(lengths, return_inverse=True)
                factors = np.array(
                    [(len(labels) / length) ** power for length in distinct], np.float32
                )
                weights[start:stop] = np.repeat(factors[indices], lengths)
                continue
            for left, right in pairwise(boundaries):
                weights[start + left : start + right] = (len(labels) / (right - left)) ** power
        weights /= weights[targets >= 0].mean()
    return weights


@dataclass(slots=True)
class SupervisedBatch:
    inputs: Tensor
    lengths: Tensor
    targets: Tensor
    weights: Tensor

    @property
    def eligible_rows(self) -> int:
        return int((self.targets >= 0).sum())


def supervised_batch(
    training: PreparedPredictionInputs, targets: IntArray, weights: FloatArray, selected: IntArray
) -> SupervisedBatch:
    inputs, lengths = _prediction_batch(training, selected)
    labels = np.full(inputs.shape[:2], -1, dtype=np.int64)
    sample_weights = np.zeros(inputs.shape[:2], dtype=np.float32)
    for row, index in enumerate(selected):
        start, stop = training.offsets[index : index + 2]
        labels[row, : stop - start] = targets[start:stop]
        sample_weights[row, : stop - start] = weights[start:stop]
    return SupervisedBatch(
        inputs, lengths, torch.from_numpy(labels), torch.from_numpy(sample_weights)
    )


def _boundary_weights(targets: IntArray, offsets: IntArray) -> FloatArray:
    """Emphasize four training steps on each side of an internal direction change.

    Availability edges are not direction changes. Neighborhoods stay inside their
    own sequence and contiguous eligible block; overlapping neighborhoods use the
    same multiplier rather than compounding it.
    """
    weights = np.ones(len(targets), dtype=np.float32)
    for start, stop in pairwise(offsets):
        labels = targets[start:stop]
        eligible = labels >= 0
        changes = np.flatnonzero(eligible[1:] & eligible[:-1] & (labels[1:] != labels[:-1])) + 1
        if not len(changes):
            continue
        gaps = np.r_[-1, np.flatnonzero(~eligible), len(labels)]
        next_gap = gaps.searchsorted(changes)
        lefts = np.maximum(gaps[next_gap - 1] + 1, changes - 4)
        rights = np.minimum(gaps[next_gap], changes + 4)
        if len(changes) < 16:
            for left, right in zip(lefts, rights, strict=True):
                weights[start + left : start + right] = 2.0
        else:
            # A position is covered if more neighborhoods have started than ended.
            events = np.bincount(lefts, minlength=len(labels) + 1)
            events -= np.bincount(rights, minlength=len(labels) + 1)
            weights[start:stop][events[:-1].cumsum() > 0] = 2.0
    return weights


def _supervised_loss(
    logits: Tensor,
    targets: Tensor,
    class_weights: Tensor,
    sample_weights: Tensor,
    smoothing: float,
) -> Tensor:
    """Fit directions while smoothing only within a known training direction."""
    eligible = targets >= 0
    effective = class_weights[targets.clamp_min(0)] * eligible * sample_weights
    weight_sum = effective.sum()
    if not bool(weight_sum > 0):
        raise ValueError("supervised batch requires positive eligible target weight")
    losses = functional.cross_entropy(
        logits.transpose(1, 2), targets, weight=class_weights, ignore_index=-1, reduction="none"
    )
    loss = (losses * sample_weights).sum() / weight_sum
    if not smoothing:
        return loss
    within_direction = eligible[:, 1:] & eligible[:, :-1] & (targets[:, 1:] == targets[:, :-1])
    if bool(within_direction.any()):
        log_probabilities = logits.log_softmax(dim=2)
        changes = (
            (log_probabilities[:, 1:] - log_probabilities[:, :-1].detach())
            .square()
            .clamp_max(16)
            .mean(dim=2)
        )
        loss = loss + smoothing * changes[within_direction].mean()
    return loss


def train_batch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: SupervisedBatch,
    class_weights: Tensor,
    smoothing: float,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = _supervised_loss(
        model(batch.inputs, batch.lengths), batch.targets, class_weights, batch.weights, smoothing
    )
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite TCN training loss")
    torch.autograd.backward(loss)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def temporal_loss_weights(
    targets: IntArray, offsets: IntArray, power: float
) -> tuple[Tensor, FloatArray]:
    labels = targets[targets >= 0]
    counts = np.bincount(labels, minlength=len(DIRECTION_NAMES))
    if (counts == 0).any():
        raise ValueError("TCN requires all three training directions")
    class_weights = torch.tensor(len(labels) / (len(DIRECTION_NAMES) * counts), dtype=torch.float32)
    interval_weights = _interval_weights(targets, offsets, power)
    interval_weights *= _boundary_weights(targets, offsets)
    return class_weights, interval_weights


def train_tcn_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    training: PreparedPredictionInputs,
    targets: IntArray,
    class_weights: Tensor,
    interval_weights: FloatArray,
    *,
    rng: np.random.Generator,
    batch_size: int,
    smoothing: float,
    check_budget: Callable[[], None] | None = None,
) -> float:
    ordering = rng.permutation(len(training.info)).astype(np.int64)
    total_loss = 0.0
    total_labeled = 0
    for first in range(0, len(ordering), batch_size):
        if check_budget is not None:
            check_budget()
        selected: IntArray = ordering[first : first + batch_size]
        batch = supervised_batch(training, targets, interval_weights, selected)
        count = batch.eligible_rows
        if not count:
            continue
        loss = train_batch(model, optimizer, batch, class_weights, smoothing)
        total_loss += loss * count
        total_labeled += count
    return total_loss / total_labeled


@torch.random.fork_rng(devices=[])
def fit_tcn(
    training: PreparedPredictionInputs,
    targets: IntArray,
    validation: PreparedPredictionInputs,
    *,
    parameters: TCNParameters,
    policy: TrainingPolicy,
    runtime: TrainingRuntime,
    scorer: Scorer,
    check_budget: Callable[[], None] | None = None,
    on_history: HistoryCallback | None = None,
    on_repeat_end: Callable[[RepeatOutcome], None] | None = None,
) -> tuple[TCNClassifier, list[dict[str, JsonValue]], int]:
    """Fit saved numeric inputs with supervision kept outside prediction data."""
    require_prepared_inputs(training)
    require_prepared_inputs(validation)
    if (
        targets.dtype != np.int64
        or targets.shape != (len(training.values),)
        or not np.isin(targets, [-1, 0, 1, 2]).all()
        or training.values.shape[1] != validation.values.shape[1]
        or policy.optimizer != "adamw"
    ):
        raise ValueError("TCN requires aligned direction targets, features and AdamW policy")
    configure_torch_threads(runtime.threads)
    torch.use_deterministic_algorithms(True)
    class_weights, interval_weights = temporal_loss_weights(
        targets, training.offsets, parameters.interval_weight_power
    )
    best_state: dict[str, Tensor] | None = None
    best_score = -1.0
    best_seed = policy.seeds[0]
    history: list[dict[str, JsonValue]] = []
    for seed in policy.seeds:
        if check_budget is not None:
            check_budget()
        torch.default_generator.manual_seed(seed)
        rng = np.random.Generator(np.random.PCG64(seed))
        model = TCNClassifier(
            training.values.shape[1], parameters.channels, parameters.dropout, parameters.dilations
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=policy.learning_rate, weight_decay=policy.weight_decay
        )
        checkpoints = ValidationCheckpoints()
        for epoch in range(1, policy.epochs + 1):
            loss = train_tcn_epoch(
                model,
                optimizer,
                training,
                targets,
                class_weights,
                interval_weights,
                rng=rng,
                batch_size=policy.batch_size,
                smoothing=parameters.smoothing,
                check_budget=check_budget,
            )
            entry: dict[str, JsonValue] = {
                "seed": seed,
                "epoch": epoch,
                "training_loss": loss,
            }
            validate = (
                epoch == 1 or epoch % policy.validation_interval == 0 or epoch == policy.epochs
            )
            if validate:
                measurements = score_temporal_checkpoint(model, validation, scorer, check_budget)
                entry.update(measurements.model_dump())
                score = measurements.validation_segment_macro_f1
                logger.info(
                    "TCN seed=%s epoch=%s loss=%.4f validation_segment_macro_f1=%.4f",
                    seed,
                    epoch,
                    loss,
                    score,
                )
                if score > best_score:
                    best_score, best_seed = score, seed
                    best_state = {
                        key: tensor.detach().clone() for key, tensor in model.state_dict().items()
                    }
                checkpoints.observe(epoch, score)
            history.append(entry)
            reason = checkpoints.epoch_stop_reason(epoch, policy)
            checkpoints.report(
                seed, epoch, entry, reason, on_history=on_history, on_repeat_end=on_repeat_end
            )
            if reason:
                break
    assert best_state is not None
    best = TCNClassifier(
        training.values.shape[1], parameters.channels, parameters.dropout, parameters.dilations
    )
    best.load_state_dict(best_state)
    return best, history, best_seed
