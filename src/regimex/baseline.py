"""Logistic regression on per-instrument window summaries."""

import logging
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import chain
from typing import cast

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from regimex.contracts import MAX_STEPS
from regimex.directions import DIRECTION_NAMES
from regimex.features import DoubleArray, FloatArray, IntArray
from regimex.model_contracts import HistoryCallback, SelectionEvaluator, score_checkpoint
from regimex.model_registry import SummaryMode
from regimex.prediction_inputs import PreparedPredictionInputs, require_prepared_inputs

logger = logging.getLogger(__name__)
Scorer = SelectionEvaluator
AccumulationDtype = type[np.float32] | type[np.float64]
_BASELINE_BATCH_ROWS = 8192
# Standardizing wide aggregate rows in small batches keeps the float64 scratch in cache.
_PREDICTION_BATCH_ROWS = 128
# Limit temporary storage for reducing windows. Observation masks cover one instrument at a time.
_WINDOW_BATCH_ELEMENTS = 65_536
_BUDGET_CHECK_INTERVAL = 128


def _observed_channels(block: FloatArray) -> NDArray[np.bool_]:
    # Numeric channels precede their indicators. The indicators themselves are always observed.
    channels = block.shape[-1] // 2
    known = np.ones(block.shape, dtype=np.bool_)
    known[..., :channels] = block[..., channels:] == 0
    return known


def _statistics(
    block: FloatArray, observed_only: bool, accumulation_dtype: AccumulationDtype
) -> FloatArray:
    """Reduce the time axis of one window or a batch of equal-length windows."""
    if not observed_only:
        mean = cast(
            FloatArray | DoubleArray, block.mean(axis=-2, dtype=accumulation_dtype, keepdims=True)
        )
        return np.concatenate(
            (
                mean.squeeze(axis=-2),
                block.std(axis=-2, dtype=accumulation_dtype, mean=mean),
                block.min(axis=-2),
                block.max(axis=-2),
            ),
            axis=-1,
            dtype=np.float32,
        )

    known = _observed_channels(block)
    count = known.sum(axis=-2)
    denominator = np.maximum(1, count)
    observed_mean = block.sum(axis=-2, where=known, dtype=np.float64) / denominator
    residual = block - np.expand_dims(observed_mean, -2)
    np.square(residual, out=residual)
    variance = residual.sum(axis=-2, where=known) / denominator
    minimum = block.min(axis=-2, where=known, initial=np.inf)
    maximum = block.max(axis=-2, where=known, initial=-np.inf)
    # Empty numeric windows use zero in standardized feature space. Their
    # missingness channels retain the distinction from genuine observed zeros.
    return np.concatenate(
        (
            observed_mean,
            np.sqrt(variance),
            np.where(count, minimum, 0),
            np.where(count, maximum, 0),
        ),
        axis=-1,
        dtype=np.float32,
    )


def _dense_window_statistics(
    values: FloatArray,
    size: int,
    centers: IntArray,
    output: FloatArray | DoubleArray,
    dtype: AccumulationDtype,
    observed_only: bool,
    check_budget: Callable[[], None] | None,
) -> None:
    """Reduce overlapping windows together, visiting each center's samples in time order."""
    if check_budget is not None:
        check_budget()
    length, channels = values.shape
    left, right = size // 2, (size + 1) // 2
    batch_size = max(1, _WINDOW_BATCH_ELEMENTS // (4 * channels))
    known = None
    count_prefix = None
    summands = minima = maxima = values
    if observed_only:
        dtype = np.float64
    if observed_only and np.any(values[:, channels // 2 :]):
        known = _observed_channels(values)
        summands = np.where(known, values, np.float32(0))
        minima = np.where(known, values, np.float32(np.inf))
        maxima = np.where(known, values, np.float32(-np.inf))
        count_prefix = np.empty((length + 1, channels), dtype=np.int64)
        count_prefix[0] = 0
        np.cumsum(known, axis=0, out=count_prefix[1:])

    def overlapping_rows(start: int, stop: int) -> Iterator[tuple[slice, slice]]:
        # A shift contributes one contiguous slice to all centers it overlaps.
        for offset in range(max(-left, 1 - stop), min(right, length - start)):
            if check_budget is not None and offset % _BUDGET_CHECK_INTERVAL == 0:
                check_budget()
            lo, hi = max(start, -offset), min(stop, length - offset)
            yield slice(lo - start, hi - start), slice(lo + offset, hi + offset)

    for first in range(0, len(centers), batch_size):
        if check_budget is not None:
            check_budget()
        batch = centers[first : first + batch_size]
        start, stop = int(batch[0]), int(batch[-1]) + 1
        rows = output[first : first + len(batch)].reshape(len(batch), 4, channels)
        mean = np.zeros((len(batch), channels), dtype=dtype)
        low = np.full(mean.shape, np.inf, dtype=np.float32)
        high = np.full(mean.shape, -np.inf, dtype=np.float32)
        # Keeping time as the outer loop preserves the historical float32 sum order.
        for dest, src in overlapping_rows(start, stop):
            mean[dest] += summands[src]
            np.minimum(low[dest], minima[src], out=low[dest])
            np.maximum(high[dest], maxima[src], out=high[dest])
        begins, ends = np.maximum(0, batch - left), np.minimum(length, batch + right)
        if count_prefix is None:
            counts = (ends - begins)[:, None]
        else:
            counts = count_prefix[ends] - count_prefix[begins]
            empty = counts == 0
            counts[empty] = 1
            low[empty] = high[empty] = 0
        mean /= counts
        rows[:, 0] = mean.astype(np.float32, copy=False)
        rows[:, 2] = low
        rows[:, 3] = high
        variance = np.zeros_like(mean)
        scratch = np.empty_like(mean)
        for dest, src in overlapping_rows(start, stop):
            diff = scratch[dest]
            np.subtract(values[src], mean[dest], out=diff)
            np.square(diff, out=diff)
            if known is not None:
                diff *= known[src]
            variance[dest] += diff
        variance /= counts
        np.sqrt(variance, out=variance)
        rows[:, 1] = variance.astype(np.float32, copy=False)


def _fill_sequence_aggregates(
    values: FloatArray,
    context_sizes: tuple[int, ...],
    summaries: SummaryMode,
    steps: range | IntArray,
    output: FloatArray | DoubleArray,
    accumulation_dtype: AccumulationDtype,
    check_budget: Callable[[], None] | None,
) -> None:
    width = values.shape[1] * 4
    if (
        check_budget is None
        and 1 < len(values) <= MAX_STEPS
        and values.dtype == np.float32
        and accumulation_dtype == np.float64
        and np.all(values.view(np.uint32) == values[0].view(np.uint32))
    ):
        # A binary32 significand has 24 bits. Even MAX_STEPS identical terms
        # sum exactly in binary64, so every nonempty window has the same summary.
        summary = _statistics(values[:1], summaries.observed_only, accumulation_dtype)
        for column in range(0, output.shape[1], width):
            output[:, column : column + width] = summary
        return
    centers = np.asarray(steps, dtype=np.int64)
    consecutive = steps.step == 1 if isinstance(steps, range) else np.all(np.diff(centers) == 1)
    # NumPy reduces a contiguous time axis differently (e.g. a one-column feature matrix).
    dense = consecutive and values.flags.c_contiguous and values.shape[1] > 1
    # Even a window centered on the first or last step covers the full sequence at this size.
    whole_sequence_size = 2 * len(values) - 1
    whole = None
    if summaries.whole_sequence or any(size >= whole_sequence_size for size in context_sizes):
        if check_budget is not None:
            check_budget()
        whole = _statistics(values, summaries.observed_only, accumulation_dtype)
        if summaries.whole_sequence:
            output[:, -width:] = whole
    for index, size in enumerate(context_sizes):
        columns = slice(index * width, (index + 1) * width)
        if whole is not None and size >= whole_sequence_size:
            if check_budget is not None:
                check_budget()
            output[:, columns] = whole
            continue
        left_width, right_width = size // 2, (size + 1) // 2
        if dense and size <= len(centers):
            _dense_window_statistics(
                values,
                size,
                centers,
                output[:, columns],
                accumulation_dtype,
                summaries.observed_only,
                check_budget,
            )
            continue
        if size >= len(values):
            # Several centers can cover the entire instrument, even when the edge windows do not.
            first, last = centers.searchsorted([len(values) - right_width, left_width + 1])
            if first < last:
                if whole is None:
                    if check_budget is not None:
                        check_budget()
                    whole = _statistics(values, summaries.observed_only, accumulation_dtype)
                output[first:last, columns] = whole
        else:
            # Only fully contained windows have the common shape needed for a batched reduction.
            first, last = centers.searchsorted([left_width, len(values) - right_width + 1])
            last = max(first, last)
        for row in chain(range(first), range(last, len(centers))):
            if check_budget is not None and row % _BUDGET_CHECK_INTERVAL == 0:
                check_budget()
            step = centers[row]
            left = max(0, step - left_width)
            right = min(len(values), step + right_width)
            output[row, columns] = _statistics(
                values[left:right], summaries.observed_only, accumulation_dtype
            )
        if size < len(values) and first < last:
            windows = np.lib.stride_tricks.sliding_window_view(values, size, axis=0).swapaxes(1, 2)
            batch_elements = min(values.size, _WINDOW_BATCH_ELEMENTS)
            batch_size = max(1, min(128, batch_elements // (size * values.shape[1])))
            for start in range(first, last, batch_size):
                if check_budget is not None:
                    check_budget()
                stop = min(start + batch_size, last)
                starts = centers[start:stop] - left_width
                if consecutive or np.all(np.diff(starts) == 1):
                    batch = windows[starts[0] : starts[-1] + 1]
                else:
                    batch = windows[starts]
                output[start:stop, columns] = _statistics(
                    batch, summaries.observed_only, accumulation_dtype
                )


def aggregate(
    sequences: PreparedPredictionInputs,
    context_sizes: tuple[int, ...],
    summaries: SummaryMode = SummaryMode.LOCAL_AND_GLOBAL,
    *,
    accumulation_dtype: AccumulationDtype = np.float64,
    check_budget: Callable[[], None] | None = None,
) -> FloatArray:
    """Mean, std, min and max in the configured per-instrument windows.

    Each instrument is summarized independently. Windows stop at sequence edges;
    labels and reference boundaries do not enter the aggregates.
    """
    require_prepared_inputs(sequences)
    width = summaries.width(sequences.values.shape[1], context_sizes)
    result = np.empty((len(sequences.values), width), dtype=np.float32)
    for start, stop in zip(sequences.offsets[:-1], sequences.offsets[1:], strict=True):
        values = sequences.values[start:stop]
        _fill_sequence_aggregates(
            values,
            context_sizes,
            summaries,
            range(len(values)),
            result[start:stop],
            accumulation_dtype,
            check_budget,
        )
    return result


def _training_aggregates(
    sequences: PreparedPredictionInputs,
    targets: IntArray,
    context_sizes: tuple[int, ...],
    summaries: SummaryMode,
    check_budget: Callable[[], None],
) -> DoubleArray:
    eligible = targets >= 0
    width = summaries.width(sequences.values.shape[1], context_sizes)
    result = np.empty((int(eligible.sum()), width), dtype=np.float64)
    position = 0
    for start, stop in zip(sequences.offsets[:-1], sequences.offsets[1:], strict=True):
        steps = np.flatnonzero(eligible[start:stop])
        if len(steps):
            end = position + len(steps)
            # Unlabeled neighbors still contribute to a labeled step's context.
            _fill_sequence_aggregates(
                sequences.values[start:stop],
                context_sizes,
                summaries,
                steps,
                result[position:end],
                np.float64,
                check_budget,
            )
            position = end
    return result


@dataclass(frozen=True)
class LinearModel:
    coefficients: DoubleArray
    intercept: DoubleArray
    mean: DoubleArray
    scale: DoubleArray
    context_sizes: tuple[int, ...]
    summaries: SummaryMode = SummaryMode.LOCAL_AND_GLOBAL
    accumulation_dtype: AccumulationDtype = np.float64

    def predict(self, sequences: PreparedPredictionInputs) -> DoubleArray:
        return self.predict_aggregates(
            aggregate(
                sequences,
                self.context_sizes,
                self.summaries,
                accumulation_dtype=self.accumulation_dtype,
            )
        )

    def predict_aggregates(self, values: FloatArray | DoubleArray) -> DoubleArray:
        result = np.empty((len(values), len(DIRECTION_NAMES)), dtype=np.float64)
        scratch = np.empty((min(len(values), _PREDICTION_BATCH_ROWS), len(self.mean)))
        for start in range(0, len(values), _PREDICTION_BATCH_ROWS):
            batch = values[start : start + _PREDICTION_BATCH_ROWS]
            normalized = scratch[: len(batch)]
            np.subtract(batch, self.mean, out=normalized)
            normalized /= self.scale
            scores = result[start : start + len(batch)]
            np.matmul(normalized, self.coefficients.T, out=scores)
            scores += self.intercept
            scores -= scores.max(axis=1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=1, keepdims=True)
        return result


def fit_baseline(
    training: PreparedPredictionInputs,
    targets: IntArray,
    validation: PreparedPredictionInputs,
    *,
    regularization_candidates: tuple[float, ...],
    seed: int,
    threads: int,
    context_sizes: tuple[int, ...],
    scorer: Scorer,
    summaries: SummaryMode = SummaryMode.LOCAL_AND_GLOBAL,
    check_budget: Callable[[], None] = lambda: None,
    on_history: HistoryCallback | None = None,
) -> tuple[LinearModel, list[JsonValue], float]:
    # Restored models predict from numeric weights using NumPy alone.
    from sklearn.exceptions import ConvergenceWarning  # type: ignore[import-untyped]
    from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
    from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
    from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

    require_prepared_inputs(training)
    require_prepared_inputs(validation)
    if targets.shape != (len(training.values),):
        raise ValueError("baseline training targets must align with every observation")
    eligible = targets >= 0
    y = targets[eligible]
    if not np.array_equal(np.unique(y), np.arange(len(DIRECTION_NAMES))):
        raise ValueError("baseline requires all three training directions")
    logger.info("Building baseline aggregates for %s eligible training rows", len(y))
    x = _training_aggregates(training, targets, context_sizes, summaries, check_budget)
    # All eligible rows contribute. Batching bounds scaling memory; only the
    # floating-point reduction order differs from a single full-matrix fit.
    scaler = StandardScaler(copy=False)
    for start in range(0, len(x), _BASELINE_BATCH_ROWS):
        check_budget()
        scaler.partial_fit(x[start : start + _BASELINE_BATCH_ROWS])
    for start in range(0, len(x), _BASELINE_BATCH_ROWS):
        check_budget()
        scaler.transform(x[start : start + _BASELINE_BATCH_ROWS])
    valid = aggregate(validation, context_sizes, summaries, check_budget=check_budget)
    best: LinearModel | None = None
    best_score = -1.0
    best_c = 0.0
    history: list[JsonValue] = []
    for regularization in regularization_candidates:
        check_budget()
        logger.info("Fitting baseline C=%s on %s rows and %s aggregates", regularization, *x.shape)
        fitted = LogisticRegression(
            C=regularization,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=2000,
            random_state=seed,
        )
        with threadpool_limits(limits=threads):
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                try:
                    fitted.fit(x, y)
                except ConvergenceWarning as exc:
                    raise ValueError(f"baseline did not converge for C={regularization}") from exc
            model = LinearModel(
                np.asarray(fitted.coef_, dtype=np.float64),
                np.asarray(fitted.intercept_, dtype=np.float64),
                np.asarray(scaler.mean_, dtype=np.float64),
                np.asarray(scaler.scale_, dtype=np.float64),
                context_sizes,
                summaries,
            )
            probabilities = model.predict_aggregates(valid)
            for start in range(0, len(valid), _BASELINE_BATCH_ROWS):
                check_budget()
                stop = start + _BASELINE_BATCH_ROWS
                reference = scaler.transform(valid[start:stop].astype(np.float64), copy=False)
                expected = fitted.predict_proba(reference)
                if not np.allclose(expected, probabilities[start:stop], atol=1e-10, rtol=1e-10):
                    raise ValueError("restored baseline probabilities differ from scikit-learn")
            check_budget()
            measurements = score_checkpoint(scorer, probabilities)
        score = measurements.validation_segment_macro_f1
        entry: dict[str, JsonValue] = {
            "regularization": regularization,
            **measurements.model_dump(),
        }
        history.append(entry)
        if on_history is not None:
            on_history(entry.copy())
        logger.info("baseline C=%s validation_segment_macro_f1=%.4f", regularization, score)
        if score > best_score:
            best, best_score, best_c = model, score, regularization
    assert best is not None
    return best, history, best_c
