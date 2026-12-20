"""Window summaries for the logistic baseline, with the arithmetic of each saved codec."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Self, cast

import numpy as np
from numpy.typing import NDArray

from regimex.contracts import MAX_STEPS
from regimex.features import FEATURE_NAMES, DoubleArray, FloatArray, IntArray
from regimex.model_registry import SummaryMode
from regimex.prediction_inputs import PreparedPredictionInputs, require_prepared_inputs

AccumulationDtype = type[np.float32] | type[np.float64]
# Limit temporary storage for reducing windows. Observation masks cover one instrument at a time.
_WINDOW_BATCH_ELEMENTS = 65_536
_BUDGET_CHECK_INTERVAL = 128
# Below the default short context, the extra scans cost more than the shifts they save.
_MIN_INDEXED_WINDOW = 32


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


def _overlaps(
    length: int, size: int, start: int, stop: int, check_budget: Callable[[], None] | None
) -> Iterator[tuple[slice, slice]]:
    left, right = size // 2, (size + 1) // 2
    # A shift contributes one contiguous slice to all centers it overlaps.
    for offset in range(max(-left, 1 - stop), min(right, length - start)):
        if check_budget is not None and offset % _BUDGET_CHECK_INTERVAL == 0:
            check_budget()
        lo, hi = max(start, -offset), min(stop, length - offset)
        yield slice(lo - start, hi - start), slice(lo + offset, hi + offset)


def _deviation(
    values: FloatArray,
    size: int,
    start: int,
    mean: NDArray[np.float32 | np.float64],
    counts: IntArray,
    known: NDArray[np.bool_] | None,
    check_budget: Callable[[], None] | None,
) -> FloatArray:
    # Accumulate squared residuals in time order. Reconstructing the variance
    # from two raw moments can change the rounded value, especially on flat runs.
    variance = np.zeros_like(mean)
    scratch = np.empty_like(mean)
    for dest, src in _overlaps(len(values), size, start, start + len(mean), check_budget):
        diff = scratch[dest]
        np.subtract(values[src], mean[dest], out=diff)
        np.square(diff, out=diff)
        if known is not None:
            diff *= known[src]
        variance[dest] += diff
    variance /= counts
    np.sqrt(variance, out=variance)
    return variance.astype(np.float32, copy=False)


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
        for dest, src in _overlaps(length, size, start, stop, check_budget):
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
        rows[:, 1] = _deviation(values, size, start, mean, counts, known, check_budget)


def _sliding_extrema(values: FloatArray, size: int, op: np.ufunc) -> FloatArray:
    """Reduce a block suffix and the next prefix for each centered window."""
    n, width = values.shape
    # Repeat the endpoints so the edge windows have the same extrema after padding.
    # Rounding n + size - 1 up to a block boundary allows two contiguous scans.
    blocks = (n + 2 * size - 2) // size
    padded = np.empty((blocks * size, width), dtype=np.float32)
    left = size // 2
    padded[:left] = values[0]
    padded[left : left + n] = values
    padded[left + n :] = values[-1]
    groups = padded.reshape(blocks, size, width)
    prefix = op.accumulate(groups, axis=1).reshape(padded.shape)
    backwards = groups[:, ::-1]
    op.accumulate(backwards, axis=1, out=backwards)
    # At a block boundary both operands cover the same whole window.
    return cast(FloatArray, op(padded[:n], prefix[size - 1 : size - 1 + n]))


@dataclass(frozen=True, slots=True)
class _WindowIndex:
    values: FloatArray
    varying: NDArray[np.bool_]
    constants: FloatArray
    prefix: DoubleArray

    @classmethod
    def build(cls, values: FloatArray) -> Self | None:
        # Backwards reductions may pick a different zero when extrema tie.
        bits = values.view(np.uint32)
        if np.any(bits == 0x80000000):
            return None
        varying = np.any(bits != bits[:1], axis=0)
        if not varying.any():
            return None
        data = np.ascontiguousarray(values[:, varying]) if not varying.all() else values
        # In units of the smallest exponent, each term needs at most 24 bits
        # plus the channel's exponent span. Only take prefix differences when
        # every partial sum, including a full window, fits exactly in binary64.
        _, exponent = np.frexp(data)
        nonzero = data != 0
        limits = np.iinfo(exponent.dtype)
        low = exponent.min(axis=0, where=nonzero, initial=limits.max)
        span = exponent.max(axis=0, where=nonzero, initial=limits.min) - low
        if 24 + int(span.max()) + (len(data) - 1).bit_length() > 53:
            return None
        prefix = np.empty((len(data) + 1, data.shape[1]), dtype=np.float64)
        prefix[0] = 0
        np.cumsum(data, axis=0, dtype=np.float64, out=prefix[1:])
        return cls(data, varying, values[0, ~varying], prefix)

    def fill(
        self,
        size: int,
        centers: IntArray,
        output: FloatArray | DoubleArray,
        check_budget: Callable[[], None] | None,
    ) -> None:
        if check_budget is not None:
            check_budget()
        n, width = self.values.shape
        steps = np.arange(n, dtype=np.int64)
        begin = np.maximum(0, steps - size // 2)
        end = np.minimum(n, steps + (size + 1) // 2)
        counts = (end - begin)[:, None]
        mean = (self.prefix[end] - self.prefix[begin]) / counts
        summaries = np.empty((n, 4, width), dtype=np.float32)
        summaries[:, 0] = mean
        summaries[:, 1] = _deviation(self.values, size, 0, mean, counts, None, check_budget)
        summaries[:, 2] = _sliding_extrema(self.values, size, np.minimum)
        summaries[:, 3] = _sliding_extrema(self.values, size, np.maximum)
        rows = output.reshape(len(centers), 4, -1)
        if self.constants.size:
            rows[:, :, ~self.varying] = self.constants
            rows[:, 1, ~self.varying] = 0
        rows[:, :, self.varying] = summaries[centers]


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
    # Avoid indexing a full series for a short training slice. Scattered labels
    # otherwise require gathering windows, so the index pays off sooner there.
    indexed_sizes: tuple[int, ...] = ()
    length = len(values)
    index = None
    if (
        not summaries.observed_only
        and accumulation_dtype == np.float64
        and values.flags.c_contiguous
        and 1 < values.shape[1] <= len(FEATURE_NAMES)
        and 2 * _MIN_INDEXED_WINDOW <= length <= MAX_STEPS
        and length <= len(centers) * (2 if consecutive else 4)
    ):
        # When over half the windows contain the whole instrument, share its summary.
        indexed_sizes = tuple(
            size for size in context_sizes if _MIN_INDEXED_WINDOW <= size <= length + length // 2
        )
        if indexed_sizes:
            index = _WindowIndex.build(values)
    # Even a window centered on the first or last step covers the full sequence at this size.
    whole_sequence_size = 2 * len(values) - 1
    whole = None
    if summaries.whole_sequence or any(size >= whole_sequence_size for size in context_sizes):
        if check_budget is not None:
            check_budget()
        whole = _statistics(values, summaries.observed_only, accumulation_dtype)
        if summaries.whole_sequence:
            output[:, -width:] = whole
    for column, size in enumerate(context_sizes):
        columns = slice(column * width, (column + 1) * width)
        if whole is not None and size >= whole_sequence_size:
            if check_budget is not None:
                check_budget()
            output[:, columns] = whole
            continue
        if index is not None and size in indexed_sizes:
            index.fill(size, centers, output[:, columns], check_budget)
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


def training_aggregates(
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
