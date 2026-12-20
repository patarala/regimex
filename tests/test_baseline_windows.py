"""Reductions and rounding in baseline training and inference."""

import pytest

np = pytest.importorskip("numpy")

from regimex.baseline_windows import (
    AccumulationDtype,
    _fill_sequence_aggregates,
    _statistics,
    _WindowIndex,
)
from regimex.features import FloatArray
from regimex.model_registry import SummaryMode


@pytest.mark.parametrize("observed_only", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_summaries_match_individual_windows(
    observed_only: bool, dtype: AccumulationDtype
) -> None:
    mode = SummaryMode.LOCAL_OBSERVED if observed_only else SummaryMode.LOCAL
    rng = np.random.default_rng(129)
    values = rng.standard_normal((129, 8), dtype=np.float32)
    values[:, 4:] = rng.random((129, 4)) < 0.3
    values[16:48, 2] = np.copysign(np.float32(0), values[16:48, 2])
    values[32:96, 4] = 1  # Some windows have no observations for the first channel.
    sizes = (8, 31, 256, 257)
    expected = np.array(
        [
            np.concatenate(
                [
                    _statistics(
                        values[max(0, step - size // 2) : step + (size + 1) // 2],
                        observed_only,
                        dtype,
                    )
                    for size in sizes
                ]
            )
            for step in range(len(values))
        ]
    )
    # Inference scores every step. Fitting can select nonconsecutive training targets.
    for steps, storage in (
        (range(len(values)), np.float32),
        (np.arange(9, len(values) - 7), np.float64),
        (np.flatnonzero(rng.random(len(values)) < 0.65), np.float64),
        (np.array([20, 20, 22]), np.float64),
    ):
        result = np.empty((len(steps), expected.shape[1]), dtype=storage)
        _fill_sequence_aggregates(values, sizes, mode, steps, result, dtype, None)
        np.testing.assert_array_equal(result, expected[steps])
        np.testing.assert_array_equal(np.signbit(result), np.signbit(expected[steps]))


def test_wide_contexts_share_the_full_instrument_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    from regimex import baseline_windows

    values = np.random.default_rng(42).standard_normal((65, 8), dtype=np.float32)
    sizes = (126, 128)
    full = _statistics(values, False, np.float64)
    prefix = _statistics(values[:-1], False, np.float64)
    suffix = _statistics(values[1:], False, np.float64)
    full_reductions = 0

    def count(block: FloatArray, observed_only: bool, dtype: AccumulationDtype) -> FloatArray:
        nonlocal full_reductions
        full_reductions += int(block.shape == values.shape)
        return _statistics(block, observed_only, dtype)

    monkeypatch.setattr(baseline_windows, "_statistics", count)
    summaries = np.empty((len(values), 2 * len(full)), dtype=np.float64)
    _fill_sequence_aggregates(
        values, sizes, SummaryMode.LOCAL, range(len(values)), summaries, np.float64, None
    )
    narrow, wide = np.split(summaries, 2, axis=1)
    np.testing.assert_array_equal(wide[0], prefix)
    np.testing.assert_array_equal(wide[-1], full)
    np.testing.assert_array_equal(narrow[1], prefix)
    np.testing.assert_array_equal(narrow[-1], suffix)
    np.testing.assert_array_equal(narrow[2:-1], np.broadcast_to(full, narrow[2:-1].shape))
    assert full_reductions == 1


def test_masked_extrema_match_the_window_reduction_at_signed_zero() -> None:
    values = np.zeros((7, 6), dtype=np.float32)
    values[4, 3] = 1  # Ignore the first numeric value in the window centered on step 5.
    values[6, 0] = -0.0
    centers = range(1, len(values))
    result = np.empty((len(centers), 24), dtype=np.float32)
    _fill_sequence_aggregates(
        values, (3,), SummaryMode.LOCAL_OBSERVED, centers, result, np.float32, None
    )
    expected = _statistics(values[4:7], True, np.float32)
    np.testing.assert_array_equal(np.signbit(result[centers.index(5)]), np.signbit(expected))


def test_wide_window_can_be_interrupted_before_its_first_output_batch() -> None:
    values = np.zeros((512, 8), dtype=np.float32)
    output = np.full((len(values), 32), np.nan, dtype=np.float32)
    checks = 0

    def check_budget() -> None:
        nonlocal checks
        checks += 1
        if checks == 4:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        _fill_sequence_aggregates(
            values,
            (511,),
            SummaryMode.LOCAL_OBSERVED,
            range(len(values)),
            output,
            np.float64,
            check_budget,
        )
    assert np.isnan(output).all()


@pytest.mark.parametrize("length", [64, 97, 256, 511])
@pytest.mark.parametrize("constant_columns", [0, 3, 7])
def test_indexed_summaries_keep_the_original_reduction_bits(
    length: int, constant_columns: int
) -> None:
    rng = np.random.default_rng(length)
    values = rng.integers(-19, 20, (length, 8)).astype(np.float32)
    # Include near-constant prices where differences of raw moments lose precision.
    values[:, 0] = 8192 + values[:, 0] / 1024
    values[:, 8 - constant_columns :] = np.float32(-0.2)
    assert _WindowIndex.build(values) is not None
    sizes = (32, 33, length - 1, length, length + length // 2)
    expected = np.stack(
        [
            np.concatenate(
                [
                    _statistics(
                        values[max(0, i - width // 2) : i + (width + 1) // 2], False, np.float64
                    )
                    for width in sizes
                ]
            )
            for i in range(length)
        ]
    )
    for centers in (range(length), np.arange(0, length, 3), np.arange(7, length - 1)):
        out = np.empty((len(centers), expected.shape[1]), dtype=np.float64)
        _fill_sequence_aggregates(values, sizes, SummaryMode.LOCAL, centers, out, np.float64, None)
        np.testing.assert_array_equal(
            out.view(np.uint64), expected[centers].astype(np.float64).view(np.uint64)
        )


def test_prefix_sums_require_exact_partial_sums_in_each_channel() -> None:
    # 2**9 rows leave 20 exponent steps in the 53-bit binary64 significand.
    values = np.ones((512, 3), dtype=np.float32)
    values[0, :2] = 2.0**20
    values[:, 1] *= np.float32(2**-120)
    assert _WindowIndex.build(values) is not None
    values[0, 0] *= 2
    assert _WindowIndex.build(values) is None
    values[0, 0] = -0.0
    assert _WindowIndex.build(values) is None


def test_inexact_prefix_difference_and_reversed_zero_ties_use_time_order() -> None:
    values = np.ones((128, 3), dtype=np.float32)
    values[0, 0] = np.float32(2.0**80)
    values[:, 1] = 0
    values[46, 1] = -0.0
    out = np.empty((128, 12), dtype=np.float32)
    _fill_sequence_aggregates(values, (32,), SummaryMode.LOCAL, range(128), out, np.float64, None)
    # The huge first sample cannot influence a later mean of ones.
    assert out[31, 0] == 1
    expected = _statistics(values[15:47], False, np.float64)
    np.testing.assert_array_equal(out[31].view(np.uint32), expected.view(np.uint32))
