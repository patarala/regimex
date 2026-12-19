"""Cross-check reduced evaluation operations against independent definitions."""

from itertools import combinations, product

import pytest

from regimex.directions import Direction, DirectionSpan
from regimex.mixed_scores import interval_macro_f1
from regimex.paired_scores import _Experiment, _packed_pairs, _unpack_scores

pytest.importorskip("numpy")

import numpy as np

from regimex import evaluation, interval_errors
from regimex.boundary_statistics import lag_summary


def test_compressed_lag_quantiles_match_the_expanded_numpy_population() -> None:
    rng = np.random.default_rng(42)
    for length in (*range(1, 45), 99, 100, 101, 1024, 4096):
        for bound in (0, 3, 4094):
            lags = rng.integers(-bound, bound + 1, size=length)
            absolute = np.abs(lags)
            assert lag_summary(lags.tolist()) == {
                "count": length,
                "minimum_steps": int(lags.min()),
                "maximum_steps": int(lags.max()),
                "mean_steps": float(lags.mean()),
                "mean_absolute_steps": float(absolute.mean()),
                "median_steps": float(np.median(lags)),
                "p90_absolute_steps": float(np.quantile(absolute, 0.9)),
                "early_count": int((lags < 0).sum()),
                "on_time_count": int((lags == 0).sum()),
                "late_count": int((lags > 0).sum()),
            }


def test_ordered_lag_assignment_retains_the_latest_partners_on_ties() -> None:
    grid = range(7)
    for large_size in range(2, 6):
        for longer in combinations(grid, large_size):
            for small_size in range(1, large_size):
                for shorter in combinations(grid, small_size):

                    def cost(
                        path: tuple[int, ...], source: tuple[int, ...] = shorter
                    ) -> tuple[int, tuple[int, ...]]:
                        distance = sum(abs(a - b) for a, b in zip(source, path, strict=True))
                        return distance, tuple(-b for b in reversed(path))

                    path = min(combinations(longer, small_size), key=cost)
                    expected = [b - a for a, b in zip(shorter, path, strict=True)]
                    assert evaluation._aligned_lags(list(shorter), list(longer)) == expected
                    assert evaluation._aligned_lags(list(longer), list(shorter)) == [
                        -d for d in expected
                    ]


@pytest.mark.parametrize("scale", [1, 2**80])
def test_packed_draws_do_not_carry_between_classes_or_models(scale: int) -> None:
    def experiment(index: int, offset: int) -> _Experiment:
        return _Experiment(
            experiment_id=f"run-{index}",
            reference_grid_sha256="1" * 64,
            segment_counts=(
                (scale * index, 0, index),
                (scale - 1 + offset, (scale + offset) * index, 0),
                (0, 0, 0),
            ),
        )

    left = [experiment(i, 0) for i in range(3)]
    right = [experiment(i, 1) for i in range(3)]
    packed, bits = _packed_pairs(left, right)
    for sample in product(range(3), repeat=3):
        actual = _unpack_scores(sum(packed[i] for i in sample), bits)
        expected = []
        for model in (left, right):
            pooled = [
                [sum(model[i].segment_counts[d][k] for i in sample) for k in range(3)]
                for d in range(3)
            ]
            expected.append(interval_macro_f1(pooled))
        assert list(actual) == expected


def test_distinct_maximum_and_abstention_are_counted_separately() -> None:
    scores = np.asarray(list(product(range(3), repeat=3))[1:], dtype=np.float64)
    scores /= scores.sum(axis=1, keepdims=True)
    classes = list(Direction)
    for decoded_index in (-1, 0, 1, 2):
        result = interval_errors.sideways_evidence(
            scores, np.full(len(scores), decoded_index, dtype=np.int64)
        )
        leaders = [np.flatnonzero(row == max(row)) for row in scores]
        assert result.raw_leaders == {
            **{
                name.value: sum(len(v) == 1 and v[0] == k for v in leaders)
                for k, name in enumerate(classes)
            },
            "tied": sum(len(v) > 1 for v in leaders),
        }
        assert result.retained_sideways_steps == (
            result.raw_leaders["sideways"] if decoded_index == 0 else 0
        )


def test_aligned_intervals_and_constantly_unavailable_predictions() -> None:
    tiers = (None, *Direction)
    grid = (0, 1, 9, 15, 23)

    def spans(labels: tuple[Direction | None, ...]) -> tuple[DirectionSpan, ...]:
        endpoints = grid if len(labels) > 1 else (grid[0], grid[-1])
        return tuple(
            DirectionSpan(
                instrument_id="A/Q",
                start=endpoints[i],
                stop=endpoints[i + 1],
                direction=d,
                status="observed" if d is not None else "insufficient_data",
            )
            for i, d in enumerate(labels)
        )

    ref = spans(tiers)
    for predicted in product(tiers, repeat=len(tiers)):
        overlap = np.zeros(3)
        strict = np.zeros((3, 3), dtype=np.int64)
        counts = evaluation._segment_counts(
            ref, spans(predicted), overlap=overlap, strict_counts=strict
        )
        hits = [
            sum(a == d and b == d for a, b in zip(tiers, predicted, strict=True)) for d in Direction
        ]
        expected = [
            [h, predicted.count(d) - h, tiers.count(d) - h]
            for d, h in zip(Direction, hits, strict=True)
        ]
        np.testing.assert_array_equal(counts, expected)
        np.testing.assert_array_equal(strict, expected)
        np.testing.assert_array_equal(overlap, hits)
        actual = spans(predicted)
        for fixed, changing in ((spans((None,)), actual), (actual, spans((None,)))):
            table, typed, lags = evaluation._interval_diagnostics(fixed, changing)
            expected_table = evaluation._point_table(
                evaluation.dense_labels(fixed, grid[-1]),
                evaluation.dense_labels(changing, grid[-1]),
            )
            np.testing.assert_array_equal(table, expected_table)
            assert not typed[0] and not lags


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64", "uint64"])
def test_score_validation_agrees_with_wide_row_reduction(dtype: str) -> None:
    all_rows = ((0, 0, 1), (0, 0, 2), (0.25, 0.25, 0.5), (0.25, 0.25, 0.500001), (1e-8, 1e-8, 1))
    for row in all_rows:
        values = np.asarray([row, row, row], dtype=dtype).T[::-1].T
        valid = (values <= 1).all() and np.allclose(
            values.sum(axis=1, dtype=np.float64), 1, rtol=0, atol=1e-6
        )
        if valid:
            evaluation.probabilities_valid(values, 3)
        else:
            with pytest.raises(ValueError, match="invalid class scores"):
                evaluation.probabilities_valid(values, 3)
