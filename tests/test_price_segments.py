"""Shared price features for adaptive, segment and routed models."""

import pytest

from regimex.directions import AnalysisConfig
from regimex.exports import ExportObservation

np = pytest.importorskip("numpy")


def test_line_errors_keep_counts_and_original_prefix_moments() -> None:
    from regimex.backends.price_segments import PriceBlock, line_residuals, profile_blocks
    from regimex.price_fits import line_residuals_in_place

    values = np.array([np.nan, 2.0, 3.0, np.nan, 9.0, 0.0, -0.5])
    block = PriceBlock(0, values, np.diff(values))
    ((_, _, prefix, _),) = profile_blocks([block], AnalysisConfig())
    prefix.flags.writeable = False
    starts = np.array([[0, 1, 2], [4, 5, 6]])
    stops = np.array([[1], [7]])
    counts, x, y, xx, xy, yy = sums = np.moveaxis(prefix[stops] - prefix[starts], -1, 0)
    original = counts.copy()
    n = np.maximum(1, counts)
    spread = np.maximum(1e-12, xx - x * x / n)
    expected = np.maximum(0, yy - y * y / n - (xy - x * y / n) ** 2 / spread)
    np.testing.assert_array_equal(line_residuals_in_place(*sums), expected)
    np.testing.assert_array_equal(counts, original)
    np.testing.assert_array_equal(line_residuals(prefix, starts, stops), expected)
    assert float(line_residuals(prefix, 4, 7)) == expected[1, 0]


def test_return_quantiles_preserve_numpy_interpolation_and_chronological_order() -> None:
    from regimex.backends.price_segments import magnitude_quantiles
    from regimex.contracts import MAX_STEPS

    levels = (0.0, 0.25, 0.5, 0.9, 0.99, 1.0)
    rng = np.random.default_rng(42)
    for count in (*range(1, 101), 127, 512, MAX_STEPS):
        values = np.exp(rng.uniform(-500, 7, count))
        values[::4] = 0.0
        original = values.copy()
        expected = np.quantile(values, levels)
        np.testing.assert_array_equal(magnitude_quantiles(values, levels), expected)
        np.testing.assert_array_equal(values, original)


def _series(prints: set[int], *, counts: bool) -> tuple[ExportObservation, ...]:
    from test_segmentation import experiment

    grid = experiment([100.0] * 16 + [100.6] * 16 + [101.2] * 16, [None] * 48)
    return tuple(
        ExportObservation.model_validate(
            {
                **row.model_dump(),
                "price_state": "observed" if row.step in prints else "carried",
                "trade_count": int(row.step in prints) if counts else None,
                "bid_state": "unknown",
                "ask_state": "unknown",
            }
        )
        for row in grid.observations
    )


@pytest.mark.parametrize(
    "name,old_version",
    [("greedy", "adaptive-segments/1.1"), ("multiscale", "adaptive-multiscale/1.2")],
)
@pytest.mark.parametrize("counts", [False, True])
def test_forest_does_not_count_carried_prices_as_trend_support(
    name: str, old_version: str, counts: bool
) -> None:
    from regimex.backends.adaptive import current_forest_features, forest_feature_set

    config = AnalysisConfig()
    sparse = _series({0, 16, 32}, counts=counts)
    enough = _series({0, 16, 32, 47}, counts=counts)
    prior = forest_feature_set(name, old_version).extract
    current = current_forest_features(name).extract
    np.testing.assert_array_equal(prior(sparse, config), prior(enough, config))
    np.testing.assert_array_equal(current(enough, config), prior(enough, config))
    assert current(enough, config)[0, 0] > 0
    neutral = current(sparse, config).reshape(len(sparse), -1, 10)
    np.testing.assert_array_equal(neutral[:, :, :5], 0)
    np.testing.assert_array_equal(neutral[:, :, 5], np.log1p(len(sparse)))


def test_shared_routed_inputs_do_not_lose_prices_when_segment_support_is_sparse() -> None:
    from regimex.backends.price_segments import observed_prices
    from regimex.backends.segment_moe_features import (
        SegmentFeatureVersion,
        segment_features,
        segment_features_from_blocks,
    )

    config = AnalysisConfig()
    rows = _series({0, 16, 32}, counts=False)
    blocks = tuple(observed_prices(rows, config))
    original = blocks[0].prices.copy()
    old = segment_features(rows, config, version=SegmentFeatureVersion.STABLE_LOG_RATIOS)
    assert old[1].any() and old[2].any()
    spans, context, evidence = segment_features_from_blocks(blocks, config)
    np.testing.assert_array_equal(spans, [[0, 48]])
    np.testing.assert_array_equal(context, 0)
    np.testing.assert_array_equal(evidence, 0)
    np.testing.assert_array_equal(blocks[0].prices, original)
    supported = segment_features(rows, AnalysisConfig(minimum_observations=3))
    assert supported[1].any() and supported[2].any()
