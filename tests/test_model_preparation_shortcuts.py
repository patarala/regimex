from itertools import pairwise

import pytest

np = pytest.importorskip("numpy")


def test_market_features_preserve_masked_fields_and_extreme_quotes() -> None:
    from regimex.contracts import Observation
    from regimex.features import NUMERIC_NAMES, compute_features

    tiny = float(np.nextafter(0.0, 1.0))
    huge = float(np.finfo(np.float64).max)
    quotes = [(tiny, 2 * tiny), (huge / 2, huge), (2.0, 2.0), (None, 2.0)]
    rows = tuple(
        Observation(
            instrument_id="A/B",
            step=i,
            last_price=(4.0, 6.0, huge, None)[i],
            trade_count=None,
            trade_volume=None,
            buy_order_count=(1, 0, None, 1)[i],
            sell_order_count=(1, 0, 10, 0)[i],
            buy_order_volume=(huge, 0.0, None, 4.0)[i],
            sell_order_volume=(huge / 2, 0.0, 10.0, 0.0)[i],
            best_bid=bid,
            best_ask=ask,
        )
        for i, (bid, ask) in enumerate(quotes)
    )
    result = compute_features(rows)
    np.testing.assert_array_equal(result[:, 8], [0.0, 0.0, np.nan, 1.0])
    np.testing.assert_array_equal(result[:, 9], np.array([1 / 3, 0, np.nan, 1], np.float32))
    np.testing.assert_array_equal(result[:, 10], np.array([2 / 3, 2 / 3, 0, np.nan], np.float32))
    width = len(NUMERIC_NAMES)
    np.testing.assert_array_equal(result[:, width:], np.isnan(result[:, :width]))


@pytest.mark.parametrize("scale", [0.0, 1.0, 2.0**100])
def test_preprocessing_middle_pair_matches_widened_reference(scale: float) -> None:
    from regimex.features import NUMERIC_NAMES, Preprocessor

    width = len(NUMERIC_NAMES)
    features = np.zeros((8, 2 * width), np.float32)
    features[:, 0] = np.array([0, 4, -1, 3, np.nan, 1, -2, np.nan]) * scale
    features[:, 1] = np.nan
    features[[0, 4], 1] = np.finfo(np.float32).max
    features[:, 2] = np.nan
    features[:, 3:5] = -0.0
    features[0, 3] = np.nan
    state = Preprocessor.fit(features)
    for i in range(width):
        finite = features[np.isfinite(features[:, i]), i].astype(np.float64)
        expected = np.float32(np.median(finite)) if len(finite) else 0
        assert state.fill[i] == expected
        assert np.signbit(state.fill[i]) == np.signbit(expected)


def test_window_counts_and_mad_at_exact_thresholds() -> None:
    from regimex.backends.price_segments import block_noise

    for changes in ([0, 0, 0, 7, -2], [0, 0, 2, 7], [np.nan, 0, 0, 4], [np.nan]):
        finite = np.asarray(changes)
        finite = finite[np.isfinite(finite)]
        expected = (
            max(0.25, 1.4826 * float(np.median(np.abs(finite - np.median(finite)))))
            if len(finite)
            else 0.25
        )
        assert block_noise(np.asarray(changes), 0.25) == expected


def test_constant_forest_reads_no_feature_and_keeps_each_prefix() -> None:
    from regimex.backends.adaptive_forest import FEATURE_NAMES, DirectionContextModel

    offsets = np.arange(4, dtype=np.int64)
    votes = np.array([[0.5, 0.5, 0], [1, 0, 0], [0, 0.25, 0.75], [0.3, 0.4, 0.3]])
    model = DirectionContextModel(
        offsets,
        np.repeat((offsets - 1)[:, None], 2, axis=1),
        np.full(4, -2),
        np.full(4, -2.0),
        votes,
    )
    x = np.arange(7 * len(FEATURE_NAMES)).reshape(7, -1)
    for count, result in zip((1, 3, 4), model.predict_prefixes(x, (1, 3, 4)), strict=True):
        expected = np.broadcast_to(
            np.add.accumulate(votes[:count], axis=0)[-1] / count, result.shape
        )
        np.testing.assert_array_equal(result, expected)
        result[:] = -1  # Prefix results are independent writable arrays.


@pytest.mark.parametrize(
    ("count", "minimum", "zero_utility"),
    [(11, 2, True), (1, 1, False), (15, 8, False), (511, 256, False)],
)
def test_routed_single_leaves_match_fitted_trees(
    count: int, minimum: int, zero_utility: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("sklearn")
    from sklearn.ensemble import ExtraTreesRegressor  # type: ignore[import-untyped]

    from regimex.backends.routed_forest import FEATURE_COUNT, UtilityForest
    from regimex.model_registry import RoutedExpertsParameters

    rng = np.random.default_rng(8151)
    x = rng.normal(size=(count, FEATURE_COUNT))
    y = np.zeros((count, 5)) if zero_utility else rng.uniform(-1, 1, size=(count, 5))
    y[:, 3] = y[:, 2]
    weights = 1.0 / rng.integers(1, 11, size=count)
    params = RoutedExpertsParameters(trees=4, min_samples_leaf=minimum)
    expected = ExtraTreesRegressor(
        n_estimators=params.trees,
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        random_state=11,
    ).fit(x, y, sample_weight=weights)

    def unexpected_fit(*args: object, **kwargs: object) -> None:
        pytest.fail("A single-leaf router does not need a tree search")

    monkeypatch.setattr(ExtraTreesRegressor, "fit", unexpected_fit)
    forest = UtilityForest.fit(x, y, weights, params, 11)
    forest.validate(params)
    for i, estimator in enumerate(expected.estimators_):
        tree = estimator.tree_
        assert tree.node_count == 1
        assert (forest.left[i], forest.right[i], forest.feature[i], forest.threshold[i]) == (
            tree.children_left[0],
            tree.children_right[0],
            tree.feature[0],
            tree.threshold[0],
        )
        np.testing.assert_array_equal(forest.value[i], tree.value[0, :, 0])


def test_routed_minimum_split_population_still_uses_features() -> None:
    pytest.importorskip("sklearn")
    from regimex.backends.routed_forest import FEATURE_COUNT, UtilityForest
    from regimex.model_registry import RoutedExpertsParameters

    params = RoutedExpertsParameters(trees=3, min_samples_leaf=8)
    group = np.repeat([0, 1], 8)
    x = np.repeat(group[:, None], FEATURE_COUNT, axis=1).astype(np.float64)
    y = np.eye(5)[group]
    forest = UtilityForest.fit(x, y, np.ones(16), params, 73)
    assert forest.constant_weight() is None
    assert forest.weight(x[0]) == 0.0
    assert forest.weight(x[-1]) == 0.25
    with pytest.raises(ValueError, match="features"):
        UtilityForest.fit(None, y, np.ones(16), params, 73)


def test_root_only_router_rejects_wrapping_tree_offsets() -> None:
    from dataclasses import replace

    from regimex.backends.routed_forest import UtilityForest
    from regimex.model_registry import RoutedExpertsParameters

    model = UtilityForest(
        np.arange(5),
        np.full(4, -1),
        np.full(4, -1),
        np.full(4, -2),
        np.full(4, -2.0),
        np.zeros((4, 5)),
    )
    corrupted = replace(model, offsets=np.array([0, 2**62, -(2**63), -(2**62), 4], np.int64))
    with pytest.raises(ValueError, match="Invalid utility forest arrays"):
        corrupted.validate(RoutedExpertsParameters(trees=4))


def test_weighted_neighborhoods_match_independent_runs_at_gaps() -> None:
    pytest.importorskip("torch")
    from regimex.temporal import _boundary_weights, _interval_weights

    rng = np.random.default_rng(2027)
    for n in (1, 15, 64, 193):
        labels = rng.integers(-1, 3, 2 * n, dtype=np.int64)
        labels[0] = 2
        expected = np.ones(2 * n, dtype=np.float32)
        runs = expected.copy()
        for start in (0, n):
            sequence = labels[start : start + n]
            boundaries = np.r_[0, np.flatnonzero(sequence[:-1] != sequence[1:]) + 1, n]
            for a, b in pairwise(boundaries):
                runs[start + a : start + b] = (n / (b - a)) ** 0.37
            for i in range(1, n):
                if min(sequence[i - 1], sequence[i]) < 0 or sequence[i] == sequence[i - 1]:
                    continue
                for j in range(max(0, i - 4), min(n, i + 4)):
                    if np.all(sequence[min(j, i - 1) : max(i, j) + 1] >= 0):
                        expected[start + j] = 2
        offsets = np.array([0, n, 2 * n], dtype=np.int64)
        runs /= runs[labels >= 0].mean()
        np.testing.assert_array_equal(_interval_weights(labels, offsets, 0.37), runs)
        np.testing.assert_array_equal(_boundary_weights(labels, offsets), expected)


def test_segment_inference_fills_long_spans_without_an_expanded_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    import torch

    from regimex.backends.segment_moe import SegmentTable
    from regimex.contracts import MAX_STEPS

    count = 16
    endpoints = np.arange(count + 1) * (MAX_STEPS // 4)
    table = SegmentTable(
        np.column_stack((endpoints[:-1], endpoints[1:])),
        torch.zeros((count, 9, 4)),
        torch.zeros((count, 28)),
        int(endpoints[-1]),
    )

    class Scores(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.probability = torch.nn.Parameter(torch.tensor([0.25, 0.25, 0.5]))

        def forward(self, contexts: object, block: object) -> object:
            return self.probability.expand(count, 3)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("A long instrument span should fill its destination slice directly.")

    monkeypatch.setattr(np, "repeat", unexpected)
    result = table.predict(Scores(), count)
    np.testing.assert_array_equal(result, np.broadcast_to([0.25, 0.25, 0.5], result.shape))
