import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")


def test_block_return_lags_measure_steps_on_the_bundle_feature_grid() -> None:
    from regimex.backends.segment_moe_features import SegmentFeatureVersion, _block_evidence
    from regimex.backends.segment_moe_layout import RETURN_LAGS

    prices = np.repeat([0.0, np.log(2.0)], 24)
    prices[23] = np.nan
    observed = prices[np.isfinite(prices)]
    current = _block_evidence(prices, SegmentFeatureVersion.ORIGINAL_STEPS)
    original = _block_evidence(prices, SegmentFeatureVersion.OBSERVED_PRICES)
    for i, lag in enumerate(RETURN_LAGS):
        returns = prices[lag:] - prices[:-lag]
        packed_returns = observed[lag:] - observed[:-lag]
        assert current[i * 7] == pytest.approx(np.log1p(1000 * np.sqrt(np.nanmean(returns**2))))
        assert original[i * 7] == pytest.approx(
            np.log1p(1000 * np.sqrt(np.mean(packed_returns**2)))
        )
    assert current[0] == 0 < original[0]
    np.testing.assert_array_equal(
        _block_evidence(observed, SegmentFeatureVersion.ORIGINAL_STEPS),
        _block_evidence(observed, SegmentFeatureVersion.OBSERVED_PRICES),
    )


@pytest.mark.parametrize("penalize_shift", [True, False])
def test_slope_survives_an_intercept_change_and_missing_observations(
    penalize_shift: bool,
) -> None:
    from regimex.backends.price_segments import piece_evidence

    values = np.linspace(0, 0.03, 65)
    values[29:] += 0.4
    values[[4, 11, 48]] = np.nan
    movement, fit, simple_movement, simple_fit = piece_evidence(
        values, penalize_shift=penalize_shift
    )
    assert movement == pytest.approx(3.0)
    assert fit == pytest.approx(1.0)
    assert simple_movement > 3 and simple_fit < fit
    assert piece_evidence(np.array([np.nan, 0.0]), penalize_shift=penalize_shift) == (0, 0, 0, 0)


def test_weak_evidence_for_a_shift_does_not_reverse_the_slope_in_new_bundles() -> None:
    from regimex.backends.price_segments import PriceBlock
    from regimex.backends.segment_moe_features import (
        SegmentFeatureVersion,
        segment_features_from_blocks,
    )
    from regimex.backends.segment_moe_layout import NEIGHBOR_RADIUS
    from regimex.directions import AnalysisConfig

    prices = np.array([4, 0, 5, 1, 7, 6]) * 0.001
    blocks = (PriceBlock(0, prices, np.diff(prices)),)
    config = AnalysisConfig(min_duration=6)
    before = prices.copy()
    old = segment_features_from_blocks(
        blocks, config, version=SegmentFeatureVersion.EXECUTION_SUPPORT
    )
    new = segment_features_from_blocks(blocks, config)
    np.testing.assert_array_equal(old[0], new[0])
    np.testing.assert_array_equal(old[2], new[2])
    legacy = old[1][0, NEIGHBOR_RADIUS]
    current = new[1][0, NEIGHBOR_RADIUS]
    assert legacy[0] == pytest.approx(-0.22727272727)
    assert legacy[2] == pytest.approx(0.38571428571)
    np.testing.assert_array_equal(current[:2], current[2:])
    np.testing.assert_array_equal(current[2:], legacy[2:])
    np.testing.assert_array_equal(prices, before)


def test_shift_refit_recovers_a_tiny_trend_on_both_levels() -> None:
    from regimex.backends.price_segments import piece_evidence

    expected = 31 * 2.0**-33
    prices = np.arange(32) * 2.0**-33
    prices[16:] += 40
    for sign in (-1, 1):
        movement, fit, *_ = piece_evidence(sign * prices, penalize_shift=True)
        assert movement == pytest.approx(sign * 100 * expected, rel=1e-12, abs=1e-19)
        assert fit == pytest.approx(1.0, abs=1e-14)


def test_serialized_and_typed_feature_versions_select_the_same_layout() -> None:
    from test_segmentation import experiment

    from regimex.backends.segment_moe_features import (
        SegmentFeatureVersion,
        segment_features,
        segment_features_from_blocks,
    )
    from regimex.directions import AnalysisConfig

    rows = experiment([100.0] * 40 + [101.0] * 40).observations
    config = AnalysisConfig()
    for version in SegmentFeatureVersion:
        expected = segment_features(rows, config, version=version)
        actual = segment_features(rows, config, version=version.value)
        for before, after in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(before, after)
    with pytest.raises(ValueError, match="unknown"):
        segment_features_from_blocks((), config, version="unknown")


def test_prepared_blocks_must_use_the_fitted_log_price_calculation() -> None:
    from test_segmentation import experiment

    from regimex.backends.price_layout import PriceTransform
    from regimex.backends.price_segments import observed_prices
    from regimex.backends.segment_moe_features import (
        SegmentFeatureVersion,
        segment_features,
        segment_features_from_blocks,
    )
    from regimex.directions import AnalysisConfig

    # Subtracting logarithms rounds these small moves differently from log ratios.
    rows = experiment([100 * (1 + 1e-14 * i) for i in range(48)]).observations
    config = AnalysisConfig()
    current = tuple(observed_prices(rows, config))
    legacy = tuple(
        observed_prices(rows, config, price_transform=PriceTransform.CENTERED_LOG_DIFFERENCES)
    )
    assert not np.array_equal(current[0].prices, legacy[0].prices)
    for version in SegmentFeatureVersion:
        old = version in ("segment-moe/1.0", "segment-moe/1.1", "segment-moe/1.2")
        matching, wrong = (legacy, current) if old else (current, legacy)
        expected = segment_features(rows, config, version=version)
        actual = segment_features_from_blocks(matching, config, version=version.value)
        for before, after in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(before, after)
        with pytest.raises(ValueError, match="price"):
            segment_features_from_blocks((*matching, *wrong), config, version=version)


def test_geometry_preserves_original_steps_and_resets_at_unavailable_blocks() -> None:
    from test_segmentation import experiment

    from regimex.backends.segment_moe_features import segment_features
    from regimex.directions import AnalysisConfig

    prices = (100 * np.exp(0.001 * np.arange(96))).tolist()
    config = AnalysisConfig(version="2.2")
    rows = experiment(prices + [None] * 40 + prices[::-1]).observations
    spans, context, block = segment_features(rows, config)
    assert spans.tolist() == [[0, 96], [136, 232]]
    assert np.count_nonzero(context[:, [0, 1, 2, 3, 5, 6, 7, 8]]) == 0
    changed = experiment(prices + [None] * 40 + [110.0] * 96).observations
    _, changed_context, changed_block = segment_features(changed, config)
    np.testing.assert_array_equal(context[0], changed_context[0])
    np.testing.assert_array_equal(block[0], changed_block[0])
    np.testing.assert_allclose(block[0], block[1], atol=1e-6)
    blank_spans, blank_context, blank_block = segment_features(
        experiment([None] * 64).observations, config
    )
    assert (blank_spans.shape, blank_context.shape, blank_block.shape) == (
        (0, 2),
        (0, 9, 4),
        (0, 28),
    )


def test_moe_partition_uses_coverage_rule_of_its_bundle() -> None:
    from test_segmentation import experiment

    from regimex.backends.segment_moe_features import SegmentFeatureVersion, segment_features
    from regimex.directions import AnalysisConfig

    known = np.rint(np.linspace(0, 99, 55)).astype(int)
    prices = [
        100 * np.exp(0.003 * min(i, 199 - i)) if i % 100 in known else None for i in range(200)
    ]
    rows = experiment(prices).observations
    config = AnalysisConfig(min_duration=100, minimum_price_coverage=0.55)
    assert segment_features(rows, config)[0].tolist() == [[0, 100], [100, 200]]
    for version in (SegmentFeatureVersion.OBSERVED_PRICES, SegmentFeatureVersion.ORIGINAL_STEPS):
        assert segment_features(rows, config, version=version)[0].tolist() == [[0, 200]]


def test_carried_closes_do_not_extend_a_measured_trend() -> None:
    from test_segmentation import experiment

    from regimex.backends.segment_moe_features import SegmentFeatureVersion, segment_features
    from regimex.backends.segment_moe_layout import NEIGHBOR_RADIUS
    from regimex.directions import AnalysisConfig

    trades = (6, 8, 17, 26, 32)
    last = np.maximum.accumulate([t if t in trades else 0 for t in range(48)])
    rows = experiment(
        (100 * np.exp(0.001 * last)).tolist(), [int(t in trades) for t in range(48)]
    ).observations
    config = AnalysisConfig()
    spans, contexts, blocks = segment_features(rows, config)
    assert spans.tolist() == [[0, 48]]
    # The five trades are collinear over 26 steps. The other 43 closes still
    # count towards availability and price changes at fixed lags.
    np.testing.assert_allclose(contexts[0, NEIGHBOR_RADIUS], [2.6, 1, 2.6, 1])
    _, previous, old_blocks = segment_features(
        rows, config, version=SegmentFeatureVersion.PENALIZED_SHIFT
    )
    np.testing.assert_array_equal(blocks, old_blocks)
    np.testing.assert_allclose(
        previous[0, NEIGHBOR_RADIUS], [4.358582, 0.95214385, 3.8558674, 0.9357338]
    )


def test_sparse_reversals_keep_time_and_assign_a_tied_cut_to_the_earliest_step() -> None:
    from test_segmentation import experiment

    from regimex.backends.segment_moe_features import segment_features
    from regimex.directions import AnalysisConfig

    steps = np.arange(321)
    log_prices = np.interp(steps, [0, 69, 221, 320], [0, 0.069, -0.235, 0.062])
    log_prices[69:221] += 0.02
    trades = steps % 6 == 0
    trades[[69, 70, 221, 222]] = True
    last = np.maximum.accumulate(np.where(trades, steps, 0))
    rows = experiment(
        (100 * np.exp(log_prices[last])).tolist(), trades.astype(int).tolist()
    ).observations
    spans, _, _ = segment_features(rows, AnalysisConfig())
    # Trades at 66 and 216 are followed by carried prices until each turn.
    # The intervening steps are tied and stay on the original timeline.
    assert spans.tolist() == [[0, 67], [67, 217], [217, 321]]


def test_current_layout_requires_enough_independent_prices_in_each_piece() -> None:
    from test_segmentation import experiment

    from regimex.backends.segment_moe_features import segment_features
    from regimex.directions import AnalysisConfig

    prices = [100.0] * 16 + [101.0] * 16 + [104.0] * 16
    rows = experiment(prices, [int(t % 16 == 0) for t in range(48)]).observations
    spans, contexts, blocks = segment_features(rows, AnalysisConfig(min_duration=16))
    assert spans.tolist() == [[0, len(prices)]]
    assert not contexts.any()
    assert not blocks.any()


def test_layout_1_6_uses_the_forest_partition_at_the_profile_penalty() -> None:
    from test_segmentation import experiment

    from regimex.backends import multiscale_segments
    from regimex.backends.segment_moe_features import SegmentFeatureVersion, segment_features
    from regimex.directions import AnalysisConfig

    returns = np.random.default_rng(491).normal(0, 0.003, 241)
    rows = experiment((100 * np.exp(returns.cumsum())).tolist()).observations
    config = AnalysisConfig(min_duration=8)
    forest = multiscale_segments.features(rows, config)
    cuts = []
    for scale in ("0.625", "1", "1.625"):
        column = multiscale_segments.FEATURE_NAMES.index(f"scale_{scale}_line_movement")
        cuts.append((1 + np.flatnonzero(np.diff(forest[:, column]))).tolist())
    assert cuts[0] != cuts[1] != cuts[2]
    spans, _, _ = segment_features(rows, config, version=SegmentFeatureVersion.PENALIZED_SHIFT)
    np.testing.assert_array_equal(spans[:, 0], [0, *cuts[1]])
    np.testing.assert_array_equal(spans[:, 1], [*cuts[1], len(rows)])


def test_accumulation_joins_consecutive_evidence_and_reflects_direction() -> None:
    from regimex.backends.segment_moe_network import AccumulationExpert, BlockGate

    net = AccumulationExpert()
    data = torch.zeros(3, 9, 4)
    data[:, 4] = torch.tensor([0.4, 1.0, 0.4, 1.0])
    data[1:, 6] = torch.tensor([1.5, 1.0, 1.5, 1.0])
    data[2, 5] = torch.tensor([0.4, 1.0, 0.4, 1.0])
    with torch.inference_mode():
        probabilities = net(data)
        negative = data.clone()
        negative[:, :, [0, 2]] *= -1
        torch.testing.assert_close(net(negative), probabilities[:, [0, 2, 1]], rtol=0, atol=0)
        torch.testing.assert_close(probabilities[0], probabilities[1], rtol=0, atol=0)
        assert probabilities[2, 1] > probabilities[0, 1]
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(3))
        assert BlockGate()(torch.ones(1, 28)).shape == (1, 1)


def test_minimum_length_reversal_survives_an_odd_unavailable_prefix() -> None:
    from test_segmentation import experiment

    from regimex.backends.segment_moe_features import SegmentFeatureVersion, segment_features
    from regimex.directions import AnalysisConfig

    prices = [100 + 0.1 * min(i, 63 - i) for i in range(64)]
    config = AnalysisConfig(min_duration=32)
    expected = segment_features(experiment(prices).observations, config)
    assert expected[0].tolist() == [[0, 32], [32, 64]]
    for gap in (32, 33, 34, 1023):
        rows = experiment([*([None] * gap), *prices]).observations
        spans, contexts, blocks = segment_features(rows, config)
        np.testing.assert_array_equal(spans - gap, expected[0])
        np.testing.assert_array_equal(contexts, expected[1])
        np.testing.assert_array_equal(blocks, expected[2])
        old = segment_features(rows, config, version=SegmentFeatureVersion.STABLE_LOG_RATIOS)
        if gap % 2:
            assert old[0].tolist() == [[gap, gap + 64]]
