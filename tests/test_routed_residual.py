import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")


def test_residual_features_preserve_the_original_grid_and_execution_mask() -> None:
    from test_segmentation import experiment

    from regimex.backends.routed_residual import residual_features
    from regimex.directions import AnalysisConfig

    prices: list[float | None] = [101.0 + i / 2 for i in range(32)]
    rows = experiment(prices + [None] * 40 + prices).observations
    probabilities = np.tile([0.25, 0.5, 0.25], (len(rows), 1))
    config = AnalysisConfig(min_duration=8, minimum_observations=4)
    observed, odds = residual_features(rows, probabilities, config)
    assert observed.shape == (len(rows), 69)
    np.testing.assert_array_equal(observed[:, :3], odds)
    np.testing.assert_array_equal(observed[32:72, 3:], 0)
    first, _ = residual_features(rows[:32], probabilities[:32], config)
    np.testing.assert_array_equal(observed[:32], first)
    # A recorded zero execution count excludes the print from the fitted windows.
    carried = (
        *rows[:4],
        rows[4].model_copy(update={"trade_count": 0, "trade_volume": 0.0}),
        *rows[5:32],
    )
    masked, _ = residual_features(carried, probabilities[:32], config)
    assert masked[4, 50] < observed[4, 50]
    np.testing.assert_array_equal(masked[:, 66], 31 / 32)


def test_residual_blocks_require_the_same_log_ratios_as_direct_extraction() -> None:
    from test_segmentation import experiment

    from regimex.backends.price_layout import PriceTransform
    from regimex.backends.price_segments import observed_prices
    from regimex.backends.routed_residual import residual_features
    from regimex.directions import AnalysisConfig

    rows = experiment([100 * (1 + 1e-14 * i) for i in range(48)]).observations
    config = AnalysisConfig()
    probabilities = np.full((len(rows), 3), 1 / 3)
    expected, _ = residual_features(rows, probabilities, config)
    shared, _ = residual_features(
        rows, probabilities, config, price_series=observed_prices(rows, config)
    )
    np.testing.assert_array_equal(shared, expected)
    with pytest.raises(ValueError, match="price"):
        residual_features(
            rows,
            probabilities,
            config,
            price_series=observed_prices(
                rows, config, price_transform=PriceTransform.CENTERED_LOG_DIFFERENCES
            ),
        )


def test_residual_numeric_weights_and_mixing() -> None:
    from test_segmentation import experiment

    from regimex.backends.routed_residual import ResidualCorrection, residual_array_layout
    from regimex.directions import AnalysisConfig

    weights = {
        k: np.zeros(shape, dtype=dtype) for k, (shape, dtype) in residual_array_layout().items()
    }
    weights["residual.scale"] += 1
    weights["residual.head.4.bias"][:] = [1.0, -1.0, 0.0]
    before = torch.random.get_rng_state()
    correction = ResidualCorrection.from_arrays(weights, mix=0.5)
    assert torch.equal(before, torch.random.get_rng_state())
    assert all(not parameter.requires_grad for parameter in correction.network.parameters())
    assert correction.size_bytes == sum(array.nbytes for array in weights.values())
    rows = experiment([10.0] * 40).observations
    base = np.tile([0.3, 0.5, 0.2], (len(rows), 1))
    adjusted = correction.predict(rows, base, AnalysisConfig())
    expected = base[0] * np.exp([0.5, -0.5, 0.0])
    np.testing.assert_allclose(
        adjusted, np.broadcast_to(expected / expected.sum(), adjusted.shape), rtol=2e-7
    )
    with pytest.raises(ValueError, match="mixing"):
        ResidualCorrection.from_arrays(weights, mix=float("nan"))
    with pytest.raises(ValueError, match="members"):
        ResidualCorrection.from_arrays({**weights, "residual.extra": np.zeros(1)}, mix=0.5)
    with pytest.raises(ValueError, match="tensor"):
        ResidualCorrection.from_arrays(
            {**weights, "residual.mean": weights["residual.mean"].astype("f8")}, mix=0.5
        )
    weights["residual.scale"][0] = 0.0
    with pytest.raises(ValueError, match="scales"):
        ResidualCorrection.from_arrays(weights, mix=1.0)


def test_execution_evidence_after_gap_under_each_availability_policy() -> None:
    from test_observation_availability import inactive_export

    from regimex.backends.routed_residual import residual_features
    from regimex.directions import AnalysisConfig

    active = inactive_export(count=1, volume=1, state="observed", steps=32).observations
    unknown = inactive_export(count=None, volume=None, state="unknown", steps=32).observations
    carried = inactive_export(count=None, volume=None, state="carried", steps=32).observations
    rows = active[:8] + unknown[8:16] + active[16:20] + carried[20:22] + active[22:]
    probabilities = np.full((len(rows), 3), 1 / 3)
    for profile in (
        AnalysisConfig(version="2.0", min_duration=4),
        AnalysisConfig(version="2.1", min_duration=4),
        AnalysisConfig(version="2.2", min_duration=4),
    ):
        features, _ = residual_features(rows, probabilities, profile)
        # Column 66 records the fraction of block steps with an eligible price.
        # Two carried prints in the final block have unknown trade counts.
        np.testing.assert_array_equal(features[:8, 66], 1)
        np.testing.assert_array_equal(features[8:16, 66], 0)
        np.testing.assert_array_equal(features[16:, 66], 14 / 16)


@pytest.mark.parametrize(
    ("gap", "level"), [(16, 100.10), (32, 99.3), (64, 1_000_000.0), (1, 100.1)]
)
def test_flat_execution_windows_have_no_slope_fit_or_dispersion(gap: int, level: float) -> None:
    from test_segmentation import experiment

    from regimex.backends.routed_residual import residual_features
    from regimex.directions import AnalysisConfig

    size = 512
    counts = [int(i % gap == 0) for i in range(size)]
    rows = experiment([100.0] * gap + [level] * (size - gap), counts).observations
    features, _ = residual_features(
        rows, np.full((size, 3), 1 / 3), AnalysisConfig(min_duration=max(32, gap))
    )
    for i, radius in enumerate((8, 16, 32, 64)):
        # Once the first trade is outside the window, all remaining prints agree.
        part = features[radius + 1 :, 48 + 4 * i : 52 + 4 * i]
        np.testing.assert_array_equal(part[:, [0, 1, 3]], 0)
        expected = []
        for center in range(radius + 1, size):
            window = counts[center - radius : center + radius + 1]
            expected.append(sum(window) / len(window))
        np.testing.assert_array_equal(part[:, 2], np.asarray(expected, dtype=np.float32))
        if gap <= radius:
            assert np.sign(features[0, 48 + 4 * i]) == np.sign(level - 100)


@pytest.mark.parametrize("gap", [1, 4, 16])
def test_tiny_price_changes_after_large_levels_preserve_local_fits(gap: int) -> None:
    from test_segmentation import experiment

    from regimex.backends.routed_residual import residual_features
    from regimex.directions import AnalysisConfig

    size = 1024
    prices = np.full(size, 120.0)
    prices[:16] = 100.0
    prices[-16:] += 1e-6
    mask = np.arange(size) % gap == 0
    rows = experiment(prices.tolist(), mask.astype(int).tolist()).observations
    features, _ = residual_features(rows, np.full((size, 3), 1 / 3), AnalysisConfig())
    for level, radius in enumerate((8, 16, 32, 64)):
        center = 1000
        left, right = center - radius, min(center + radius + 1, size)
        steps = np.flatnonzero(mask[left:right]) + left
        x = steps - steps.mean()
        y = np.log1p((prices[steps] - prices[steps[0]]) / prices[steps[0]])
        y -= y.mean()
        expected = [
            np.arcsinh(200 * (x @ y) / (x @ x) * (right - left)),
            (x @ y) ** 2 / ((x @ x) * (y @ y)),
            len(steps) / (right - left),
            np.arcsinh(200 * np.sqrt((y @ y) / len(steps))),
        ]
        offset = 48 + 4 * level
        np.testing.assert_allclose(features[center, offset : offset + 4], expected, rtol=2e-6)


def test_repeated_windows_with_the_same_two_prints_keep_a_perfect_line() -> None:
    from test_segmentation import experiment

    from regimex.backends.routed_residual import residual_features
    from regimex.directions import AnalysisConfig

    # Only the two middle executions are inside all seven 17-step windows.
    # Their squared covariance is below the fixed floor used by version 1.0.
    size = 40
    counts = [int(i in {0, 15, 25, 39}) for i in range(size)]
    rows = experiment([100.0] * 15 + [120.0] * 10 + [120.00000001] * 15, counts).observations
    features, _ = residual_features(rows, np.full((size, 3), 1 / 3), AnalysisConfig())
    windows = features[17:24, 48:52]
    np.testing.assert_array_equal(windows[:, 1], 1)
    np.testing.assert_array_equal(windows, np.broadcast_to(windows[0], windows.shape))


def test_change_support_matches_all_windows_with_skipped_prints() -> None:
    from itertools import product

    from regimex.backends.routed_residual import _last_change_left

    for series in product((1.0, 2.0, np.nan), repeat=6):
        prices = np.asarray(series)
        known = np.isfinite(prices)
        latest = _last_change_left(prices, known)
        for start in range(len(prices)):
            for stop in range(start + 1, len(prices) + 1):
                observed = {p for p in series[start:stop] if not np.isnan(p)}
                assert (latest[stop] >= start) == (len(observed) >= 2)


def test_correction_uses_the_feature_version_fitted_with_its_weights() -> None:
    from test_segmentation import experiment

    from regimex.backends.routed_residual import (
        ResidualCorrection,
        ResidualFeatureVersion,
        residual_array_layout,
    )
    from regimex.directions import AnalysisConfig

    # Make the first output sensitive only to the 17-step window slope.
    weights = {
        k: np.zeros(shape, dtype=dtype) for k, (shape, dtype) in residual_array_layout().items()
    }
    weights["residual.scale"].fill(1)
    weights["residual.head.0.weight"][0, 48] = 1
    weights["residual.head.2.weight"][0, 0] = 1
    weights["residual.head.4.weight"][0, 0] = 1
    legacy = ResidualCorrection.from_arrays(
        weights, mix=1.0, feature_version=ResidualFeatureVersion.PREFIX_MOMENTS
    )
    current = ResidualCorrection.from_arrays(weights, mix=1.0)
    rows = experiment(
        [100.0] * 16 + [100.10] * 496, [int(i % 16 == 0) for i in range(512)]
    ).observations
    base = np.full((len(rows), 3), 1 / 3)
    previous = legacy.predict(rows, base, AnalysisConfig())
    fixed = current.predict(rows, base, AnalysisConfig())
    np.testing.assert_array_equal(fixed[9:], base[9:])
    assert np.abs(previous[9:] - base[9:]).max() > 0.001
