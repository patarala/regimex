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
