"""Observation features, missingness, preprocessing, and aggregate context isolation."""

import pytest

np = pytest.importorskip("numpy")

from regimex.contracts import Observation
from regimex.features import FEATURE_NAMES, NUMERIC_NAMES, Preprocessor, compute_features
from regimex.prediction_inputs import PredictionSequenceInfo, PreparedPredictionInputs


def row(step: int, price: float | None) -> Observation:
    return Observation(
        instrument_id="A/Q",
        step=step,
        last_price=price,
        trade_count=0,
        trade_volume=0.0,
        buy_order_count=None,
        buy_order_volume=None,
        sell_order_count=0,
        sell_order_volume=0.0,
        best_bid=None,
        best_ask=None,
    )


def test_known_returns_and_missing_masks() -> None:
    values = compute_features((row(0, 100.0), row(1, 110.0), row(2, 121.0)))
    price = FEATURE_NAMES.index("relative_log_price")
    returns = FEATURE_NAMES.index("log_return")
    trades = FEATURE_NAMES.index("log_trade_count")
    buys = FEATURE_NAMES.index("log_buy_count")
    np.testing.assert_allclose(values[:, price], [0.0, np.log(1.1), np.log(1.21)], rtol=1e-6)
    np.testing.assert_allclose(values[1:, returns], np.log(1.1), rtol=1e-6)
    assert np.isnan(values[0, returns])
    assert values[0, len(NUMERIC_NAMES) + returns] == 1
    assert values[0, trades] == 0
    assert values[0, len(NUMERIC_NAMES) + trades] == 0
    assert np.isnan(values[0, buys])
    assert values[0, len(NUMERIC_NAMES) + buys] == 1


def test_returns_do_not_bridge_missing_observations() -> None:
    values = compute_features((row(0, 100.0), row(1, None), row(2, 121.0), row(3, 133.1)))
    returns = FEATURE_NAMES.index("log_return")
    assert np.isnan(values[:3, returns]).all()
    assert values[3, returns] == pytest.approx(np.log(1.1))
    assert values[2, FEATURE_NAMES.index("relative_log_price")] == pytest.approx(np.log(1.21))
    with pytest.raises(ValueError, match="one ordered contiguous"):
        compute_features((row(0, 100.0), row(2, 110.0)))
    with pytest.raises(ValueError, match="one ordered contiguous"):
        compute_features((row(0, 100.0), row(1, 110.0).model_copy(update={"instrument_id": "B/Q"})))


def test_price_features_retain_representable_changes_at_large_price_levels() -> None:
    from test_segmentation import experiment

    from regimex.backends.price_layout import PriceTransform
    from regimex.backends.price_segments import price_blocks
    from regimex.directions import AnalysisConfig
    from regimex.features import log_price_channels

    low, high = 1e9, 1e9 + 0.000001
    rows = experiment([low, high, low, low] * 8).observations
    up, down = np.log1p((high - low) / low), np.log1p((low - high) / high)
    channels = log_price_channels(rows)
    np.testing.assert_allclose(channels[:4, 0], [0, up, 0, 0], atol=0, rtol=1e-7)
    np.testing.assert_allclose(channels[1:4, 1], [up, down, 0], atol=0, rtol=1e-7)
    ((_, levels, _, _),) = price_blocks(rows, AnalysisConfig())
    np.testing.assert_array_equal(levels[:4], [0, up, 0, 0])
    assert not log_price_channels(rows, price_transform=PriceTransform.LOG_DIFFERENCES)[1:].any()
    ((_, old_levels, _, _),) = price_blocks(
        rows, AnalysisConfig(), price_transform=PriceTransform.CENTERED_LOG_DIFFERENCES
    )
    assert not old_levels.any()

    # A tick is still visible in the segment coordinates after a twofold price change.
    shifted = experiment([low] + [2 * low, 2 * low + 0.000001, 2 * low] * 12).observations
    ((_, levels, _, _),) = price_blocks(shifted, AnalysisConfig())
    assert levels[1] < levels[2] > levels[3]

    extreme = log_price_channels((row(0, 5e-324), row(1, 1e308), row(2, 5e-324)))
    expected = np.log(1e308) - np.log(5e-324)
    np.testing.assert_allclose(extreme[1:, 1], [expected, -expected], rtol=1e-7)


def test_observation_and_segment_layouts_difference_prices_in_the_recorded_order() -> None:
    from regimex.backends.price_layout import PriceTransform
    from regimex.features import price_path

    # Subtracting a distant origin before differencing erases the final small move.
    raw = np.array([np.nan, 1e100, 2.0, 2.000000000000001])
    levels, changes = price_path(raw, PriceTransform.LOG_DIFFERENCES)
    scalar_logs = np.array([np.log(price) for price in raw])
    np.testing.assert_array_equal(levels, scalar_logs - scalar_logs[1])
    np.testing.assert_array_equal(changes, np.diff(scalar_logs))
    assert changes[-1] > 0

    levels, changes = price_path(raw, PriceTransform.CENTERED_LOG_DIFFERENCES)
    centered = np.log(raw)
    centered -= centered[1]
    np.testing.assert_array_equal(levels, centered)
    np.testing.assert_array_equal(changes, np.diff(centered))
    assert changes[-1] == 0


def test_large_finite_observations_do_not_overflow_ratios() -> None:
    observation = Observation(
        instrument_id="A/Q",
        step=0,
        last_price=1e308,
        trade_count=1,
        trade_volume=1e308,
        buy_order_count=1,
        buy_order_volume=1e308,
        sell_order_count=1,
        sell_order_volume=9e307,
        best_bid=9e307,
        best_ask=1e308,
    )
    values = compute_features((observation,))
    assert values[0, FEATURE_NAMES.index("volume_imbalance")] == pytest.approx(1 / 19)
    assert values[0, FEATURE_NAMES.index("relative_spread")] == pytest.approx(2 / 19)


def test_preprocessing_retains_missingness_and_uses_training_only() -> None:
    training = compute_features(tuple(row(i, 100.0 + i) for i in range(20)))
    first = Preprocessor.fit(training)
    validation = compute_features(tuple(row(i, 1000.0 + 100 * i) for i in range(20)))
    initial = (first.fill.copy(), first.mean.copy(), first.scale.copy())
    first.transform(validation)
    for original, current in zip(initial, (first.fill, first.mean, first.scale), strict=True):
        np.testing.assert_array_equal(original, current)
    transformed = first.transform(training)
    assert np.isfinite(transformed).all()
    np.testing.assert_array_equal(
        transformed[:, len(NUMERIC_NAMES) :], training[:, len(NUMERIC_NAMES) :]
    )


def test_preprocessing_imputes_a_finite_float32_median_at_the_range_limit() -> None:
    training = np.zeros((3, len(FEATURE_NAMES)), dtype=np.float32)
    maximum = np.finfo(np.float32).max
    training[:, 0] = [maximum, maximum, np.nan]
    training[2, len(NUMERIC_NAMES)] = 1
    with np.errstate(over="raise", invalid="raise"):
        fitted = Preprocessor.fit(training)
        assert fitted.fill[0] == maximum
        np.testing.assert_array_equal(fitted.transform(training)[:, 0], [0, 0, 0])


def test_preprocessing_rejects_standardized_values_outside_float32_range() -> None:
    training = np.zeros((2, len(FEATURE_NAMES)), dtype=np.float32)
    training[:, 0] = [-1e-8, 1e-8]
    fitted = Preprocessor.fit(training)
    values = training.copy()
    values[0, 0] = np.finfo(np.float32).max
    with np.errstate(over="raise"), pytest.raises(ValueError, match="nonfinite"):
        fitted.transform(values)


def test_aggregate_contexts_never_cross_instruments_or_experiments() -> None:
    from regimex.baseline import aggregate

    values = np.vstack(
        (
            np.full((5, len(FEATURE_NAMES)), 7, dtype=np.float32),
            np.full((5, len(FEATURE_NAMES)), 100, dtype=np.float32),
        )
    )
    infos = tuple(
        PredictionSequenceInfo(experiment_id=f"exp{i}", instrument_id="A/Q", step_count=5)
        for i in range(2)
    )
    sequence = PreparedPredictionInputs(values, np.array([0, 5, 10], dtype=np.int64), infos)
    aggregates = aggregate(sequence, (3, 16))
    for start, stop, constant in ((0, 5, 7), (5, 10, 100)):
        separate = PreparedPredictionInputs(
            values[start:stop], np.array([0, 5], dtype=np.int64), (infos[start // 5],)
        )
        np.testing.assert_array_equal(aggregates[start:stop], aggregate(separate, (3, 16)))
        for offset in range(0, aggregates.shape[1], 4 * len(FEATURE_NAMES)):
            assert (aggregates[start:stop, offset : offset + len(FEATURE_NAMES)] == constant).all()


def test_baseline_full_context_is_order_invariant_and_has_no_target_input() -> None:
    from regimex.baseline import aggregate

    values = np.arange(8 * len(FEATURE_NAMES), dtype=np.float32).reshape(8, -1)
    info = (PredictionSequenceInfo(experiment_id="exp", instrument_id="A/Q", step_count=8),)
    sequence = PreparedPredictionInputs(values, np.array([0, 8], dtype=np.int64), info)
    shuffled = PreparedPredictionInputs(values[[7, 0, 4, 2, 5, 1, 6, 3]], sequence.offsets, info)
    original = aggregate(sequence, ())
    np.testing.assert_allclose(original, aggregate(shuffled, ()), rtol=1e-6)
    np.testing.assert_array_equal(original, np.repeat(original[:1], 8, axis=0))


def test_batched_baseline_matches_full_fit_without_changing_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
    from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
    from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

    from regimex import baseline
    from regimex.features import IntArray

    rng = np.random.default_rng(17)

    def sequences(lengths: tuple[int, ...]) -> tuple[PreparedPredictionInputs, IntArray]:
        labels = np.concatenate(
            [np.full(length, index % 3, dtype=np.int64) for index, length in enumerate(lengths)]
        )
        offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
        values = rng.normal(size=(len(labels), 4)).astype(np.float32)
        values[:, 0] += labels
        labels[offsets[:-1]] = -1
        inputs = PreparedPredictionInputs(
            values,
            offsets,
            tuple(
                PredictionSequenceInfo(
                    experiment_id=f"exp-{index}", instrument_id="A/Q", step_count=length
                )
                for index, length in enumerate(lengths)
            ),
        )

        return inputs, labels

    training, targets = sequences((17, 29, 41, 23, 31, 37))
    validation, _ = sequences((19, 27, 35))
    original_training = training.values.copy()
    original_validation = validation.values.copy()
    contexts = (4, 16)
    x = baseline.aggregate(training, contexts)[targets >= 0].astype(np.float64)
    valid = baseline.aggregate(validation, contexts).astype(np.float64)
    expected = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=1.0, class_weight="balanced", solver="lbfgs", max_iter=2000, random_state=11
                ),
            ),
        ]
    )
    expected.fit(x, targets[targets >= 0])
    monkeypatch.setattr(baseline, "_BASELINE_BATCH_ROWS", 13)
    fitted, _, selected = baseline.fit_baseline(
        training,
        targets,
        validation,
        regularization_candidates=(1.0,),
        seed=11,
        threads=1,
        context_sizes=contexts,
        scorer=lambda _: 0.5,
    )
    assert selected == 1.0
    np.testing.assert_allclose(fitted.mean, expected.named_steps["scale"].mean_, atol=1e-12)
    np.testing.assert_allclose(fitted.scale, expected.named_steps["scale"].scale_, atol=1e-12)
    probabilities = expected.predict_proba(valid)
    np.testing.assert_allclose(
        fitted.predict(validation),
        probabilities,
        atol=1e-10,
        rtol=1e-10,
    )
    for batch_size in (1, 7, 8192):
        monkeypatch.setattr(baseline, "_PREDICTION_BATCH_ROWS", batch_size)
        np.testing.assert_allclose(
            fitted.predict_aggregates(valid), probabilities, atol=1e-10, rtol=1e-10
        )
    np.testing.assert_array_equal(training.values, original_training)
    np.testing.assert_array_equal(validation.values, original_validation)
    np.testing.assert_array_equal(
        valid,
        baseline.aggregate(validation, contexts).astype(np.float64),
    )
