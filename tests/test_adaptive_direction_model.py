from importlib import import_module
from itertools import pairwise
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def adaptive() -> ModuleType:
    pytest.importorskip("sklearn")
    return import_module("regimex.backends.adaptive_forest")


@pytest.mark.parametrize("module", ["adaptive_forest", "multiscale_segments"])
def test_adaptive_context_obeys_price_units_and_unavailable_blocks(module: str) -> None:
    pytest.importorskip("numpy")
    import numpy as np
    from test_segmentation import experiment

    from regimex.directions import AnalysisConfig

    adaptive = import_module("regimex.backends." + module)
    config = AnalysisConfig()
    prices = (100 * np.exp(0.0003 * np.arange(96))).tolist()
    rows = experiment(prices + [None] * 40 + list(reversed(prices))).observations
    result = adaptive.features(rows, config)
    assert np.isfinite(result).all()
    assert np.all(result[96:136] == 0)
    np.testing.assert_allclose(result[:96], adaptive.features(rows[:96], config))
    changed = experiment([100.0] * 96 + [None] * 40 + list(reversed(prices))).observations
    np.testing.assert_array_equal(result[136:], adaptive.features(changed, config)[136:])
    scaled = tuple(
        r.model_copy(update={"last_price": 2 * r.last_price if r.last_price else None})
        for r in rows
    )
    np.testing.assert_allclose(result, adaptive.features(scaled, config), atol=1e-10)


def test_isolated_level_change_has_no_adjusted_slope(adaptive: ModuleType) -> None:
    import numpy as np

    values = np.repeat([0, 0.01], 32)
    move, _, adjusted, _, _, _ = adaptive._describe(values, 0.005)
    assert move > 1 and adjusted == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("size", [0, 4])
def test_training_rejects_matrix_targets(adaptive: ModuleType, size: int) -> None:
    import numpy as np

    values = np.zeros((size, len(adaptive.FEATURE_NAMES)))
    with pytest.raises(ValueError, match="aligned"):
        adaptive.training_rows(values, np.zeros((size, 1), dtype=np.int64))


@pytest.mark.parametrize(("trees", "depth"), [(129, 3), (1, 17)])
def test_local_fit_rejects_settings_outside_the_weight_codec(
    adaptive: ModuleType, trees: int, depth: int
) -> None:
    import numpy as np

    labels = np.arange(3, dtype=np.int64)
    values = np.tile(labels[:, None], (1, len(adaptive.FEATURE_NAMES))).astype(float)
    with pytest.raises(ValueError, match="forest dimensions"):
        adaptive.fit(values, labels, trees=trees, max_depth=depth)


def test_greedy_scales_refine_each_nested_partition_separately() -> None:
    np = pytest.importorskip("numpy")
    from regimex.backends.adaptive_forest import _greedy_partitions
    from regimex.backends.price_segments import PriceBlock, profile_blocks
    from regimex.directions import AnalysisConfig

    steps = np.arange(128)
    prices = np.interp(
        steps, [0, 20, 40, 58, 79, 100, 127], [0, 0.07, -0.04, 0.01, 0.004, -0.11, -0.06]
    )
    prices += 0.005 * np.sin(steps)
    prices[::11] = np.nan
    config = AnalysisConfig(min_duration=8)
    ((_, _, prefix, _),) = profile_blocks([PriceBlock(0, prices, np.diff(prices))], config)
    assert _greedy_partitions(prefix, 0, config, 0.009**2) == (
        [0, 20, 36, 57, 77, 85, 99, 128],
        [0, 22, 44, 77, 99, 128],
        [0, 28, 91, 128],
    )


def test_greedy_scale_rejects_an_exactly_tied_split() -> None:
    np = pytest.importorskip("numpy")
    from regimex.backends.adaptive_forest import _greedy_partitions
    from regimex.backends.price_segments import PriceBlock, line_residuals, profile_blocks
    from regimex.directions import AnalysisConfig

    prices = np.array([0.0, 0.0, 1.0, 1.0])
    config = AnalysisConfig(min_duration=2)
    ((_, _, prefix, _),) = profile_blocks([PriceBlock(0, prices, np.diff(prices))], config)
    # The only split has zero residual; set the middle penalty exactly to its gain.
    gain = float(line_residuals(prefix, 0, 4))
    factor = float(12 * np.log1p(4))
    variance = gain / factor
    assert variance * factor == gain
    assert _greedy_partitions(prefix, 0, config, variance) == ([0, 2, 4], [0, 4], [0, 4])
    assert _greedy_partitions(prefix, 0, config, float(np.nextafter(variance, 0))) == (
        [0, 2, 4],
        [0, 2, 4],
        [0, 4],
    )


def test_multiscale_forest_separates_price_level_from_sustained_movement() -> None:
    np = pytest.importorskip("numpy")
    from regimex.backends.multiscale_segments import _measure

    time = np.arange(96, dtype=np.float64)
    jump = 0.04 * (time >= 39)
    for slope in (0, -0.0003, 0.0002):
        _, _, adjusted, fit = _measure(jump + slope * time)
        assert adjusted == pytest.approx(slope * (len(time) - 1), abs=1e-12)
        if slope:
            assert fit == pytest.approx(1)


def test_shift_candidates_preserve_quantiles_jumps_and_earliest_ties() -> None:
    np = pytest.importorskip("numpy")
    from regimex.backends.multiscale_segments import _shift_candidates
    from regimex.contracts import MAX_STEPS

    rng = np.random.default_rng(22)
    for size in (4, 5, 19, 20, 21, 22, 28, 97, 512, MAX_STEPS):
        changes = rng.integers(-2, 3, size - 1).astype(float)
        # A jump at either extreme leaves only one price on that side.
        changes[0], changes[-1] = 100.0, -100.0
        prices = np.cumsum(np.r_[0.0, changes])
        quantiles = np.linspace(2, size - 2, min(17, size - 3)).round()
        largest = np.argpartition(np.abs(changes), -min(4, len(changes)))[-4:] + 1
        expected = np.unique(np.r_[quantiles, largest])
        np.testing.assert_array_equal(
            _shift_candidates(prices), expected[(expected >= 2) & (expected <= size - 2)]
        )


def test_multiscale_cuts_respect_missing_prices_and_the_shifted_grid() -> None:
    np = pytest.importorskip("numpy")
    from test_segmentation import experiment

    from regimex.backends.multiscale_segments import PartitionPolicy, _partitions
    from regimex.backends.price_segments import price_blocks
    from regimex.directions import AnalysisConfig

    steps = np.arange(55)
    trend = np.interp(steps, [0, 11, 20, 30, 40, 54], [0, 0.12, 0.10, 0.11, -0.09, -0.07])
    prices = 100 * np.exp(trend + 0.001 * np.sin(steps))
    missing = {2, 13, 16, 22, 23, 24, 50}
    rows = experiment([None] * 5 + [None if i in missing else p for i, p in enumerate(prices)])
    config = AnalysisConfig(min_duration=5, noise_floor=0.005)
    ((start, _, prefix, noise),) = price_blocks(rows.observations, config)
    assert start == 5
    scales = (0.625, 1.0, 1.625)
    old = _partitions(prefix, start, config, noise, scales, policy=PartitionPolicy.ABSOLUTE_GRID)
    assert old == [
        [0, 7, 17, 32, 41, 55],
        [0, 7, 17, 32, 41, 55],
        [0, 8, 33, 41, 55],
    ]
    new = _partitions(prefix, start, config, noise, scales)
    assert new == [*old[:2], [0, 7, 32, 41, 55]]

    def residual(cuts: list[int]) -> float:
        total = 0.0
        for start, stop in pairwise(cuts):
            keep = [i for i in range(start, stop) if i not in missing]
            design = np.array([np.ones(len(keep)), keep]).T
            values = np.log(prices[keep])
            fit = np.linalg.lstsq(design, values, rcond=None)[0]
            total += float(np.sum((values - design @ fit) ** 2))
        return total

    assert residual(new[-1]) < residual(old[-1])


@pytest.mark.parametrize(("width", "minimum"), [(2, 2), (3, 5), (31, 4), (32, 5), (64, 128)])
def test_block_grid_includes_extremes_and_stays_bounded(width: int, minimum: int) -> None:
    np = pytest.importorskip("numpy")
    from regimex.backends.multiscale_segments import PartitionPolicy, _candidate_grid
    from regimex.directions import AnalysisConfig

    config = AnalysisConfig(min_duration=width, minimum_observations=minimum)
    bound = max(width, minimum)
    for size in (2 * bound, 2 * bound + 191, 2 * bound + 192, 1024, 4095, 4096):
        nodes, stride = _candidate_grid(0, size, config, PartitionPolicy.BLOCK_GRID)
        assert [nodes[0], nodes[1], nodes[-2], nodes[-1]] == [0, bound, size - bound, size]
        assert len(nodes) <= 514
        assert np.all(np.diff(nodes) > 0)
        assert np.all(np.diff(nodes[1:-1]) <= stride)
        if size - 2 * bound < 192:
            assert stride == 1
        if size < 4096:
            shifted, _ = _candidate_grid(1, size, config, PartitionPolicy.BLOCK_GRID)
            np.testing.assert_array_equal(nodes, shifted)


@pytest.mark.parametrize(("size", "boundary"), [(260, 125), (1020, 495)])
def test_block_grid_keeps_the_only_cut_with_enough_observations(size: int, boundary: int) -> None:
    np = pytest.importorskip("numpy")
    from test_segmentation import experiment

    from regimex.backends.multiscale_segments import _partitions
    from regimex.backends.price_segments import price_blocks
    from regimex.directions import AnalysisConfig

    def mask(n: int) -> list[int]:
        # Each side reaches 80% coverage only at its end. Any earlier cut
        # leaves the other side just below the threshold.
        return [1] * 5 + [1, 1, 1, 1, 0] * (n // 5 - 2) + [1, 1, 1, 0, 0]

    known = np.array(mask(boundary) + mask(size - boundary))
    config = AnalysisConfig()
    width = config.min_duration
    allowed = [
        i
        for i in range(width, size - width + 1)
        if min(known[:i].mean(), known[i:].mean()) >= config.minimum_price_coverage
    ]
    assert allowed == [boundary]
    signal = np.exp(0.001 * np.minimum(np.arange(size), 2 * boundary - np.arange(size)))
    prices = [100.0 * p if seen else None for p, seen in zip(signal, known, strict=True)]
    for gap in (32, 33):
        rows = experiment([None] * gap + prices).observations
        ((start, _, prefix, noise),) = price_blocks(rows, config)
        assert (
            _partitions(prefix, start, config, noise, (0.625, 1.0, 1.625))
            == [[0, boundary, size]] * 3
        )


def test_long_grid_projects_anchors_without_exceeding_the_search_budget() -> None:
    np = pytest.importorskip("numpy")
    from regimex.backends.multiscale_segments import (
        PartitionPolicy,
        _candidate_grid,
        _covered_grid,
        _required_prices,
    )
    from regimex.directions import AnalysisConfig

    size = 4095
    config = AnalysisConfig()
    nodes, stride = _candidate_grid(0, size, config, PartitionPolicy.BLOCK_GRID)
    counts = np.r_[0.0, np.cumsum(np.arange(size) % 5 != 4)]
    required = _required_prices(size, config, False)
    projected, step = _covered_grid(nodes, stride, counts, required)
    assert step == stride
    assert len(projected) <= len(nodes) <= 514
    assert np.all(np.diff(projected) > 0)
    # One missing price per five bins makes exactly every fifth boundary feasible.
    possible = np.arange(35, size - 34, 5)
    assert projected[0] == 0 and projected[-1] == size
    assert np.isin(projected[1:-1], possible).all()
    nearest = np.abs(nodes[1:-1, None] - possible).argmin(axis=1)
    np.testing.assert_array_equal(projected[1:-1], np.unique(possible[nearest]))


def test_flat_partition_respects_bundle_price_coverage() -> None:
    pytest.importorskip("numpy")
    from test_segmentation import experiment

    from regimex.backends.multiscale_segments import PartitionPolicy, profile_partition
    from regimex.backends.price_segments import price_blocks
    from regimex.directions import AnalysisConfig

    prices = [100.0 if i % 20 < 11 else None for i in range(100)]
    config = AnalysisConfig(min_duration=10, minimum_price_coverage=0.55)
    ((start, _, prefix, noise),) = price_blocks(experiment(prices).observations, config)
    assert profile_partition(prefix, start, config, noise) == [0, 100]
    # The previous codec requires 56 observations for the complete span and
    # accepts 11 and 44 observations for these two shorter spans.
    assert profile_partition(
        prefix, start, config, noise, policy=PartitionPolicy.ROUNDED_COVERAGE
    ) == [0, 20, 100]


@pytest.mark.parametrize("width", [4, 32])
def test_annotation_and_feature_partitions_keep_a_minimum_length_middle_piece(width: int) -> None:
    np = pytest.importorskip("numpy")
    from test_segmentation import experiment

    from regimex.backends.multiscale_segments import _partitions
    from regimex.backends.price_segments import price_blocks
    from regimex.directions import AnalysisConfig
    from regimex.trend_partition import partition_trend

    prices = np.repeat([100.0, 160.0, 120.0], [2 * width, width, 3 * width])
    rows = experiment([None if i in (width, 5 * width) else p for i, p in enumerate(prices)])
    config = AnalysisConfig(min_duration=width)
    ((start, values, prefix, noise),) = price_blocks(rows.observations, config)
    cuts = [0, 2 * width, 3 * width, 6 * width]
    assert partition_trend(values, config) == list(pairwise(cuts))
    assert _partitions(prefix, start, config, noise, (0.625, 1.0, 1.625)) == [cuts] * 3


@pytest.mark.parametrize(
    ("width", "start", "legacy_cuts"), [(100, 0, [0, 200]), (96, 1, [0, 101, 200])]
)
def test_exact_coverage_qualifies_on_the_coarse_grid_and_during_refinement(
    width: int, start: int, legacy_cuts: list[int]
) -> None:
    np = pytest.importorskip("numpy")
    from test_segmentation import experiment

    from regimex.backends.multiscale_segments import PartitionPolicy, _partitions
    from regimex.backends.price_segments import price_blocks
    from regimex.directions import AnalysisConfig

    known = np.rint(np.linspace(0, 99, 55)).astype(int)
    prices = [
        100 * np.exp(0.003 * i if i < 100 else 0.23 - 0.003 * (i - 100))
        if i in known or i >= 100
        else None
        for i in range(200)
    ]
    config = AnalysisConfig(min_duration=width, minimum_price_coverage=0.55)
    ((_, _, prefix, noise),) = price_blocks(experiment(prices).observations, config)
    # In the previous grid the odd offset required refinement to reach cut 100.
    scales = (0.625, 1.0, 1.625)
    for policy in (PartitionPolicy.ABSOLUTE_GRID, PartitionPolicy.BLOCK_GRID):
        assert (
            _partitions(prefix, start, config, noise, scales, policy=policy) == [[0, 100, 200]] * 3
        )
    assert (
        _partitions(prefix, start, config, noise, scales, policy=PartitionPolicy.ROUNDED_COVERAGE)
        == [legacy_cuts] * 3
    )


@pytest.mark.parametrize("dense", [False, True])
def test_predecessor_limits_match_masked_costs_with_sparse_support_and_ties(dense: bool) -> None:
    np = pytest.importorskip("numpy")
    from regimex.backends.multiscale_segments import _best_predecessors
    from regimex.backends.price_segments import line_residuals

    size = 96
    width = 4
    step = np.arange(size)
    observed = np.ones(size, dtype=bool) if dense else (step >= 24) & (step % 4 == 0)
    x = step * observed
    y = np.where(observed & (step >= 64), 1.0, 0.0)
    moments = np.column_stack((observed, x, y, x * x, x * y, y * y))
    prefix = np.vstack((np.zeros(6), moments.cumsum(axis=0)))
    nodes = np.r_[0, np.arange(width, size - width + 1, 2), size]
    required = np.maximum(6, np.arange(size + 1) // 2) if dense else np.full(size + 1, 6)
    penalties = np.array([0.0, 0.1, 1.0])
    parents = _best_predecessors(prefix, nodes, width, 2, required, penalties)
    for row, penalty in zip(parents, penalties, strict=True):
        costs = np.full(len(nodes), np.inf)
        costs[0] = 0.0
        for index, stop in enumerate(nodes[1:], 1):
            starts = nodes[:index]
            lengths = stop - starts
            enough = prefix[stop, 0] - prefix[starts, 0] >= required[lengths]
            options = np.where(
                (lengths >= width) & enough,
                costs[:index] + line_residuals(prefix, starts, stop),
                np.inf,
            )
            parent = int(options.argmin())
            assert row[index] == parent
            costs[index] = options[parent] + penalty


def test_refinement_preserves_sequential_choices_across_batches() -> None:
    np = pytest.importorskip("numpy")
    from regimex.backends.multiscale_segments import PartitionPolicy, _refine_cuts, _required_prices
    from regimex.directions import AnalysisConfig

    size, width, stride = 512, 8, 8
    rng = np.random.default_rng(353)
    steps = np.arange(size)
    observed = rng.random(size) > 0.1
    prices = np.cumsum(rng.standard_normal(size))
    x, y = steps * observed, np.where(observed, prices, 0)
    moments = np.column_stack((observed, x, y, x * x, x * y, y * y))
    prefix = np.vstack((np.zeros(6), moments.cumsum(axis=0)))
    counts = _required_prices(size, AnalysisConfig(minimum_price_coverage=0.5), False)
    coarse = list(range(0, size + 1, 16))
    expected = coarse.copy()

    def error(start: int, stop: int) -> float:
        present = observed[start:stop]
        if present.sum() < counts[stop - start]:
            return float("inf")
        coordinates = steps[start:stop][present]
        measurements = prices[start:stop][present]
        fit = np.polyval(np.polyfit(coordinates, measurements, 1), coordinates)
        return float(np.square(measurements - fit).sum())

    for index in range(1, len(expected) - 1):
        left, center, right = expected[index - 1 : index + 2]
        choices = range(max(left + width, center - stride), min(right - width, center + stride) + 1)
        expected[index] = min(choices, key=lambda cut: error(left, cut) + error(cut, right))

    actual = coarse.copy()
    _refine_cuts(prefix, actual, width, stride, counts, policy=PartitionPolicy.ABSOLUTE_GRID)
    assert actual == expected
    assert actual != coarse


def test_refinement_can_shift_both_sides_of_a_minimum_length_piece() -> None:
    np = pytest.importorskip("numpy")
    from regimex.backends.multiscale_segments import PartitionPolicy, _refine_cuts, _required_prices
    from regimex.backends.price_segments import PriceBlock, profile_blocks
    from regimex.directions import AnalysisConfig

    prices = np.repeat([0.0, 1.0, 0.0], [8, 6, 6])
    config = AnalysisConfig(min_duration=6)
    ((_, _, prefix, _),) = profile_blocks([PriceBlock(0, prices, np.diff(prices))], config)
    required = _required_prices(20, config, False)
    coarse = [0, 6, 12, 20]
    old = coarse.copy()
    _refine_cuts(prefix, old, 6, 2, required, policy=PartitionPolicy.ABSOLUTE_GRID)
    assert old == [0, 6, 14, 20]
    _refine_cuts(prefix, coarse, 6, 2, required)
    assert coarse == [0, 8, 14, 20]


def test_joint_refinement_matches_every_admissible_path_on_small_grids() -> None:
    from itertools import product

    np = pytest.importorskip("numpy")
    from regimex.backends.multiscale_segments import _refine_cuts, _required_prices
    from regimex.backends.price_segments import PriceBlock, line_residuals, profile_blocks
    from regimex.directions import AnalysisConfig

    rng = np.random.default_rng(12896)
    config = AnalysisConfig(min_duration=5, minimum_price_coverage=0.8)
    required = _required_prices(32, config, False)
    paths = np.array(
        [[0, a, b, c, 32] for a, b, c in product(range(6, 11), range(14, 19), range(22, 27))]
    )
    starts, stops = paths[:, :-1], paths[:, 1:]
    lengths = stops - starts
    for _ in range(24):
        prices = rng.normal(size=32)
        prices[[2, 8, 19, 28]] = np.nan
        ((_, _, prefix, _),) = profile_blocks([PriceBlock(0, prices, np.diff(prices))], config)
        eligible = (lengths >= 5) & (prefix[stops, 0] - prefix[starts, 0] >= required[lengths])
        residuals = line_residuals(prefix, starts.ravel(), stops.ravel())
        errors = residuals.reshape(starts.shape).sum(axis=1)
        errors[~eligible.all(axis=1)] = np.inf
        cuts = [0, 8, 16, 24, 32]
        _refine_cuts(prefix, cuts, 5, 2, required)
        assert cuts == paths[errors.argmin()].tolist()


def test_training_weights_respect_unavailable_steps_and_each_instrument(
    adaptive: ModuleType,
) -> None:
    import numpy as np

    labels = np.repeat([0, -1, 0, 2, 1], [32, 48, 512, 32, 64]).astype(np.int64)
    x = np.ones((len(labels), len(adaptive.FEATURE_NAMES)))
    rows = adaptive.training_rows(x, labels)
    np.testing.assert_array_equal(rows.counts, [32, 512, 32, 64])
    np.testing.assert_array_equal(rows.table[:, -1], [0, 0, 2, 1])
    np.testing.assert_allclose(rows.interval_weights, [64, 256, 64, 64 * np.sqrt(2)])


@pytest.mark.parametrize("noise", [1e154, 1e155])
@pytest.mark.parametrize("module", ["adaptive_forest", "multiscale_segments"])
def test_extreme_valid_scales_keep_finite_signed_features(module: str, noise: float) -> None:
    import math

    pytest.importorskip("numpy")
    import numpy as np
    from test_segmentation import experiment

    from regimex.directions import AnalysisConfig

    adaptive = import_module("regimex.backends." + module)
    scale = 1e-312
    profile = AnalysisConfig(minimum_relative_change=scale, noise_floor=noise)
    for movement in (0.5, -0.5):
        rows = experiment(np.exp(np.linspace(0, movement, 96)).tolist()).observations
        features = adaptive.features(rows, profile)
        assert np.isfinite(features).all()
        # With no splits the first column is the fitted movement over the whole block.
        expected = math.copysign(math.log(2 * abs(movement)) - math.log(scale), movement)
        np.testing.assert_allclose(features[:, 0], expected, rtol=1e-14)


def test_numeric_forest_matches_fitted_trees_and_rejects_cycles(
    adaptive: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import numpy as np
    from sklearn.ensemble import ExtraTreesClassifier  # type: ignore[import-untyped]

    from regimex.resource_limits import ResourceBudgetExceeded

    estimator = ExtraTreesClassifier(n_estimators=3, max_depth=4, random_state=173)
    monkeypatch.setattr("sklearn.ensemble.ExtraTreesClassifier", lambda **kwargs: estimator)
    rng = np.random.default_rng(422)
    x = rng.normal(size=(120, adaptive._WIDTH))
    targets = np.digitize(x[:, 0], (-0.5, 0.4))
    targets[::7] = -1
    model = adaptive.fit(x, targets)
    bundle = tmp_path / "trees.npz"
    model.save(bundle)
    restored = adaptive.DirectionContextModel.load(bundle, trees=3, max_depth=4)
    expected = estimator.predict_proba(x)
    np.testing.assert_allclose(restored.predict(x), expected, atol=1e-14)
    np.testing.assert_allclose(restored.predict(x[:9]), expected[:9], atol=1e-14)
    with pytest.raises(ResourceBudgetExceeded):
        adaptive.DirectionContextModel.load(bundle, max_bytes=restored.numeric_bytes - 1)
    with pytest.raises(ValueError, match="depth"):
        adaptive.DirectionContextModel.load(bundle, max_depth=1, trees=None)
    with pytest.raises(ValueError, match="read-only"):
        restored.children[0, 0] = 0
    corrupted = tmp_path / "cycle.npz"
    with np.load(bundle, allow_pickle=False) as archive:
        members = dict(archive)
    members["children"][0, 0] = 0
    np.savez(corrupted, **members)
    with pytest.raises(ValueError, match="children"):
        adaptive.DirectionContextModel.load(corrupted)


def test_forest_restores_repeated_feature_runs_to_the_original_grid(adaptive: ModuleType) -> None:
    import numpy as np

    rng = np.random.default_rng(31)
    x = rng.normal(size=(120, len(adaptive.FEATURE_NAMES)))
    model = adaptive.fit(x, np.digitize(x[:, 0], (-0.5, 0.5)), trees=5, max_depth=5)
    expected = model.predict(x)
    order = [7, 7, 2, 3, 3, 3, 7, 7, 8]
    repeated = x[order]
    # The estimator sees the same float32 row on both sides of this float64 change.
    repeated[1] = np.nextafter(repeated[1], np.inf)
    np.testing.assert_array_equal(repeated[0].astype("float32"), repeated[1].astype("float32"))
    np.testing.assert_array_equal(model.predict(repeated), expected[order])
    np.testing.assert_array_equal(model.predict(np.repeat(x[:1], 256, axis=0)), expected[[0] * 256])
    assert model.predict(x[:0]).shape == (0, 3)
    dense = rng.normal(size=(1025, x.shape[1]))
    np.testing.assert_array_equal(
        model.predict(dense),
        np.concatenate([model.predict(chunk) for chunk in np.array_split(dense, 3)]),
    )
