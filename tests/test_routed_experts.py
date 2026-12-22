# ruff: noqa: E402
"""Fit, restore and validate the mixture forest without sharing calibration seed groups."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from test_tcn_backend import inputs, policy, provenance, rehash

from regimex.backends import routed_experts
from regimex.backends.epoch_history import EpochRecord
from regimex.backends.price_layout import PriceTransform
from regimex.backends.routed_codec import import_residual_bundle
from regimex.backends.routed_experts import (
    ExpertPreprocessing,
    RoutedExpertsBackend,
    RoutedFitResult,
    RoutedPredictor,
    SegmentExperts,
    temporal_network,
)
from regimex.backends.routed_forest import (
    FEATURE_COUNT,
    MIXTURE_WEIGHTS,
    RoutedFeatureVersion,
    UtilityForest,
    router_features,
)
from regimex.backends.routed_residual import (
    ResidualCorrection,
    ResidualFeatureVersion,
    residual_array_layout,
)
from regimex.backends.routed_training import calibration_split
from regimex.backends.segment_moe import BlockScale
from regimex.backends.segment_moe_layout import BLOCK_FEATURE_COUNT, NEIGHBOR_RADIUS
from regimex.backends.tcn import fit_preprocessing
from regimex.backends.tcn_layout import TemporalLayout
from regimex.directions import AnalysisConfig
from regimex.features import DoubleArray
from regimex.model_bundles import ModelBundle, ParentModelEvidence, RepeatOutcome
from regimex.model_contracts import TrainingInputs
from regimex.model_registry import InferenceRuntime, RoutedExpertsParameters, TrainingRuntime
from regimex.resource_limits import ResourceBudgetExceeded
from regimex.storage import content_hash, write_json
from regimex.storage import digest as file_digest


def sample() -> TrainingInputs:
    rows = inputs("expert", (48,) * 8)
    labels = np.tile(np.repeat(np.arange(3, dtype=np.int64), 16), 8)
    return TrainingInputs(rows, labels, group_ids=tuple(f"group-{i // 2}" for i in range(8)))


@pytest.mark.parametrize("layout", TemporalLayout)
def test_shared_temporal_prices_preserve_the_instrument_origin_across_gaps(
    layout: TemporalLayout,
) -> None:
    data = inputs("shared-prices", (64, 64, 64))
    gapped = tuple(
        row.model_copy(update={"last_price": None, "price_state": "unknown"})
        if 20 <= row.step < 36
        else row
        for row in data.observations[-1]
    )
    data = replace(data, observations=(*data.observations[:-1], gapped))
    temporal, _ = fit_preprocessing(data, layout=layout)
    scale = BlockScale(mean=(0.0,) * BLOCK_FEATURE_COUNT, scale=(1.0,) * BLOCK_FEATURE_COUNT)
    experts = ExpertPreprocessing(scale, temporal)
    config = AnalysisConfig(min_duration=8)
    separate = experts.instruments(data, config)
    shared = experts.instruments(data, config, share_price_series=True)
    for expected, actual in zip(separate, shared, strict=True):
        assert actual.price_series is not None
        assert len(actual.price_series) == (2 if actual.index == 2 else 1)
        np.testing.assert_array_equal(actual.temporal.values, expected.temporal.values)
        np.testing.assert_array_equal(actual.temporal.offsets, expected.temporal.offsets)
        assert actual.temporal.info == expected.temporal.info


def test_temporal_expert_does_not_reuse_log_differences_as_log_ratios() -> None:
    from regimex.backends.price_segments import observed_prices

    data = inputs("shared-tiny-prices", (64,))
    rows = tuple(
        row.model_copy(update={"last_price": 100 * (1 + 1e-14 * i), "price_state": "observed"})
        for i, row in enumerate(data.observations[0])
    )
    data = replace(data, observations=(rows,))
    temporal, _ = fit_preprocessing(data)
    scale = BlockScale(mean=(0.0,) * BLOCK_FEATURE_COUNT, scale=(1.0,) * BLOCK_FEATURE_COUNT)
    config = AnalysisConfig()
    instrument = next(ExpertPreprocessing(scale, temporal).instruments(data, config))
    legacy = tuple(
        observed_prices(rows, config, price_transform=PriceTransform.CENTERED_LOG_DIFFERENCES)
    )
    assert len(legacy) == 1
    reused = replace(instrument, price_series=legacy)
    np.testing.assert_array_equal(reused.temporal.values, instrument.temporal.values)


def test_router_calibration_is_disjoint_by_whole_group() -> None:
    data = sample()
    experts, heldout = calibration_split(data)
    assert experts.group_ids and heldout.group_ids
    assert set(experts.group_ids).isdisjoint(heldout.group_ids)
    assert len(heldout.group_ids) == 2
    assert experts.observations.row_count + heldout.observations.row_count == len(data.targets)
    with pytest.raises(ValueError, match="calibration group"):
        calibration_split(replace(data, group_ids=("same",) * 8))
    with pytest.raises(ValueError, match="align"):
        replace(data, group_ids=("one",))


def test_unlabeled_groups_do_not_enlarge_calibration_split() -> None:
    data = inputs("partial", (48,) * 12)
    targets = np.tile(np.repeat(np.arange(3, dtype=np.int64), 16), 12)
    targets[48 * 5 :] = -1
    expert, heldout = calibration_split(TrainingInputs(data, targets))
    assert len(heldout.observations.info) == 1
    assert (heldout.targets >= 0).all()
    assert np.sum(expert.targets >= 0) == 4 * 48


def test_routed_training_budgets_single_instrument_validation() -> None:
    data = sample()
    validation = inputs("long-validation", (768,))
    backend = RoutedExpertsBackend()

    def fit(mib: int) -> None:
        backend.fit(
            data,
            validation,
            parameters=RoutedExpertsParameters(trees=1, max_depth=1, min_samples_leaf=1),
            policy=policy().model_copy(update={"epochs": 1, "seeds": (11,)}),
            analysis=AnalysisConfig(min_duration=4),
            runtime=TrainingRuntime(threads=1, memory_budget_bytes=mib << 20),
            evaluator=lambda _: 0.5,
        )

    with pytest.raises(ResourceBudgetExceeded, match="training memory"):
        fit(16)
    fit(24)


def test_router_log_returns_preserve_price_units_and_historical_rounding() -> None:
    sample_rows = inputs("router", (32,)).observations[0]
    prices = 1.0 + np.arange(32) * 4503 * np.spacing(1.0)
    probabilities = np.full((32, 3), 1 / 3)
    current = []
    historical = []
    for scale in (1, 1024):
        rows = tuple(
            row.model_copy(update={"last_price": float(scale * price), "price_state": "observed"})
            for row, price in zip(sample_rows, prices, strict=True)
        )
        current.append(
            router_features(
                rows, probabilities, probabilities, version=RoutedFeatureVersion.STABLE_LOG_RATIOS
            )
        )
        legacy = router_features(
            rows, probabilities, probabilities, version=RoutedFeatureVersion.LOG_DIFFERENCES
        )
        expected = np.mean(np.abs(np.diff(np.log(prices * scale))) > 1e-12)
        assert legacy[0] == expected
        historical.append(legacy[0])

    np.testing.assert_array_equal(current[0], current[1])
    assert current[0][0] == 0
    assert historical[0] == 0 and historical[1] > 0


def test_router_calibration_does_not_score_unlabeled_parts_of_an_instrument() -> None:
    from regimex.backends.routed_forest import action_utilities
    from regimex.backends.routed_training import _references
    from regimex.segmentation import DecoderGrid

    rows = inputs("partial-calibration", (32,)).observations[0]
    decoder = DecoderGrid(rows, AnalysisConfig(min_duration=4, decoder_switch_penalty=0.0))
    labels = np.r_[np.ones(8, dtype=np.int64), np.full(16, -1), np.ones(8, dtype=np.int64)]
    reference = _references(labels, rows[0].instrument_id)
    temporal = np.tile([0.0, 1.0, 0.0], (32, 1))
    np.testing.assert_array_equal(
        action_utilities(reference, decoder, temporal, temporal), np.zeros(5)
    )
    with pytest.raises(ValueError, match="invalid class scores"):
        action_utilities(reference, decoder, temporal[:-1], temporal[:-1])
    with pytest.raises(ValueError, match="invalid class scores"):
        action_utilities(reference, decoder, temporal, temporal.astype(bool))
    segment = temporal.copy()
    segment[8:24] = [0.0, 0.0, 1.0]
    np.testing.assert_array_equal(
        action_utilities(reference, decoder, segment, temporal), np.zeros(5)
    )


def test_routed_grid_follows_the_fitted_experts_on_both_price_paths() -> None:
    data = inputs("reversal", (97,))
    rows = tuple(
        row.model_copy(
            update={
                "last_price": None if i < 33 else 100 + 0.1 * min(i - 33, 96 - i),
                "price_state": "unknown" if i < 33 else "observed",
            }
        )
        for i, row in enumerate(data.observations[0])
    )
    sequence = replace(data, observations=(rows,))
    scale = BlockScale(mean=(0.0,) * BLOCK_FEATURE_COUNT, scale=(1.0,) * BLOCK_FEATURE_COUNT)
    temporal, _ = fit_preprocessing(sequence)
    for version in RoutedFeatureVersion:
        expected = (
            [[33, 97]]
            if version
            in (
                RoutedFeatureVersion.LOG_DIFFERENCES,
                RoutedFeatureVersion.STABLE_LOG_RATIOS,
            )
            else [[33, 65], [65, 97]]
        )
        transform = ExpertPreprocessing(scale, temporal, version)
        for share in (False, True):
            (item,) = transform.instruments(sequence, AnalysisConfig(), share_price_series=share)
            assert item.segments.spans.tolist() == expected


def test_routed_bundles_select_their_original_segment_layout() -> None:
    assert {version.value: version.segment_version.value for version in RoutedFeatureVersion} == {
        "routed-temporal-segment/1.0": "segment-moe/1.3",
        "routed-temporal-segment/1.1": "segment-moe/1.3",
        "routed-temporal-segment/1.2": "segment-moe/1.4",
        "routed-temporal-segment/1.3": "segment-moe/1.5",
        "routed-temporal-segment/1.4": "segment-moe/1.7",
    }


@pytest.mark.parametrize(
    ("layout", "movement"),
    [("routed-temporal-segment/1.3", 4.358582), ("routed-temporal-segment/1.4", 2.6)],
)
def test_routed_segment_measurements_follow_the_fitted_price_layout(
    layout: str, movement: float
) -> None:
    data = inputs("sparse", (48,))
    trades = (6, 8, 17, 26, 32)
    last = np.maximum.accumulate([t if t in trades else 0 for t in range(48)])
    rows = tuple(
        row.model_copy(
            update={
                "last_price": float(100 * np.exp(0.001 * last[t])),
                "price_state": "observed" if t in trades else "carried",
                "trade_count": int(t in trades),
            }
        )
        for t, row in enumerate(data.observations[0])
    )
    sequence = replace(data, observations=(rows,))
    scale = BlockScale(mean=(0.0,) * BLOCK_FEATURE_COUNT, scale=(1.0,) * BLOCK_FEATURE_COUNT)
    temporal, _ = fit_preprocessing(sequence)
    transform = ExpertPreprocessing(scale, temporal, RoutedFeatureVersion(layout))
    for share in (False, True):
        (item,) = transform.instruments(sequence, AnalysisConfig(), share_price_series=share)
        assert item.segments.spans.tolist() == [[0, 48]]
        assert item.segments.contexts[0, NEIGHBOR_RADIUS, 0].item() == pytest.approx(movement)


def test_router_utility_and_checkpoint_reload(tmp_path: Path) -> None:
    data = sample()
    validation = inputs("validation", (48, 57))
    runtime = InferenceRuntime(threads=1)
    params = RoutedExpertsParameters(trees=3, max_depth=2, min_samples_leaf=1)
    backend = RoutedExpertsBackend()
    evaluated = []

    def evaluate(probabilities: DoubleArray) -> float:
        evaluated.append(probabilities.copy())
        return float(probabilities[:, 0].mean())

    fit = backend.fit(
        data,
        validation,
        parameters=params,
        policy=policy().model_copy(update={"epochs": 1}),
        analysis=AnalysisConfig(min_duration=4),
        runtime=TrainingRuntime(threads=1),
        evaluator=evaluate,
    )
    assert isinstance(fit.predictor, RoutedPredictor)
    fit_provenance = provenance(fit)
    fit_provenance = fit_provenance.model_copy(
        update={
            "training": fit_provenance.training.model_copy(
                update={"repeat_outcomes": fit.repeat_outcomes}
            )
        }
    )
    digest = backend.write_bundle(
        fit, tmp_path / "bundle", provenance=fit_provenance, analysis=fit.predictor.analysis
    )
    restored = backend.load_bundle(tmp_path / "bundle", manifest_sha256=digest, runtime=runtime)
    assert restored.feature_version == "routed-temporal-segment/1.4"
    history_path = tmp_path / "bundle/history.json"
    history = json.loads(history_path.read_bytes())
    assert history["selected_router"] == restored.forest.calibration_summary(2, params).model_dump()
    expected = fit.predictor.predict(validation, runtime=runtime)
    assert any(np.array_equal(scores, expected) for scores in evaluated)
    np.testing.assert_array_equal(restored.predict(validation, runtime=runtime), expected)
    train, _ = calibration_split(data)
    preprocessing, _ = fit_preprocessing(train.observations)
    np.testing.assert_array_equal(restored.preprocessing.temporal.mean, preprocessing.mean)
    assert expected.shape == (105, 3)
    with pytest.raises(ResourceBudgetExceeded, match="cache budget"):
        backend.load_bundle(
            tmp_path / "bundle",
            manifest_sha256=digest,
            runtime=runtime.model_copy(update={"model_cache_budget_bytes": 20}),
        )
    history["selected_router"]["trees"] += 1
    write_json(history_path, history)
    with pytest.raises(ValueError, match="summary disagrees with saved weights"):
        backend.load_bundle(
            tmp_path / "bundle", manifest_sha256=rehash(tmp_path / "bundle"), runtime=runtime
        )
    del history["selected_router"]
    write_json(history_path, history)
    manifest_path = tmp_path / "bundle/manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["feature_version"] = "routed-temporal-segment/1.0"
    write_json(manifest_path, manifest)
    previous = backend.load_bundle(
        tmp_path / "bundle", manifest_sha256=rehash(tmp_path / "bundle"), runtime=runtime
    )
    assert previous.feature_version == RoutedFeatureVersion.LOG_DIFFERENCES
    original = replace(
        fit.predictor,
        preprocessing=replace(
            fit.predictor.preprocessing, feature_version=RoutedFeatureVersion.LOG_DIFFERENCES
        ),
    )
    np.testing.assert_array_equal(
        previous.predict(validation, runtime=runtime), original.predict(validation, runtime=runtime)
    )


@pytest.mark.parametrize("version", [None, ResidualFeatureVersion.DISTINCT_PRINTS])
def test_imported_residual_restores_exact_parent_and_respects_cache_budget(
    tmp_path: Path, version: ResidualFeatureVersion | None
) -> None:
    backend = RoutedExpertsBackend()
    runtime = InferenceRuntime(threads=1)
    validation = inputs("validation", (48, 57))
    fit = backend.fit(
        sample(),
        validation,
        parameters=RoutedExpertsParameters(trees=3, max_depth=2, min_samples_leaf=1),
        policy=policy().model_copy(update={"epochs": 1}),
        analysis=AnalysisConfig(min_duration=4),
        runtime=TrainingRuntime(threads=1),
        evaluator=lambda probs: float(probs[:, 0].mean()),
    )
    parent_root = tmp_path / "parent"
    original = provenance(fit)
    parent_info = original.model_copy(
        update={
            "training": original.training.model_copy(
                update={"repeat_outcomes": fit.repeat_outcomes}
            )
        }
    )
    parent_digest = backend.write_bundle(
        fit, parent_root, provenance=parent_info, analysis=fit.predictor.analysis
    )
    parent = ModelBundle.from_manifest_bytes((parent_root / "manifest.json").read_bytes())
    seed = original.training.selected_seed
    trained = original.training.model_copy(
        update={
            "seeds": (seed,),
            "parent_models": (ParentModelEvidence.from_bundle(parent, parent_digest),),
            "repeat_outcomes": (
                RepeatOutcome(seed=seed, step=8, best_step=6, reason="epoch_limit"),
            ),
        }
    )
    epochs = tuple(
        EpochRecord(
            seed=seed,
            epoch=epoch,
            training_loss=1.0 / epoch,
            validation_segment_macro_f1=trained.validation_segment_macro_f1 if epoch == 6 else None,
        )
        for epoch in range(1, 9)
    )
    child_info = original.model_copy(
        update={
            "model_version_id": "corrected",
            "training": trained,
            "environment_sha256": content_hash({}),
        }
    )
    arrays = {
        key: np.zeros(shape, dtype=dtype) for key, (shape, dtype) in residual_array_layout().items()
    }
    arrays["residual.scale"].fill(1)
    arrays["residual.head.4.bias"][1] = 2
    source = tmp_path / "correction.npz"
    np.savez(source, allow_pickle=False, **arrays)
    receipt_path = tmp_path / "selection.json"
    weight_digest = file_digest(source)
    write_json(
        receipt_path,
        {
            "parent_manifest_sha256": parent_digest,
            "correction_sha256": weight_digest,
            "selected_epoch": 6,
            "seed": seed,
            "selected_mix": 0.5,
            "validation_segment_macro_f1": trained.validation_segment_macro_f1,
            "epochs_completed": 8,
            "optimizer": "AdamW",
            **({"residual_feature_version": version} if version is not None else {}),
        },
    )
    output = tmp_path / "bundle"

    def pack(*, history: tuple[EpochRecord, ...] = epochs, mix: float = 0.5) -> str:
        return import_residual_bundle(
            parent_root,
            source,
            output,
            parent_manifest_sha256=parent_digest,
            correction_sha256=weight_digest,
            selection_path=receipt_path,
            selection_sha256=file_digest(receipt_path),
            selected_epoch=6,
            mix=mix,
            environment={},
            provenance=child_info,
            epochs=history,
        )

    with pytest.raises(ValueError, match="selection receipt"):
        pack(history=epochs[:-1])
    with pytest.raises(ValueError, match="selection receipt"):
        pack(mix=0.25)
    original_bytes = source.read_bytes()
    source.write_bytes(b"incorrect weights")
    with pytest.raises(ValueError, match="selected digest"):
        pack()
    source.write_bytes(original_bytes)
    assert not output.exists()
    sha = pack()
    corrected = backend.load_bundle(output, manifest_sha256=sha, runtime=runtime)
    base = backend.load_bundle(parent_root, manifest_sha256=parent_digest, runtime=runtime)
    expected_version = version or ResidualFeatureVersion.PREFIX_MOMENTS
    direct = ResidualCorrection.from_arrays(arrays, mix=0.5, feature_version=expected_version)
    probabilities = base.predict(validation, runtime=runtime)
    per_instrument = np.split(probabilities, [len(validation.observations[0])])
    expected = np.concatenate(
        [
            direct.predict(rows, scores, base.analysis)
            for rows, scores in zip(validation.observations, per_instrument, strict=True)
        ]
    )
    assert not np.array_equal(expected, probabilities)
    np.testing.assert_array_equal(corrected.predict(validation, runtime=runtime), expected)
    assert base.correction is None and corrected.correction is not None
    assert corrected.correction.feature_version == expected_version
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["feature_version"] == expected_version
    manifest["feature_version"] = next(v for v in ResidualFeatureVersion if v != expected_version)
    write_json(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="price-shape features"):
        backend.load_bundle(output, manifest_sha256=rehash(output), runtime=runtime)
    manifest["feature_version"] = expected_version
    write_json(output / "manifest.json", manifest)
    sha = rehash(output)
    # A budget that fits only the original tensors must reject the correction on restore and use.
    with np.load(parent_root / "weights.npz", allow_pickle=False) as archive:
        bytes_used = sum(value.nbytes for value in archive.values()) + 16 * BLOCK_FEATURE_COUNT
    limited = InferenceRuntime(threads=1, model_cache_budget_bytes=bytes_used)
    base.check_cache(limited)
    with pytest.raises(ResourceBudgetExceeded):
        backend.load_bundle(output, manifest_sha256=sha, runtime=limited)
    with pytest.raises(ResourceBudgetExceeded):
        corrected.predict(validation, runtime=limited)
    receipt = json.loads((output / "history.json").read_bytes())
    receipt["epochs"][5]["validation_segment_macro_f1"] = None
    write_json(output / "history.json", receipt)
    with pytest.raises(ValueError, match="validation history"):
        backend.load_bundle(output, manifest_sha256=rehash(output), runtime=runtime)
    receipt["epochs"][5]["validation_segment_macro_f1"] = trained.validation_segment_macro_f1
    receipt["parent_manifest_sha256"] = "0" * 64
    write_json(output / "history.json", receipt)
    with pytest.raises(ValueError, match="fitted parent"):
        backend.load_bundle(output, manifest_sha256=rehash(output), runtime=runtime)


def test_constant_router_summary_describes_selected_repeat(monkeypatch: pytest.MonkeyPatch) -> None:
    fit_forest = UtilityForest.fit

    def fixed_utilities(
        x: DoubleArray | None,
        y: DoubleArray,
        weights: DoubleArray,
        parameters: RoutedExpertsParameters,
        seed: int,
    ) -> UtilityForest:
        assert x is None
        utilities = np.zeros_like(y)
        utilities[:, 1 if seed == 11 else 3] = 1.0
        return fit_forest(x, utilities, weights, parameters, seed)

    monkeypatch.setattr(UtilityForest, "fit", staticmethod(fixed_utilities))
    scores = iter((0.9, 0.8))
    result = RoutedExpertsBackend().fit(
        sample(),
        inputs("validation", (48,)),
        parameters=RoutedExpertsParameters(trees=3, min_samples_leaf=8),
        policy=policy().model_copy(update={"epochs": 1}),
        analysis=AnalysisConfig(min_duration=4),
        runtime=TrainingRuntime(threads=1),
        evaluator=lambda _: next(scores),
    )
    assert isinstance(result, RoutedFitResult)
    assert result.selected_seed == 11
    assert result.selected_router.model_dump() == {
        "calibration_instruments": 2,
        "trees": 3,
        "trees_with_splits": 0,
        "min_samples_leaf": 8,
        "constant_temporal_weight": 0.25,
    }


@pytest.mark.parametrize("index", range(len(MIXTURE_WEIGHTS)))
def test_constant_route_matches_full_mixture_and_skips_unused_features(
    index: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = inputs("constant-route", (24, 37))
    preprocessing, _ = fit_preprocessing(rows)
    scale = BlockScale(mean=(0.0,) * BLOCK_FEATURE_COUNT, scale=(1.0,) * BLOCK_FEATURE_COUNT)
    forest = UtilityForest.fit(
        np.zeros((1, FEATURE_COUNT)),
        np.eye(len(MIXTURE_WEIGHTS))[[index]],
        np.ones(1),
        RoutedExpertsParameters(trees=3),
        seed=11,
    )
    model = RoutedPredictor(
        SegmentExperts().eval(),
        temporal_network().eval(),
        ExpertPreprocessing(scale, preprocessing),
        forest,
        AnalysisConfig(),
    )
    runtime = InferenceRuntime(threads=1, max_batch_size=3)
    torch.set_num_threads(runtime.threads)
    weight = MIXTURE_WEIGHTS[index]
    expected = []
    for instrument in model.preprocessing.instruments(rows, model.analysis):
        segment = instrument.segment_probabilities(model.segment, runtime.max_batch_size)
        temporal = instrument.temporal_probabilities(model.temporal)
        route = router_features(instrument.rows, segment, temporal, version=model.feature_version)
        assert forest.weight(route) == weight
        expected.append((1 - weight) * segment + weight * temporal)

    def unused(*args: object, **kwargs: object) -> None:
        pytest.fail("A fixed route computed features it cannot use")

    monkeypatch.setattr(routed_experts, "router_features", unused)
    if weight == 0:
        monkeypatch.setattr(routed_experts, "prepare_observations", unused)
    elif weight == 1:
        monkeypatch.setattr(routed_experts, "segment_features_from_blocks", unused)
    np.testing.assert_array_equal(model.predict(rows, runtime=runtime), np.concatenate(expected))


def test_forest_route_and_depth_validation() -> None:
    params = RoutedExpertsParameters(trees=1, max_depth=2, min_samples_leaf=1)
    # Both leaves return equal utilities, which must select the 50/50 mixture.
    model = UtilityForest(
        np.array([0, 3]),
        np.array([1, -1, -1]),
        np.array([2, -1, -1]),
        np.array([2, -2, -2]),
        np.zeros(3),
        np.zeros((3, 5)),
    )
    model.validate(params)
    assert model.weight(np.zeros(36)) == 0.5
    summary = model.calibration_summary(2, params)
    assert summary.trees_with_splits == 1
    assert summary.constant_temporal_weight is None
    with pytest.raises(ValueError, match="topology"):
        replace(model, left=np.array([0, -1, -1])).validate(params)


def test_router_population_must_support_all_leaves_of_each_tree() -> None:
    params = RoutedExpertsParameters(trees=3, max_depth=2, min_samples_leaf=2)
    # Three distinct feature vectors each have two instruments, with unequal group weights.
    groups = np.repeat(np.arange(3), 2)
    x = np.repeat(groups[:, None], FEATURE_COUNT, axis=1).astype(np.float64)
    y = np.eye(len(MIXTURE_WEIGHTS))[groups] - 0.2
    weights = np.repeat([1.0, 0.5, 0.25], 2)
    forest = UtilityForest.fit(x, y, weights, params, seed=11)
    assert np.diff(forest.offsets).tolist() == [5, 5, 5]
    assert forest.calibration_summary(6, params).trees_with_splits == params.trees
    with pytest.raises(ValueError, match="calibration population"):
        forest.calibration_summary(5, params)


def test_numeric_weights_check_directory_and_array_layout() -> None:
    from io import BytesIO

    from regimex.backends.routed_codec import ArrayLayout, _arrays

    data = BytesIO()
    np.savez(data, scores=np.array([1.0, 0.0], dtype=np.float64))
    spec = {"scores": ArrayLayout((2,), np.dtype("float64"))}
    assert _arrays(data.getvalue(), spec, 128)["scores"].tolist() == [1, 0]
    with pytest.raises(ValueError, match="directory"):
        _arrays(data.getvalue(), {**spec, "other": spec["scores"]}, 128)
    with pytest.raises(ValueError, match="layout"):
        _arrays(data.getvalue(), {"scores": ArrayLayout((3,), np.dtype("float64"))}, 128)
    with pytest.raises(ResourceBudgetExceeded):
        _arrays(data.getvalue(), spec, 15)


def test_router_calibration_requires_aligned_expert_predictions_and_targets() -> None:
    from regimex.backends.routed_forest import action_utilities
    from regimex.backends.routed_training import _references
    from regimex.segmentation import DecoderGrid

    rows = inputs("calibrate", (32,)).observations[0]
    decoder = DecoderGrid(rows, AnalysisConfig(min_duration=4))
    scores = np.tile([0.0, 1.0, 0.0], (len(rows), 1))
    refs = _references(np.ones(len(rows), dtype=np.int64), rows[0].instrument_id)
    with pytest.raises(ValueError, match="class scores"):
        action_utilities(refs, decoder, scores[:1], scores)
    with pytest.raises(ValueError, match="instrument grid"):
        action_utilities(
            (refs[0].model_copy(update={"instrument_id": "unrelated"}),), decoder, scores, scores
        )
    with pytest.raises(ValueError, match="class scores"):
        router_features(rows, scores, scores[:1], version=RoutedFeatureVersion.EXECUTION_GRID)


def test_utility_forest_requires_finite_features_and_positive_group_weights() -> None:
    from regimex.backends.routed_forest import RouterCalibration

    parameters = RoutedExpertsParameters(trees=1, max_depth=1, min_samples_leaf=1)
    x = np.zeros((2, FEATURE_COUNT))
    y = np.zeros((2, len(MIXTURE_WEIGHTS)))
    with pytest.raises(ValueError, match="positive group weights"):
        UtilityForest.fit(x, y, np.array([1.0, -0.5]), parameters, 1)
    roots = RoutedExpertsParameters(trees=3, min_samples_leaf=2)
    with pytest.raises(ValueError, match="finite"):
        UtilityForest.fit(None, y, np.array([0.0, 1.0]), roots, 1)
    with pytest.raises(ValueError, match="finite"):
        UtilityForest.fit(np.full_like(x, 1e299), y, np.ones(2), roots, 1)
    with pytest.raises(ValueError, match="finite"):
        UtilityForest.fit(None, y, np.full(2, np.finfo(np.float64).max), roots, 1)
    model = UtilityForest.fit(x, y, np.ones(2), parameters, 1)
    for invalid in [
        np.full(FEATURE_COUNT, np.inf),
        np.full(FEATURE_COUNT, 1e299),
        np.zeros(FEATURE_COUNT - 1),
    ]:
        with pytest.raises(ValueError, match=r"feature|precision"):
            model.weight(invalid)
    with pytest.raises(ValueError, match="read-only"):
        model.left[0] = 3
    with pytest.raises(ValueError, match="split count"):
        RouterCalibration(
            calibration_instruments=2, trees=2, trees_with_splits=3, min_samples_leaf=1
        )
    with pytest.raises(ValueError, match="fixed route"):
        RouterCalibration(
            calibration_instruments=2,
            trees=2,
            trees_with_splits=0,
            min_samples_leaf=1,
            constant_temporal_weight=0.1,
        )
