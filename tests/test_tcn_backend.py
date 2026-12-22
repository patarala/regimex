"""Real TCN fitting, raw-input isolation and restricted artifact restoration."""

import hashlib
import json
import pickle
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from torch import nn

from regimex.backends.price_layout import PriceTransform
from regimex.backends.tcn import TCNBackend, TCNPredictor, fit_preprocessing, prepare_observations
from regimex.backends.tcn_layout import TemporalLayout, feature_names, trainable_parameter_count
from regimex.directions import AnalysisConfig
from regimex.exports import ExportInstrument, ExportObservation, InstrumentUnits, ModelTimeGrid
from regimex.features import FloatArray, compute_features, log_price_channels
from regimex.model_bundles import ModelBundle, ReferenceIdentity, TrainingEvidence
from regimex.model_contracts import BundleProvenance, FitResult, ObservationInputs, TrainingInputs
from regimex.model_registry import (
    FixedUpdatePolicy,
    InferenceRuntime,
    TCNParameters,
    TrainingPolicy,
    TrainingRuntime,
    tcn_descriptor,
)
from regimex.prediction_inputs import (
    PredictionInputs,
    PredictionSequenceInfo,
    PreparedPredictionInputs,
)
from regimex.resource_limits import ResourceBudgetExceeded
from regimex.storage import digest, json_bytes, write_json
from regimex.temporal import (
    TCNClassifier,
    TemporalPreprocessor,
    fit_tcn,
    predict_tcn,
    temporal_features,
    temporal_price_features,
)


def test_catalog_sizes_match_trainable_tensors() -> None:
    descriptor = tcn_descriptor()
    for size in descriptor.describe().sizes:
        settings = cast(TCNParameters, descriptor.validate_parameters(size.parameters))
        model = TCNClassifier(
            len(feature_names(settings.side_slopes)),
            settings.channels,
            settings.dropout,
            settings.dilations,
        )
        assert size.trainable_parameters == sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
    custom = TCNParameters(channels=7, side_slopes=True, dilations=(1, 3, 5))
    model = TCNClassifier(
        len(feature_names(True)), custom.channels, custom.dropout, custom.dilations
    )
    assert trainable_parameter_count(custom) == sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )


def inputs(prefix: str, lengths: tuple[int, ...] = (24, 32, 28)) -> ObservationInputs:
    info = tuple(
        PredictionSequenceInfo(
            experiment_id=f"{prefix}-{index}", instrument_id="A/Q", step_count=length
        )
        for index, length in enumerate(lengths)
    )
    rows = tuple(
        tuple(
            ExportObservation(
                instrument_id="A/Q",
                step=step,
                last_price=None
                if step % 13 == 0
                else float(100 * np.exp((0, 0.002, -0.002)[index % 3] * step)),
                trade_count=None,
                trade_volume=None,
                buy_order_count=None,
                buy_order_volume=None,
                sell_order_count=0,
                sell_order_volume=0.0,
                best_bid=None,
                best_ask=None,
                price_state="unknown" if step % 13 == 0 else "observed",
                bid_state="unknown",
                ask_state="unknown",
            )
            for step in range(length)
        )
        for index, length in enumerate(lengths)
    )
    grids = tuple(
        ModelTimeGrid(
            origin=4.0,
            unit="model-second",
            bin_width=2.0,
            completed_horizon=4.0 + 2 * length,
            step_count=length,
            interval_bounds="[start,stop)",
            terminal_bin="full_bins_only",
        )
        for length in lengths
    )
    instruments = tuple(
        ExportInstrument(
            instrument_id="A/Q",
            base_asset="A",
            quote_asset="Q",
            initial_price=100.0,
            units=InstrumentUnits(
                price_unit="quote_asset_per_base_asset",
                volume_unit="base_asset",
                price_decimal_places=8,
                volume_decimal_places=8,
            ),
        )
        for _ in lengths
    )
    return ObservationInputs(info, rows, grids, instruments)


def raw(inputs: ObservationInputs) -> PredictionInputs:
    return PredictionInputs(
        np.concatenate([compute_features(rows) for rows in inputs.observations]),
        np.r_[0, np.cumsum([info.step_count for info in inputs.info])].astype(np.int64),
        inputs.info,
    )


def policy() -> TrainingPolicy:
    return TrainingPolicy(
        optimizer="adamw", seeds=(11, 23), epochs=3, batch_size=3, validation_interval=1
    )


def fit(
    *,
    analysis: AnalysisConfig | None = None,
    side_slopes: bool = False,
    layout: TemporalLayout = TemporalLayout.STABLE_LOG_RATIOS,
    fit_policy: TrainingPolicy | FixedUpdatePolicy | None = None,
) -> tuple[TCNBackend, FitResult, ObservationInputs]:
    backend = TCNBackend()
    training, validation = inputs("train"), inputs("validation")
    targets = np.repeat(np.arange(3), (24, 32, 28)).astype(np.int64)
    targets[::11] = -1
    fitted = backend.fit(
        TrainingInputs(training, targets),
        validation,
        parameters=TCNParameters(channels=4, side_slopes=side_slopes),
        policy=fit_policy or policy(),
        analysis=analysis or AnalysisConfig(min_duration=4),
        runtime=TrainingRuntime(threads=1),
        evaluator=lambda probabilities: float(probabilities[:, 0].mean()),
        layout=layout,
    )
    return backend, fitted, validation


def provenance(result: FitResult) -> BundleProvenance:
    reference = ReferenceIdentity(
        reference_set_id="fixture-reference",
        kind="automatic",
        policy="fixture/1.0",
        content_sha256="1" * 64,
        direction_semantics_sha256="2" * 64,
    )
    return BundleProvenance(
        model_version_id="fixture-tcn",
        analysis_profile="fixture-profile",
        analysis_profile_sha256=hashlib.sha256(
            json_bytes(result.predictor.analysis.model_dump(mode="json"))
        ).hexdigest(),
        training=TrainingEvidence(
            run_id="fixture-run",
            dataset_sha256="3" * 64,
            split_manifest_sha256="4" * 64,
            labels=reference,
            validation_references=reference,
            seeds=policy().seeds,
            selected_seed=result.selected_seed,
            selection_metric="decoded_segment_macro_f1/iou-0.50",
            validation_segment_macro_f1=result.validation_score,
        ),
        build_id="fixture-build",
        environment_sha256=hashlib.sha256(json_bytes(result.environment)).hexdigest(),
    )


def bundle(
    tmp_path: Path, *, analysis: AnalysisConfig | None = None
) -> tuple[TCNBackend, FitResult, ObservationInputs, str]:
    backend, result, validation = fit(analysis=analysis)
    sha = backend.write_bundle(
        result,
        tmp_path / "bundle",
        provenance=provenance(result),
        analysis=result.predictor.analysis,
    )
    return backend, result, validation, sha


def rehash(root: Path) -> str:
    manifest = ModelBundle.model_validate_json((root / "manifest.json").read_bytes())
    updated = manifest.model_copy(
        update={
            "members": tuple(
                member.model_copy(
                    update={
                        "size_bytes": (root / member.path).stat().st_size,
                        "sha256": digest(root / member.path),
                    }
                )
                for member in manifest.members
            ),
        }
    )
    write_json(root / "manifest.json", updated.model_dump(mode="json"))
    return digest(root / "manifest.json")


def test_backend_matches_scientific_fit_and_training_only_preprocessing() -> None:
    _, result, validation = fit()
    predictor = cast(TCNPredictor, result.predictor)
    training = inputs("train")
    numeric = raw(training)
    values = temporal_features(numeric)
    preprocessing = TemporalPreprocessor.fit(values)
    targets = np.repeat(np.arange(3), (24, 32, 28)).astype(np.int64)
    targets[::11] = -1

    def prepared(inputs: ObservationInputs) -> PreparedPredictionInputs:
        numeric = raw(inputs)
        return PreparedPredictionInputs(
            preprocessing.transform(temporal_features(numeric)),
            numeric.offsets,
            inputs.info,
        )

    expected, history, selected_seed = fit_tcn(
        prepared(training),
        targets,
        prepared(validation),
        parameters=TCNParameters(channels=4),
        policy=policy(),
        runtime=TrainingRuntime(threads=1),
        scorer=lambda probabilities: float(probabilities[:, 0].mean()),
    )
    np.testing.assert_array_equal(predictor.preprocessor.mean, preprocessing.mean)
    for name, tensor in expected.state_dict().items():
        torch.testing.assert_close(predictor.model.state_dict()[name], tensor, rtol=0, atol=0)
    np.testing.assert_array_equal(
        predictor.predict(validation, runtime=InferenceRuntime(threads=1)),
        predict_tcn(expected, prepared(validation)),
    )
    assert result.history == tuple(history) and result.selected_seed == selected_seed
    old_mean = predictor.preprocessor.mean.copy()
    predictor.predict(inputs("other", (8, 12, 7)), runtime=InferenceRuntime(threads=1))
    np.testing.assert_array_equal(predictor.preprocessor.mean, old_mean)


_LAYOUTS = (
    (0, TemporalLayout.PREFIX_MOMENTS),
    (1, TemporalLayout.CENTERED_REGRESSION),
    (2, TemporalLayout.STABLE_LOG_RATIOS),
)


@pytest.mark.parametrize("side_slopes", [False, True])
@pytest.mark.parametrize(("minor", "layout"), _LAYOUTS)
def test_fitted_layout_replays_the_original_price_and_regression_rules(
    minor: int, layout: TemporalLayout, side_slopes: bool
) -> None:
    data = inputs("drift", (64,))
    rows = tuple(
        row.model_copy(update={"last_price": 100 * (1 + 1e-14 * row.step)})
        if row.last_price is not None
        else row
        for row in data.observations[0]
    )
    data = replace(data, observations=(rows,))
    expected = temporal_price_features(
        log_price_channels(
            rows,
            price_transform=PriceTransform.LOG_DIFFERENCES
            if minor < 2
            else PriceTransform.STABLE_RATIOS,
        ),
        side_slopes=side_slopes,
        layout=layout,
    )
    pre, training = fit_preprocessing(data, side_slopes=side_slopes, layout=layout)
    assert pre.layout is layout
    np.testing.assert_array_equal(training.values, pre.transform(expected))
    replay = prepare_observations(data, pre, side_slopes=side_slopes)
    np.testing.assert_array_equal(replay.values, training.values)


def test_layout_rejects_unknown_versions() -> None:
    with pytest.raises(ValueError, match="feature version"):
        TemporalLayout.from_version("temporal-price-shape/1.3", side_slopes=False)


@pytest.mark.parametrize("side_slopes", [False, True])
@pytest.mark.parametrize(("minor", "layout"), _LAYOUTS)
@pytest.mark.parametrize("fixed", [False, True])
def test_feature_layout_is_bound_to_the_manifest(
    tmp_path: Path, side_slopes: bool, minor: int, layout: TemporalLayout, fixed: bool
) -> None:
    settings = (
        FixedUpdatePolicy(seeds=(11, 23), updates=1, validation_updates=(1,)) if fixed else policy()
    )
    backend, result, observations = fit(side_slopes=side_slopes, layout=layout, fit_policy=settings)
    path = tmp_path / "model"
    sha = backend.write_bundle(
        result, path, provenance=provenance(result), analysis=result.predictor.analysis
    )
    expected = result.predictor.predict(observations, runtime=InferenceRuntime(threads=1))
    manifest = json.loads((path / "manifest.json").read_bytes())
    assert manifest["feature_version"] == f"temporal-price-shape/{2 if side_slopes else 1}.{minor}"
    config_path = path / "configuration.json"
    config = json.loads(config_path.read_bytes())
    assert len(config["feature_names"]) == (58 if side_slopes else 50)
    if not side_slopes:
        # The existing published bundles predate the optional feature setting.
        del config["parameters"]["side_slopes"]
        write_json(config_path, config)
        sha = rehash(path)
    restored = backend.load_bundle(path, manifest_sha256=sha, runtime=InferenceRuntime(threads=1))
    assert restored.preprocessor.layout is layout
    np.testing.assert_array_equal(
        restored.predict(observations, runtime=InferenceRuntime(threads=1)), expected
    )
    config["parameters"]["side_slopes"] = not side_slopes
    write_json(config_path, config)
    with pytest.raises(ValueError, match="configuration and manifest"):
        backend.load_bundle(path, manifest_sha256=rehash(path), runtime=InferenceRuntime())


def test_feature_preparation_respects_the_inference_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, fitted, validation = fit()
    predictor = cast(TCNPredictor, fitted.predictor)
    runtime = InferenceRuntime(threads=1, max_batch_size=2)
    original = TemporalPreprocessor.transform
    batch_rows: list[int] = []

    def transform(preprocessing: TemporalPreprocessor, values: FloatArray) -> FloatArray:
        batch_rows.append(len(values))
        return original(preprocessing, values)

    monkeypatch.setattr(TemporalPreprocessor, "transform", transform)
    probabilities = predictor.predict(validation, runtime=runtime)
    assert batch_rows == [
        sum(info.step_count for info in validation.info[:2]),
        validation.info[2].step_count,
    ]
    assert probabilities.shape == (validation.row_count, 3)


def test_predictions_preserve_grid_and_ignore_activity_and_other_instruments() -> None:
    _, result, validation = fit()
    expected = result.predictor.predict(validation, runtime=InferenceRuntime(threads=1))
    altered = replace(
        validation,
        observations=tuple(
            tuple(
                row.model_copy(update={"trade_count": 20, "buy_order_volume": 123.0})
                for row in rows
            )
            for rows in validation.observations
        ),
    )
    np.testing.assert_array_equal(
        result.predictor.predict(altered, runtime=InferenceRuntime(threads=1)), expected
    )
    separate = [
        result.predictor.predict(
            ObservationInputs(
                (info,),
                (validation.observations[index],),
                (validation.time_grids[index],),
                (validation.instruments[index],),
            ),
            runtime=InferenceRuntime(threads=1, max_batch_size=1),
        )
        for index, info in enumerate(validation.info)
    ]
    assert expected.dtype == np.float64 and expected.shape == (validation.row_count, 3)
    np.testing.assert_allclose(np.concatenate(separate), expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(expected.sum(axis=1), 1, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "analysis", [AnalysisConfig(version="2.0", min_duration=4), AnalysisConfig(min_duration=4)]
)
def test_restricted_reload_is_exact_and_uses_independent_inference_runtime(
    tmp_path: Path, analysis: AnalysisConfig
) -> None:
    backend, fitted, validation, sha = bundle(tmp_path, analysis=analysis)
    training_threads = cast(TCNPredictor, fitted.predictor).configuration.training_runtime.threads
    runtime = InferenceRuntime(threads=2, max_batch_size=2)
    expected = fitted.predictor.predict(validation, runtime=runtime)
    torch.manual_seed(99)
    prior_rng = torch.random.get_rng_state().clone()
    restored = backend.load_bundle(tmp_path / "bundle", manifest_sha256=sha, runtime=runtime)
    assert restored.analysis == analysis
    configuration = restored.configuration
    assert restored.implementation_version == "0.2.0"
    assert configuration.codec_version == "temporal-tcn/2.0"
    assert configuration.loss_version == "direction-cross-entropy/2.0"
    assert configuration.smoothing_scope == "equal_adjacent_targets"
    assert configuration.boundary_weight_radius == 4
    assert configuration.boundary_weight_multiplier == 2
    assert torch.get_num_threads() == 2 and training_threads == 1
    assert torch.equal(torch.random.get_rng_state(), prior_rng)
    np.testing.assert_array_equal(restored.predict(validation, runtime=runtime), expected)


@pytest.mark.parametrize(
    ("field", "incompatible"),
    [
        ("loss_version", None),
        ("smoothing_scope", None),
        ("boundary_weight_radius", None),
        ("boundary_weight_multiplier", None),
        ("codec_version", "temporal-tcn/1.0"),
        ("loss_version", "direction-cross-entropy/1.0"),
        ("smoothing_scope", "all_adjacent_targets"),
        ("boundary_weight_radius", 3),
        ("boundary_weight_multiplier", 3),
    ],
)
def test_rejects_missing_or_incompatible_training_loss_metadata(
    tmp_path: Path, field: str, incompatible: str | int | None
) -> None:
    backend, _, _, _ = bundle(tmp_path)
    root = tmp_path / "bundle"
    path = root / "configuration.json"
    configuration = json.loads(path.read_bytes())
    if incompatible is None:
        del configuration[field]
    else:
        configuration[field] = incompatible
    write_json(path, configuration)
    with pytest.raises(ValueError, match="TCN"):
        backend.load_bundle(root, manifest_sha256=rehash(root), runtime=InferenceRuntime(threads=1))


def test_fresh_process_reload_needs_no_sklearn_or_fitting(tmp_path: Path) -> None:
    _, fitted, validation, sha = bundle(tmp_path)
    expected = fitted.predictor.predict(validation, runtime=InferenceRuntime(threads=1))
    np.save(tmp_path / "expected.npy", expected)
    write_json(
        tmp_path / "observations.json",
        {
            "info": [info.model_dump(mode="json") for info in validation.info],
            "observations": [
                [row.model_dump(mode="json") for row in rows] for rows in validation.observations
            ],
            "time_grids": [grid.model_dump(mode="json") for grid in validation.time_grids],
            "instruments": [
                instrument.model_dump(mode="json") for instrument in validation.instruments
            ],
        },
    )
    script = """
import builtins
import json
import sys
from pathlib import Path
original_import = builtins.__import__
def no_sklearn(name, *args, **kwargs):
    if name.split('.')[0] == 'sklearn':
        raise AssertionError('inference imported scikit-learn')
    return original_import(name, *args, **kwargs)
builtins.__import__ = no_sklearn
import numpy as np
import torch
from regimex.backends.tcn import TCNBackend
from regimex.model_contracts import ObservationInputs
from regimex.model_registry import InferenceRuntime
from regimex.temporal import TemporalPreprocessor
from regimex.prediction_inputs import PredictionSequenceInfo
from regimex.exports import ExportObservation, ModelTimeGrid, ExportInstrument
def forbidden(*args, **kwargs):
    raise AssertionError('restoration or prediction attempted fitting')
TemporalPreprocessor.fit = forbidden
root = Path(sys.argv[1])
value = json.loads((root / 'observations.json').read_text())
inputs = ObservationInputs(
    tuple(PredictionSequenceInfo.model_validate_json(json.dumps(x)) for x in value['info']),
    tuple(
        tuple(ExportObservation.model_validate_json(json.dumps(x)) for x in rows)
        for rows in value['observations']
    ),
    tuple(ModelTimeGrid.model_validate_json(json.dumps(x)) for x in value['time_grids']),
    tuple(ExportInstrument.model_validate_json(json.dumps(x)) for x in value['instruments']),
)
runtime = InferenceRuntime(threads=1)
predictor = TCNBackend().load_bundle(root / 'bundle', manifest_sha256=sys.argv[2], runtime=runtime)
torch.set_deterministic_debug_mode('warn')
np.testing.assert_array_equal(
    predictor.predict(inputs, runtime=runtime), np.load(root / 'expected.npy')
)
assert torch.are_deterministic_algorithms_enabled()
assert not torch.is_deterministic_algorithms_warn_only_enabled()
assert 'torch._inductor' not in sys.modules
assert not any(name.split('.')[0] == 'sklearn' for name in sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), sha],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("change", ["dtype", "shape", "nan", "missing", "extra"])
def test_rejects_incompatible_weight_state(tmp_path: Path, change: str) -> None:
    backend, _, _, _ = bundle(tmp_path)
    root = tmp_path / "bundle"
    state = torch.load(root / "weights.pt", weights_only=True, map_location="cpu")
    first = next(iter(state))
    if change == "dtype":
        state[first] = state[first].to(torch.float64)
    elif change == "shape":
        state[first] = state[first].reshape(-1)
    elif change == "nan":
        state[first].reshape(-1)[0] = float("nan")
    elif change == "missing":
        state.pop(first)
    else:
        state["unexpected"] = torch.zeros(1)
    torch.save(state, root / "weights.pt")
    sha = rehash(root)
    with pytest.raises(ValueError, match=r"TCN|restricted"):
        backend.load_bundle(root, manifest_sha256=sha, runtime=InferenceRuntime(threads=1))


@pytest.mark.parametrize("change", ["scale", "mask", "dtype", "shape", "extra"])
def test_rejects_incompatible_preprocessing(tmp_path: Path, change: str) -> None:
    backend, _, _, _ = bundle(tmp_path)
    root = tmp_path / "bundle"
    with np.load(root / "preprocessing.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    if change == "scale":
        arrays["scale"][0] = 0
    elif change == "mask":
        arrays["mean"][-1] = 1
    elif change == "dtype":
        arrays["mean"] = arrays["mean"].astype(np.float32)
    elif change == "shape":
        arrays["mean"] = arrays["mean"][:-1]
    else:
        arrays["extra"] = np.zeros(1)
    np.savez(root / "preprocessing.npz", **arrays)
    with pytest.raises(ValueError, match="TCN"):
        backend.load_bundle(root, manifest_sha256=rehash(root), runtime=InferenceRuntime(threads=1))


@pytest.mark.parametrize("member", ["configuration", "validation", "history"])
def test_rejects_cross_field_codec_provenance(tmp_path: Path, member: str) -> None:
    backend, _, _, _ = bundle(tmp_path)
    root = tmp_path / "bundle"
    path = root / f"{member}.json"
    data = json.loads(path.read_bytes())
    if member == "configuration":
        data["parameters"]["dilations"] = [1, 2]
    elif member == "validation":
        data["selected_epoch"] = 1000
    else:
        data["epochs"][0]["seed"] = 999
    write_json(path, data)
    with pytest.raises(ValueError, match="TCN"):
        backend.load_bundle(root, manifest_sha256=rehash(root), runtime=InferenceRuntime(threads=1))


def test_rejects_repeat_outcome_that_disagrees_with_the_saved_scores(tmp_path: Path) -> None:
    backend, result, _, _ = bundle(tmp_path)
    root = tmp_path / "bundle"
    path = root / "manifest.json"
    manifest = json.loads(path.read_bytes())
    outcomes = [row.model_dump(mode="json") for row in result.repeat_outcomes]
    outcomes[0]["best_step"] = 2 if outcomes[0]["best_step"] == 1 else 1
    manifest["training"]["repeat_outcomes"] = outcomes
    write_json(path, manifest)
    with pytest.raises(ValueError, match="repeat outcomes"):
        backend.load_bundle(root, manifest_sha256=digest(path), runtime=InferenceRuntime(threads=1))


def test_custom_dilations_are_used_and_survive_reload(tmp_path: Path) -> None:
    training, validation = inputs("train"), inputs("validation")
    backend = TCNBackend()
    fitted = backend.fit(
        TrainingInputs(training, np.repeat(np.arange(3), (24, 32, 28)).astype(np.int64)),
        validation,
        parameters=TCNParameters(channels=4, dilations=(1, 3), dropout=0.0),
        policy=policy(),
        analysis=AnalysisConfig(),
        runtime=TrainingRuntime(threads=1),
        evaluator=lambda probabilities: float(probabilities[:, 0].mean()),
    )
    model = cast(TCNPredictor, fitted.predictor).model
    assert len(model.blocks) == 2
    assert [cast(nn.Conv1d, block.conv).dilation for block in model.blocks] == [(1,), (3,)]
    sha = backend.write_bundle(
        fitted,
        tmp_path / "custom",
        provenance=provenance(fitted),
        analysis=fitted.predictor.analysis,
    )
    restored = backend.load_bundle(
        tmp_path / "custom", manifest_sha256=sha, runtime=InferenceRuntime(threads=1)
    )
    np.testing.assert_array_equal(
        restored.predict(validation, runtime=InferenceRuntime(threads=1)),
        fitted.predictor.predict(validation, runtime=InferenceRuntime(threads=1)),
    )


def test_rejects_missing_classes_overlap_ignored_optimizer_and_resource_limits() -> None:
    training, validation = inputs("train"), inputs("validation")
    targets = np.repeat(np.arange(3), (24, 32, 28)).astype(np.int64)

    def run(
        *,
        train: TrainingInputs | None = None,
        valid: ObservationInputs = validation,
        settings: TrainingPolicy | None = None,
        runtime: TrainingRuntime | None = None,
    ) -> None:
        TCNBackend().fit(
            train or TrainingInputs(training, targets),
            valid,
            parameters=TCNParameters(channels=4),
            policy=settings or policy(),
            analysis=AnalysisConfig(),
            runtime=runtime or TrainingRuntime(threads=1),
            evaluator=lambda probabilities: 0.5,
        )

    with pytest.raises(ValueError, match="three"):
        run(train=TrainingInputs(training, np.zeros(len(targets), dtype=np.int64)))
    with pytest.raises(ValueError, match="disjoint"):
        run(valid=training)
    with pytest.raises(ValueError, match="AdamW"):
        run(settings=TrainingPolicy(optimizer="lbfgs", seeds=(11,)))
    with pytest.raises(ValueError, match="32 search"):
        run(settings=TrainingPolicy(optimizer="adamw", seeds=tuple(range(33))))
    with pytest.raises(ResourceBudgetExceeded, match="memory budget"):
        run(runtime=TrainingRuntime(memory_budget_bytes=1))


@pytest.mark.parametrize(
    ("training_lengths", "validation_lengths"),
    [((8, 8, 8), (512,) * 4), ((128, 128, 128), (128,) * 16)],
)
def test_validation_length_and_batch_are_checked_before_feature_allocation(
    monkeypatch: pytest.MonkeyPatch,
    training_lengths: tuple[int, ...],
    validation_lengths: tuple[int, ...],
) -> None:
    import regimex.backends.tcn as tcn

    training = inputs("train", training_lengths)
    validation = inputs("validation", validation_lengths)
    targets = np.repeat(np.arange(3), training_lengths).astype(np.int64)

    def forbidden_features(observations: ObservationInputs) -> PredictionInputs:
        pytest.fail("over-budget validation reached feature allocation")

    monkeypatch.setattr(tcn, "_feature_inputs", forbidden_features)
    with pytest.raises(ResourceBudgetExceeded, match="memory budget"):
        TCNBackend().fit(
            TrainingInputs(training, targets),
            validation,
            parameters=TCNParameters(channels=48),
            policy=TrainingPolicy(optimizer="adamw", seeds=(11,), batch_size=1),
            analysis=AnalysisConfig(),
            runtime=TrainingRuntime(memory_budget_bytes=32 * 1024**2),
            evaluator=lambda _: 0.5,
        )


@pytest.mark.parametrize(
    "settings",
    [
        TrainingPolicy(optimizer="adamw", seeds=(11,), epochs=1, batch_size=3),
        FixedUpdatePolicy(seeds=(11,), updates=1, validation_updates=(1,), batch_size=3),
    ],
    ids=["epochs", "updates"],
)
def test_single_long_sequence_in_last_validation_batch_fits_within_budget(
    settings: TrainingPolicy | FixedUpdatePolicy,
) -> None:
    training_lengths = (24, 32, 28)
    targets = np.repeat(np.arange(3, dtype=np.int64), training_lengths)
    train = TrainingInputs(inputs("train", training_lengths), targets)
    validation = inputs("validation", (32,) * 16 + (2048,))

    def fit_with_budget(mib: int) -> FitResult:
        return TCNBackend().fit(
            train,
            validation,
            parameters=TCNParameters(channels=32, dilations=(1, 2, 4, 8), dropout=0),
            policy=settings,
            analysis=AnalysisConfig(min_duration=4),
            runtime=TrainingRuntime(threads=1, memory_budget_bytes=mib * 1024**2),
            evaluator=lambda probabilities: float(probabilities[:, 0].mean()),
        )

    constrained = fit_with_budget(32)
    reference = fit_with_budget(512)
    assert constrained.history == reference.history
    weights = cast(TCNPredictor, constrained.predictor).model.state_dict()
    expected = cast(TCNPredictor, reference.predictor).model.state_dict()
    assert weights.keys() == expected.keys()
    for name, tensor in weights.items():
        assert torch.equal(tensor, expected[name])


def test_time_budget_and_inference_cache_budget_fail_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, fitted, validation, sha = bundle(tmp_path)
    with pytest.raises(ResourceBudgetExceeded, match="cache budget"):
        backend.load_bundle(
            tmp_path / "bundle",
            manifest_sha256=sha,
            runtime=InferenceRuntime(model_cache_budget_bytes=1),
        )
    with pytest.raises(ResourceBudgetExceeded, match="cache budget"):
        fitted.predictor.predict(validation, runtime=InferenceRuntime(model_cache_budget_bytes=1))
    clock = iter((0.0, 2.0))
    monkeypatch.setattr("regimex.backends.tcn.time", SimpleNamespace(monotonic=clock.__next__))
    with pytest.raises(ResourceBudgetExceeded, match="time budget"):
        backend.fit(
            TrainingInputs(inputs("train"), np.repeat(np.arange(3), (24, 32, 28)).astype(np.int64)),
            validation,
            parameters=TCNParameters(channels=4),
            policy=policy(),
            analysis=AnalysisConfig(),
            runtime=TrainingRuntime(time_budget_seconds=1),
            evaluator=lambda probabilities: 0.5,
        )


@pytest.mark.parametrize("completed_series", (1, 4), ids=["training", "validation"])
def test_feature_preparation_stops_at_the_deadline(
    completed_series: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    import regimex.backends.tcn as tcn

    extracted = 0

    def extract(channels: FloatArray, *, side_slopes: bool, layout: TemporalLayout) -> FloatArray:
        nonlocal extracted
        extracted += 1
        return temporal_price_features(channels, side_slopes=side_slopes, layout=layout)

    monkeypatch.setattr(tcn, "temporal_price_features", extract)
    clock = SimpleNamespace(monotonic=lambda: 1.0 if extracted >= completed_series else 0.0)
    monkeypatch.setattr(tcn, "time", clock)
    training = TrainingInputs(
        inputs("train"), np.repeat(np.arange(3), (24, 32, 28)).astype(np.int64)
    )
    with pytest.raises(ResourceBudgetExceeded, match="time budget"):
        TCNBackend().fit(
            training,
            inputs("validation"),
            parameters=TCNParameters(channels=4),
            policy=policy(),
            analysis=AnalysisConfig(),
            runtime=TrainingRuntime(time_budget_seconds=1),
            evaluator=lambda _: pytest.fail("training started after the deadline"),
        )
    assert extracted == completed_series


def test_rejects_compressed_or_duplicate_weights_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend, _, _, _ = bundle(tmp_path)
    root = tmp_path / "bundle"
    with zipfile.ZipFile(root / "weights.pt") as archive:
        contents = {item.filename: archive.read(item) for item in archive.infolist()}
    with zipfile.ZipFile(root / "weights.pt", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("incompatible archive reached torch.load")

    monkeypatch.setattr(torch, "load", forbidden)
    with pytest.raises(ValueError, match="archive"):
        backend.load_bundle(root, manifest_sha256=rehash(root), runtime=InferenceRuntime(threads=1))


def test_restricted_weight_loader_rejects_executable_pickle_without_running_it(
    tmp_path: Path,
) -> None:
    backend, _, _, _ = bundle(tmp_path)
    root = tmp_path / "bundle"
    sentinel = tmp_path / "executed"

    class ExecutablePayload:
        def __reduce__(self) -> tuple[object, tuple[str]]:
            return eval, (f"open({str(sentinel)!r}, 'w').write('unsafe')",)

    with zipfile.ZipFile(root / "weights.pt") as archive:
        contents = {item.filename: archive.read(item) for item in archive.infolist()}
    name = next(name for name in contents if name.endswith("/data.pkl"))
    contents[name] = pickle.dumps(ExecutablePayload(), protocol=2)
    with zipfile.ZipFile(root / "weights.pt", "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="restricted TCN"):
        backend.load_bundle(root, manifest_sha256=rehash(root), runtime=InferenceRuntime(threads=1))
    assert not sentinel.exists()
