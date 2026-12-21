"""Inference boundaries preserve observations and exclude supervision metadata."""

import hashlib
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, cast

import pytest

np = pytest.importorskip("numpy")

from regimex.contracts import Observation
from regimex.exports import ExportObservation, SnapshotValidation, load_export_v2
from regimex.features import FEATURE_NAMES, NUMERIC_NAMES, compute_features
from regimex.model_contracts import (
    ObservationInputs,
    TrainingInputs,
    require_observation_inputs,
)
from regimex.prediction_inputs import (
    PredictionInputs,
    PredictionSequenceInfo,
    PreparedPredictionInputs,
)


def fixed_inputs() -> PredictionInputs:
    parts = []
    lengths = (7, 11)
    for index, length in enumerate(lengths):
        rows = tuple(
            Observation(
                instrument_id="A/Q",
                step=step,
                last_price=None if step == 2 else 100.0 + index * 20 + step / 10,
                trade_count=0 if step == 0 else 1,
                trade_volume=0.0 if step == 0 else 0.125,
                buy_order_count=None,
                buy_order_volume=None,
                sell_order_count=0,
                sell_order_volume=0.0,
                best_bid=None,
                best_ask=None,
            )
            for step in range(length)
        )
        parts.append(compute_features(rows))
    return PredictionInputs(
        values=np.concatenate(parts),
        offsets=np.array([0, lengths[0], sum(lengths)], dtype=np.int64),
        info=tuple(
            PredictionSequenceInfo(
                experiment_id=f"input-{index}", instrument_id="A/Q", step_count=length
            )
            for index, length in enumerate(lengths)
        ),
    )


def fixed_observations() -> ObservationInputs:
    export = load_export_v2(Path(__file__).parent / "fixtures" / "experiment-v2.json")
    return ObservationInputs(
        info=(
            PredictionSequenceInfo(
                experiment_id=export.source.snapshot_id,
                instrument_id=export.instruments[0].instrument_id,
                step_count=export.time_grid.step_count,
            ),
        ),
        observations=(export.observations,),
        time_grids=(export.time_grid,),
        instruments=export.instruments,
    )


def test_inference_contracts_have_no_targets_references_seeds_or_generator_configuration() -> None:
    raw = fixed_inputs()
    assert {field.name for field in fields(raw)} == {"values", "offsets", "info"}
    assert set(type(raw.info[0]).model_fields) == {"experiment_id", "instrument_id", "step_count"}
    observations = fixed_observations()
    assert {field.name for field in fields(observations)} == {
        "info",
        "observations",
        "time_grids",
        "instruments",
    }
    for container in (raw, observations):
        assert not hasattr(container, "targets")
        assert not hasattr(container, "references")
        assert not hasattr(container, "seed")
        assert not hasattr(container, "generator")


def test_reopened_worker_rows_match_and_copies_still_validate_every_field() -> None:
    raw = (Path(__file__).parent / "fixtures" / "experiment-v2.json").read_bytes()
    export, inputs = ObservationInputs._from_worker_snapshot(
        raw, size_bytes=len(raw), object_sha256=hashlib.sha256(raw).hexdigest()
    )
    assert inputs == ObservationInputs.from_exports(((export.content_sha256, export),))
    rows = inputs.observations[0]
    invalid = rows[0].model_copy(update={"trade_count": -1})
    with pytest.raises(ValueError, match="trade_count"):
        replace(inputs, observations=((invalid, *rows[1:]),))


def test_prediction_guard_covers_every_scalar_in_the_original_order() -> None:
    from regimex.application.prediction_guard import guard_verified_inputs
    from regimex.exports import parse_snapshot_upload

    raw = (Path(__file__).parent / "fixtures" / "experiment-v2.json").read_bytes()
    _, canonical = parse_snapshot_upload(raw)
    for data in (raw, canonical):
        export, inputs = ObservationInputs._from_worker_snapshot(
            data, size_bytes=len(data), object_sha256=hashlib.sha256(data).hexdigest()
        )
        for row in export.observations:
            for name in ExportObservation.model_fields:
                before = getattr(row, name)
                assert type(before) in (str, int, float, type(None))
                if type(before) is int and before in (0, 1):
                    replacement: object = bool(before)
                elif type(before) is float and before == 0:
                    replacement = -0.0
                else:
                    replacement = 0 if before is None else None
                with (
                    pytest.raises(ValueError, match="predictor modified"),
                    guard_verified_inputs(export, inputs),
                ):
                    object.__setattr__(row, name, replacement)
                object.__setattr__(row, name, before)
        with guard_verified_inputs(export, inputs):
            assert inputs.observations[0] == export.observations


@pytest.mark.parametrize("damage", ["units", "reordered", "truncated", "missing_field"])
def test_prediction_guard_rejects_row_and_metadata_changes(damage: str) -> None:
    from regimex.application.prediction_guard import guard_verified_inputs

    export = load_export_v2(Path(__file__).parent / "fixtures" / "experiment-v2.json")
    inputs = ObservationInputs.from_exports(((export.content_sha256, export),))
    with (
        pytest.raises(ValueError, match="predictor modified"),
        guard_verified_inputs(export, inputs),
    ):
        if damage == "units":
            object.__setattr__(inputs.instruments[0].units, "price_decimal_places", 3)
        elif damage == "reordered":
            object.__setattr__(export, "observations", export.observations[::-1])
        elif damage == "truncated":
            object.__setattr__(export, "observations", export.observations[:-1])
        else:
            object.__delattr__(inputs.observations[0][0], "trade_count")


def test_grouping_reuses_only_the_checked_export_and_preserves_selection_order() -> None:
    from unittest.mock import patch

    checks = SnapshotValidation()
    export = checks.parse((Path(__file__).parent / "fixtures" / "experiment-v2.json").read_bytes())
    items = (("first", export), ("second", export))
    expected = ObservationInputs.from_exports(items[::-1])
    with patch.object(
        ExportObservation, "model_validate", wraps=ExportObservation.model_validate
    ) as parse:
        inputs = ObservationInputs.from_exports(iter(items), validation=checks)
        assert inputs.select_sequences([1, 0]) == expected
        assert parse.call_count == 0
        ObservationInputs.from_exports(items[:1], validation=SnapshotValidation())
        assert parse.call_count == len(export.observations)

    invalid = export.observations[0].model_copy(update={"trade_count": -1})
    rows = (invalid, *export.observations[1:])
    copy = export.model_copy(update={"observations": rows})
    with pytest.raises(ValueError, match="trade_count"):
        ObservationInputs.from_exports((items[0], ("wrong", copy)), validation=checks)
    with pytest.raises(ValueError, match="trade_count"):
        replace(inputs.select_sequences([0]), observations=(rows,))
    for selection in ([], [0, 0], [-1], [2]):
        with pytest.raises(ValueError):
            inputs.select_sequences(selection)


def test_undeclared_row_instrument_is_an_input_error() -> None:
    export = load_export_v2(Path(__file__).parent / "fixtures" / "experiment-v2.json")
    invalid = export.observations[0].model_copy(update={"instrument_id": "unregistered"})
    copy = export.model_copy(update={"observations": (invalid, *export.observations[1:])})
    with pytest.raises(ValueError, match="instrument"):
        ObservationInputs.from_exports((("first", copy),))


def test_numeric_inputs_copy_mutable_arrays_before_freezing_them() -> None:
    original = fixed_inputs()
    values, offsets = original.values.copy(), original.offsets.copy()
    raw = PredictionInputs(values, offsets, original.info)
    values[0, 0] = 5.0
    offsets[1] = 1
    assert raw.values[0, 0] == 0.0
    assert raw.offsets[1] == 7
    with pytest.raises(ValueError, match="read-only"):
        raw.values[0, 0] = 5.0
    with pytest.raises(ValueError, match="read-only"):
        raw.offsets[1] = 1


@pytest.mark.parametrize(
    "case",
    [
        "shape",
        "dtype",
        "infinity",
        "mask",
        "mask_nan",
        "start",
        "stop",
        "order",
        "length",
        "metadata",
    ],
)
def test_raw_prediction_boundary_rejects_corrupt_values_and_alignment(case: str) -> None:
    source = fixed_inputs()
    values = source.values.copy()
    offsets = source.offsets.copy()
    info = source.info
    if case == "shape":
        values = values[:, :-1]
    elif case == "dtype":
        values = values.astype(np.float64)
    elif case == "infinity":
        values[0, 0] = np.inf
    elif case == "mask":
        values[0, len(NUMERIC_NAMES)] = 1.0
    elif case == "mask_nan":
        values[0, -1] = np.nan
    elif case == "start":
        offsets[0] = 1
    elif case == "stop":
        offsets[-1] -= 1
    elif case == "order":
        offsets[1] = -1
    elif case == "length":
        info = (info[0].model_copy(update={"step_count": 8}), info[1])
    else:
        info = (info[0].model_copy(update={"reference_boundaries": (2, 4)}), info[1])
    with pytest.raises(ValueError):
        PredictionInputs(values, offsets, info)


def test_prepared_backend_input_requires_finite_values_and_matching_lengths() -> None:
    source = fixed_inputs()
    with pytest.raises(ValueError, match="finite"):
        PreparedPredictionInputs(source.values, source.offsets, source.info)
    complete = np.nan_to_num(source.values)
    prepared = PreparedPredictionInputs(complete, source.offsets, source.info)
    assert np.isfinite(prepared.values).all()
    complete[0, 0] = 99.0
    assert prepared.values[0, 0] == 0.0
    with pytest.raises(ValueError, match="offsets"):
        PreparedPredictionInputs(complete[:-1], prepared.offsets, prepared.info)


@pytest.mark.parametrize("extra", [{"seed": 1}, {"step_count": -1}, {"step_count": True}])
def test_constructed_metadata_cannot_bypass_the_observation_only_boundary(
    extra: dict[str, object],
) -> None:
    raw = fixed_inputs()
    changed = raw.info[0].model_copy(update=extra)
    with pytest.raises(ValueError):
        PredictionInputs(raw.values, raw.offsets, (changed, raw.info[1]))


@pytest.mark.parametrize("change", [{"training_labels": (1, 1)}, {"volume_decimal_places": -1}])
def test_nested_units_cannot_bypass_the_observation_only_boundary(
    change: dict[str, object],
) -> None:
    original = fixed_observations()
    instrument = original.instruments[0]
    invalid_units = instrument.units.model_copy(update=change)
    with pytest.raises(ValueError):
        replace(
            original,
            instruments=(instrument.model_copy(update={"units": invalid_units}),),
        )


def test_model_entry_points_explicitly_reject_training_containers() -> None:
    pytest.importorskip("torch")
    from regimex.baseline import LinearModel, aggregate
    from regimex.temporal import TCNClassifier, predict_tcn, temporal_features

    observations = fixed_observations()
    source = cast(
        "Any", TrainingInputs(observations, np.zeros(observations.row_count, dtype=np.int64))
    )
    width = len(FEATURE_NAMES) * 4
    linear = LinearModel(np.zeros((3, width)), np.zeros(3), np.zeros(width), np.ones(width), ())
    temporal = TCNClassifier(50, 4, 0.0)
    operations: tuple[Callable[[], object], ...] = (
        lambda: require_observation_inputs(source),
        lambda: aggregate(source, (4,)),
        lambda: linear.predict(source),
        lambda: temporal_features(source),
        lambda: predict_tcn(temporal, source),
    )
    for operation in operations:
        with pytest.raises(TypeError, match="observation-only"):
            operation()
