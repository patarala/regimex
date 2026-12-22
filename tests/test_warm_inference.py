"""Repeatable inference on reloaded weights, separate from model selection."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from test_application_training import request, source, training_catalog

from regimex.application import inference_timing
from regimex.application.training import TrainingSession
from regimex.application.training_candidate import CandidateInputs
from regimex.model_contracts import ObservationInputs
from regimex.model_registry import ArchitectureRegistry, InferenceRuntime, baseline_descriptor
from regimex.training_statistics import WarmInferenceTiming, WarmInferenceUnavailable

np = pytest.importorskip("numpy")


@pytest.fixture(scope="module")
def validation() -> ObservationInputs:
    return ObservationInputs.from_exports((f"experiment-{i}", source(i).export) for i in (1, 2))


def test_times_only_predictions_on_one_complete_sequence(validation: ObservationInputs) -> None:
    runtime = InferenceRuntime(threads=1, max_batch_size=4)
    predictor = Mock()
    predictor.predict.return_value = np.tile([0.25, 0.25, 0.5], (192, 1))
    # Descending durations distinguish sorting, nearest rank, maximum and interpolation.
    clock = [tick for i in range(20, 0, -1) for tick in (0, i * 1_000_000)]
    with patch.object(inference_timing, "perf_counter_ns", side_effect=clock):
        result = inference_timing.measure_warm_inference(
            predictor, validation, runtime, deadline=float("inf")
        )
    assert result == WarmInferenceTiming(
        status="measured",
        warmup_passes=1,
        timed_passes=20,
        sample_rows=192,
        median_ms=10.5,
        p95_ms=19,
    )
    calls = predictor.predict.call_args_list
    assert len(calls) == 21
    sample = calls[0].args[0]
    assert sample == validation.select_sequences((0,))
    assert sample.row_count == 192 < validation.row_count
    assert all(call.args[0] is sample and call.kwargs == {"runtime": runtime} for call in calls)
    assert all(not hasattr(sample, key) for key in ("labels", "targets", "seeds", "references"))


@pytest.mark.parametrize("pass_number", [1, 21])
@pytest.mark.parametrize("damage", ["shape", "dtype", "nan", "unnormalized", "exception", "drift"])
def test_rejects_bad_warmup_or_last_pass_without_disclosing_data(
    validation: ObservationInputs, damage: str, pass_number: int
) -> None:
    predictor = Mock()
    buffer = np.tile([0.25, 0.25, 0.5], (192, 1))

    def predict(*args: object, **kwargs: object) -> object:
        if predictor.predict.call_count == pass_number:
            if damage == "shape":
                return buffer[:-1]
            if damage == "dtype":
                return buffer.astype(np.float32)
            if damage == "nan":
                buffer[0, 0] = np.nan
            if damage == "unnormalized":
                buffer[0, 0] = 0.5
            if damage == "exception":
                raise RuntimeError("private input details")
            if damage == "drift":
                buffer[0] = [0.5, 0.25, 0.25]
        elif damage == "drift":
            buffer[0] = [0.25, 0.25, 0.5]
        return buffer

    predictor.predict.side_effect = predict
    result = inference_timing.measure_warm_inference(
        predictor, validation, request().verification_runtime, deadline=float("inf")
    )
    assert result.model_dump() == {"status": "failed"}


@pytest.mark.parametrize(
    ("deadline", "cutoff", "passes"),
    [(1.0, 0.0, 0), (1.5, 0.5, 1), (6.0, 3.0, 9), (100.0, 5.0, 21)],
)
def test_budget_boundaries_never_report_partial_measurements(
    validation: ObservationInputs, deadline: float, cutoff: float, passes: int
) -> None:
    predictor = Mock()
    predictor.predict.return_value = np.tile([0.25, 0.25, 0.5], (192, 1))
    with patch.object(inference_timing, "monotonic", side_effect=[0.0] * (1 + passes) + [cutoff]):
        result = inference_timing.measure_warm_inference(
            predictor, validation, request().verification_runtime, deadline=deadline
        )
    assert result == WarmInferenceUnavailable(status="time_budget")
    assert predictor.predict.call_count == passes


def test_optional_diagnostic_preserves_bundle_and_binds_sample_to_catalog(tmp_path: Path) -> None:
    catalog = training_catalog()  # Readers reject access to the test experiment.
    descriptor = baseline_descriptor()
    session = TrainingSession(catalog, registry=ArchitectureRegistry((descriptor,)))
    measure = request().model_copy(update={"measure_warm_inference": True})
    with patch("regimex.application.training.measure_warm_inference") as timing:
        original = session.fit(request(), tmp_path / "default", worker_id="local")
        timing.assert_not_called()
    assert "warm_inference" not in original.fit_statistics.model_dump()
    measured = session.fit(measure, tmp_path / "measured", worker_id="local")
    skipped = session.fit(measure, tmp_path / "short", worker_id="local", deadline=0.0)
    assert skipped.fit_statistics.warm_inference == WarmInferenceUnavailable(status="time_budget")
    assert original.manifest_sha256 == measured.manifest_sha256 == skipped.manifest_sha256
    assert original.validation_segment_macro_f1 == measured.validation_segment_macro_f1
    assert measured.fit_statistics.verification_predict_seconds is not None
    warm = measured.fit_statistics.warm_inference
    assert isinstance(warm, WarmInferenceTiming)
    assert warm.sample_rows == 192 and 0 <= warm.median_ms <= warm.p95_ms
    inputs = CandidateInputs.from_catalog(
        catalog.dataset, catalog.labels, catalog.validation_references
    )
    bundle = measure.verify_fitted_bundle(
        tmp_path / "measured", manifest_sha256=measured.manifest_sha256, descriptor=descriptor
    )
    measured.verify(measure, bundle, inputs)
    skipped.verify(measure, bundle, inputs)
    with pytest.raises(ValueError, match="Warm inference"):
        measured.verify(request(), bundle, inputs)
    with pytest.raises(ValueError, match="Warm inference"):
        original.verify(measure, bundle, inputs)
    changed = measured.fit_statistics.model_copy(
        update={"warm_inference": warm.model_copy(update={"sample_rows": 191})}
    )
    with pytest.raises(ValueError, match="Warm inference"):
        measured.model_copy(update={"fit_statistics": changed}).verify(measure, bundle, inputs)


@pytest.mark.parametrize(
    "fields",
    [
        {"timed_passes": 19},
        {"warmup_passes": True},
        {"sample_rows": 0},
        {"sample_rows": 4097},
        {"median_ms": float("nan")},
        {"p95_ms": -1},
        {"median_ms": 3},
        {"p95_ms": float("inf")},
        {"p95_ms": 5000},
    ],
)
def test_timing_contract_requires_complete_finite_measurements(fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        WarmInferenceTiming.model_validate(
            {
                "status": "measured",
                "sample_rows": 192,
                "timed_passes": 20,
                "warmup_passes": 1,
                "median_ms": 1,
                "p95_ms": 2,
                **fields,
            }
        )
