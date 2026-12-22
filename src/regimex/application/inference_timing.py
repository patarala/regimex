"""Optional timings on one validation sequence after verifying the selected bundle."""

from math import ceil
from statistics import median
from time import monotonic, perf_counter_ns

import numpy as np

from regimex.features import DoubleArray
from regimex.model_contracts import LoadedPredictor, ObservationInputs
from regimex.model_registry import InferenceRuntime
from regimex.probabilities import probabilities_valid
from regimex.training_statistics import (
    WARM_BUDGET_SECONDS,
    WARM_TIMED_PASSES,
    WarmInferenceResult,
    WarmInferenceTiming,
    WarmInferenceUnavailable,
)


def validate_predictions(probabilities: DoubleArray, rows: int) -> None:
    if not isinstance(probabilities, np.ndarray) or probabilities.dtype != np.float64:
        raise ValueError("backend probabilities must be a float64 array")
    probabilities_valid(probabilities, rows)


def measure_warm_inference(
    predictor: LoadedPredictor,
    validation: ObservationInputs,
    runtime: InferenceRuntime,
    *,
    deadline: float,
) -> WarmInferenceResult:
    # Reserve at least a second and half of the remaining budget for publication.
    # The supervisor continues to enforce the hard deadline during every call.
    now = monotonic()
    cutoff = min(now + WARM_BUDGET_SECONDS, now + (deadline - now) / 2, deadline - 1)
    exhausted = WarmInferenceUnavailable(status="time_budget")
    try:
        sample = validation.select_sequences((0,))
        if monotonic() >= cutoff:
            return exhausted
        # A different batch shape may affect rounding. Compare against an independent
        # copy of the warm-up on exactly this sequence, even for reused output buffers.
        reference = predictor.predict(sample, runtime=runtime)
        validate_predictions(reference, sample.row_count)
        reference = reference.copy()
        durations = []
        for _ in range(WARM_TIMED_PASSES):
            if monotonic() >= cutoff:
                return exhausted
            start = perf_counter_ns()
            values = predictor.predict(sample, runtime=runtime)
            durations.append(perf_counter_ns() - start)
            validate_predictions(values, sample.row_count)
            if not np.array_equal(reference, values):
                raise ValueError("Warm inference predictions changed between passes.")
        if monotonic() >= cutoff:
            return exhausted
        durations.sort()
        return WarmInferenceTiming(
            status="measured",
            sample_rows=sample.row_count,
            warmup_passes=1,
            timed_passes=len(durations),
            median_ms=median(durations) / 1_000_000,
            p95_ms=durations[ceil(0.95 * len(durations)) - 1] / 1_000_000,
        )
    except Exception:
        # A diagnostic failure cannot invalidate a verified fit. Keep backend
        # exceptions (which may contain input data) out of the public record.
        return WarmInferenceUnavailable(status="failed")
