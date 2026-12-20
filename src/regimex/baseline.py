"""Logistic regression on per-instrument window summaries."""

import logging
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from pydantic import JsonValue

from regimex.baseline_windows import AccumulationDtype, training_aggregates
from regimex.baseline_windows import aggregate as aggregate
from regimex.directions import DIRECTION_NAMES
from regimex.features import DoubleArray, FloatArray, IntArray
from regimex.model_contracts import HistoryCallback, SelectionEvaluator, score_checkpoint
from regimex.model_registry import SummaryMode
from regimex.prediction_inputs import PreparedPredictionInputs, require_prepared_inputs

logger = logging.getLogger(__name__)
Scorer = SelectionEvaluator
_BASELINE_BATCH_ROWS = 8192
# Standardizing wide aggregate rows in small batches keeps the float64 scratch in cache.
_PREDICTION_BATCH_ROWS = 128


@dataclass(frozen=True)
class LinearModel:
    coefficients: DoubleArray
    intercept: DoubleArray
    mean: DoubleArray
    scale: DoubleArray
    context_sizes: tuple[int, ...]
    summaries: SummaryMode = SummaryMode.LOCAL_AND_GLOBAL
    accumulation_dtype: AccumulationDtype = np.float64

    def predict(self, sequences: PreparedPredictionInputs) -> DoubleArray:
        return self.predict_aggregates(
            aggregate(
                sequences,
                self.context_sizes,
                self.summaries,
                accumulation_dtype=self.accumulation_dtype,
            )
        )

    def predict_aggregates(self, values: FloatArray | DoubleArray) -> DoubleArray:
        result = np.empty((len(values), len(DIRECTION_NAMES)), dtype=np.float64)
        scratch = np.empty((min(len(values), _PREDICTION_BATCH_ROWS), len(self.mean)))
        for start in range(0, len(values), _PREDICTION_BATCH_ROWS):
            batch = values[start : start + _PREDICTION_BATCH_ROWS]
            normalized = scratch[: len(batch)]
            np.subtract(batch, self.mean, out=normalized)
            normalized /= self.scale
            scores = result[start : start + len(batch)]
            np.matmul(normalized, self.coefficients.T, out=scores)
            scores += self.intercept
            scores -= scores.max(axis=1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=1, keepdims=True)
        return result


def fit_baseline(
    training: PreparedPredictionInputs,
    targets: IntArray,
    validation: PreparedPredictionInputs,
    *,
    regularization_candidates: tuple[float, ...],
    seed: int,
    threads: int,
    context_sizes: tuple[int, ...],
    scorer: Scorer,
    summaries: SummaryMode = SummaryMode.LOCAL_AND_GLOBAL,
    check_budget: Callable[[], None] = lambda: None,
    on_history: HistoryCallback | None = None,
) -> tuple[LinearModel, list[JsonValue], float]:
    # Restored models predict from numeric weights using NumPy alone.
    from sklearn.exceptions import ConvergenceWarning  # type: ignore[import-untyped]
    from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
    from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
    from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

    require_prepared_inputs(training)
    require_prepared_inputs(validation)
    if targets.shape != (len(training.values),):
        raise ValueError("baseline training targets must align with every observation")
    eligible = targets >= 0
    y = targets[eligible]
    if not np.array_equal(np.unique(y), np.arange(len(DIRECTION_NAMES))):
        raise ValueError("baseline requires all three training directions")
    logger.info("Building baseline aggregates for %s eligible training rows", len(y))
    x = training_aggregates(training, targets, context_sizes, summaries, check_budget)
    # All eligible rows contribute. Batching bounds scaling memory; only the
    # floating-point reduction order differs from a single full-matrix fit.
    scaler = StandardScaler(copy=False)
    for start in range(0, len(x), _BASELINE_BATCH_ROWS):
        check_budget()
        scaler.partial_fit(x[start : start + _BASELINE_BATCH_ROWS])
    for start in range(0, len(x), _BASELINE_BATCH_ROWS):
        check_budget()
        scaler.transform(x[start : start + _BASELINE_BATCH_ROWS])
    valid = aggregate(validation, context_sizes, summaries, check_budget=check_budget)
    best: LinearModel | None = None
    best_score = -1.0
    best_c = 0.0
    history: list[JsonValue] = []
    for regularization in regularization_candidates:
        check_budget()
        logger.info("Fitting baseline C=%s on %s rows and %s aggregates", regularization, *x.shape)
        fitted = LogisticRegression(
            C=regularization,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=2000,
            random_state=seed,
        )
        with threadpool_limits(limits=threads):
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                try:
                    fitted.fit(x, y)
                except ConvergenceWarning as exc:
                    raise ValueError(f"baseline did not converge for C={regularization}") from exc
            model = LinearModel(
                np.asarray(fitted.coef_, dtype=np.float64),
                np.asarray(fitted.intercept_, dtype=np.float64),
                np.asarray(scaler.mean_, dtype=np.float64),
                np.asarray(scaler.scale_, dtype=np.float64),
                context_sizes,
                summaries,
            )
            probabilities = model.predict_aggregates(valid)
            for start in range(0, len(valid), _BASELINE_BATCH_ROWS):
                check_budget()
                stop = start + _BASELINE_BATCH_ROWS
                reference = scaler.transform(valid[start:stop].astype(np.float64), copy=False)
                expected = fitted.predict_proba(reference)
                if not np.allclose(expected, probabilities[start:stop], atol=1e-10, rtol=1e-10):
                    raise ValueError("restored baseline probabilities differ from scikit-learn")
            check_budget()
            measurements = score_checkpoint(scorer, probabilities)
        score = measurements.validation_segment_macro_f1
        entry: dict[str, JsonValue] = {
            "regularization": regularization,
            **measurements.model_dump(),
        }
        history.append(entry)
        if on_history is not None:
            on_history(entry.copy())
        logger.info("baseline C=%s validation_segment_macro_f1=%.4f", regularization, score)
        if score > best_score:
            best, best_score, best_c = model, score, regularization
    assert best is not None
    return best, history, best_c
