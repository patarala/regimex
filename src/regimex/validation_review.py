"""Private validation diagnostics for a fixed model, outside checkpoint selection."""

from collections import Counter

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from regimex.canonical_json import json_bytes
from regimex.data_catalog import LabeledSnapshot
from regimex.directions import DirectionSpan
from regimex.features import DoubleArray, IntArray
from regimex.interval_errors import diagnose
from regimex.model_contracts import ObservationInputs
from regimex.reference_stability import disagreement_counts

# The summary covers the whole partition. Price tracks share a smaller allowance
# within the evaluation artifact, including when a series has many short intervals.
MAX_REVIEW_STEPS = 262_144
MAX_REVIEW_BYTES = 3 * 1024 * 1024
MAX_REVIEW_SERIES = 256
type Spans = tuple[DirectionSpan, ...]


def calibration(labels: IntArray, probabilities: DoubleArray) -> dict[str, JsonValue] | None:
    """Pool labeled validation steps and bin the winning probability before decoding."""
    counts = np.zeros(10, dtype=np.int64)
    hits = np.zeros(10, dtype=np.int64)
    confidence = np.zeros(10)
    squared_error = 0.0
    for start in range(0, len(labels), 8192):
        section = slice(start, start + 8192)
        valid = labels[section] >= 0
        target = labels[section][valid]
        if not len(target):
            continue
        scores = probabilities[section][valid]
        top = scores.max(axis=1)
        bins = np.minimum((top * 10).astype(np.int64), 9)
        correct = target == scores.argmax(axis=1)
        counts += np.bincount(bins, minlength=10)
        hits += np.bincount(bins[correct], minlength=10)
        confidence += np.bincount(bins, weights=top, minlength=10)
        # Boolean selection gives a copy, so the caller's probabilities stay intact.
        scores[np.arange(len(target)), target] -= 1
        squared_error += float(np.sum(scores * scores))
    total = int(counts.sum())
    if not total:
        return None
    return {
        "step_count": total,
        "brier": squared_error / total,
        "expected_calibration_error": float(np.abs(hits - confidence).sum()) / total,
        "bins": [
            {
                "lower": i / 10,
                "upper": (i + 1) / 10,
                "steps": int(n),
                "accuracy": float(hits[i] / n),
                "confidence": float(confidence[i] / n),
            }
            for i, n in enumerate(counts)
            if n
        ],
    }


def _track(span: DirectionSpan) -> dict[str, JsonValue]:
    return {"start": span.start, "stop": span.stop, "label": span.direction or span.status}


def _sensitivity(sample: LabeledSnapshot) -> tuple[IntArray, IntArray] | None:
    price = disagreement_counts(sample)
    if price is None:
        return None
    duration = disagreement_counts(sample, duration_only=True)
    assert duration is not None
    return _prefix(price > 0), _prefix(duration > 0)


def _prefix(flags: NDArray[np.bool_]) -> IntArray:
    return np.cumsum(np.insert(flags, 0, False), dtype=np.int64)


def validation_review(
    inputs: ObservationInputs,
    references: tuple[Spans, ...],
    predictions: tuple[Spans, ...],
    samples: tuple[LabeledSnapshot, ...],
    labels: IntArray,
    probabilities: DoubleArray,
) -> dict[str, JsonValue]:
    # Sorting by the experiment digest makes the sample independent of the model
    # and of the order in which the evaluation partition was loaded.
    positions = [
        (index, instrument_index)
        for index, sample in enumerate(samples)
        for instrument_index in range(len(sample.export.instruments))
    ]
    if len(positions) != len(inputs.info):
        raise ValueError("Review samples must match the validation population")
    order = sorted(
        range(len(positions)),
        key=lambda i: (inputs.info[i].experiment_id, inputs.info[i].instrument_id),
    )
    totals: Counter[str] = Counter()
    series: list[JsonValue] = []
    remaining = MAX_REVIEW_STEPS
    space = MAX_REVIEW_BYTES
    previous = -1
    probes = None
    for i in order:
        info = inputs.info[i]
        diagnosis = diagnose(references[i], predictions[i])
        totals.update(outcome.value for outcome in diagnosis.outcomes.values())
        totals["extra"] += len(diagnosis.extras)
        if len(series) >= MAX_REVIEW_SERIES or info.step_count > remaining or space <= 0:
            continue
        index, instrument_index = positions[i]
        sample = samples[index]
        instrument = sample.export.instruments[instrument_index]
        if (
            sample.experiment_id != info.experiment_id
            or instrument != inputs.instruments[i]
            or info.step_count != sample.export.time_grid.step_count
        ):
            raise ValueError("Review observations must match the validation grid")
        if index != previous:
            probes = _sensitivity(sample)
            previous = index
        spans: list[JsonValue] = []
        offset = instrument_index * info.step_count
        for j, span in enumerate(references[i]):
            entry = _track(span)
            if span.direction is not None:
                entry["outcome"] = diagnosis.outcomes[j].value
                entry["match"] = diagnosis.matches.get(j)
                if probes is not None:
                    for key, prefix in zip(("price_steps", "duration_steps"), probes, strict=True):
                        entry[key] = int(prefix[offset + span.stop] - prefix[offset + span.start])
            spans.append(entry)
        record: dict[str, JsonValue] = {
            "experiment_id": info.experiment_id,
            "instrument_id": info.instrument_id,
            "price_unit": f"{instrument.quote_asset} / {instrument.base_asset}",
            "prices": [row.last_price for row in inputs.observations[i]],
            "reference": spans,
            "prediction": [_track(span) for span in predictions[i]],
            "extras": [*diagnosis.extras],
        }
        remaining -= info.step_count
        space -= len(json_bytes(record)) + 1
        if space >= 0:
            series.append(record)
    return {
        "total_series": len(inputs.info),
        "context_steps": samples[0].annotations.analysis_profile.min_duration if samples else 0,
        "outcomes": {key: value for key, value in totals.items()},
        "calibration": calibration(labels, probabilities),
        "series": series,
    }
