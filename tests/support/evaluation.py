"""Observation and interval fixtures shared by the evaluator and its consumers."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from pydantic import JsonValue

from regimex.contracts import Observation
from regimex.directions import Direction, DirectionInterval, summarize_interval

if TYPE_CHECKING:
    from regimex.features import IntArray
    from regimex.prediction_inputs import PredictionSequenceInfo


def rows(length: int, instrument_id: str = "A/Q") -> tuple[Observation, ...]:
    return tuple(
        Observation(
            instrument_id=instrument_id,
            step=step,
            last_price=100.0,
            trade_count=1,
            trade_volume=1.0,
            buy_order_count=None,
            buy_order_volume=None,
            sell_order_count=None,
            sell_order_volume=None,
            best_bid=None,
            best_ask=None,
        )
        for step in range(length)
    )


def intervals(
    observations: tuple[Observation, ...], pieces: list[tuple[int, int, Direction | None]]
) -> tuple[DirectionInterval, ...]:
    return tuple(
        DirectionInterval(
            instrument_id=observations[0].instrument_id,
            start=start,
            stop=stop,
            direction=direction,
            status="observed" if direction is not None else "insufficient_data",
            statistics=summarize_interval(observations, start, stop),
        )
        for start, stop, direction in pieces
    )


@dataclass(frozen=True)
class EvaluationData:
    labels: IntArray
    offsets: IntArray
    info: tuple[PredictionSequenceInfo, ...]
    references: tuple[tuple[DirectionInterval, ...], ...]


def sequences(
    references: tuple[tuple[DirectionInterval, ...], ...],
    experiment_ids: tuple[str, ...] | None = None,
) -> EvaluationData:
    import numpy as np

    from regimex.evaluation import dense_labels
    from regimex.prediction_inputs import PredictionSequenceInfo

    ids = experiment_ids or tuple(f"experiment-{i}" for i in range(len(references)))
    lengths = [items[-1].stop for items in references]
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
    labels = np.concatenate(
        [dense_labels(items, length) for items, length in zip(references, lengths, strict=True)]
    )
    return EvaluationData(
        labels=labels,
        offsets=offsets,
        info=tuple(
            PredictionSequenceInfo(
                experiment_id=identifier,
                instrument_id=items[0].instrument_id,
                step_count=length,
            )
            for identifier, items, length in zip(ids, references, lengths, strict=True)
        ),
        references=references,
    )


def evaluation(model: str) -> dict[str, JsonValue]:
    pytest.importorskip("numpy")

    from regimex.evaluation import report

    reference = intervals(
        rows(96),
        [(0, 32, Direction.SIDEWAYS), (32, 64, Direction.GROWTH), (64, 96, Direction.DECLINE)],
    )
    value = report(sequences((reference,)), (reference,), bootstrap_repetitions=20)
    value.update(
        scope="fixed_model_validation",
        model_version_id=model,
        bundle_sha256="1" * 64 if model == "baseline" else "2" * 64,
        dataset_sha256="3" * 64,
        reference_sha256="4" * 64,
        reference_policy="fixture-directions/1.0",
        training_reference_kind="automatic",
        training_reference_policy="fixture-directions/1.0",
        training_reference_sha256="7" * 64,
        validation_selection_reference_sha256="4" * 64,
        analysis_profile_sha256="5" * 64,
        decoder_version="duration-viterbi/1.0",
        inference_runtime={"device": "cpu", "threads": 1},
    )
    return value
