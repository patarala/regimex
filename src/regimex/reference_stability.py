"""Probe automatic labels without changing the saved grid, observations or references."""

from dataclasses import replace
from decimal import Decimal, localcontext

import numpy as np
from numpy.typing import NDArray

from regimex.contracts import MAX_STEPS
from regimex.data_catalog import LabeledSnapshot
from regimex.directions import (
    DirectionSpan,
    exchange_policy,
    is_exchange_direction_policy,
    is_mixed_direction_policy,
)
from regimex.evaluation import dense_labels
from regimex.exports import SnapshotGrid
from regimex.market_identity import DRIFT_SOURCE_ID
from regimex.segmentation import annotate_movement_thresholds, annotate_spans


def coarsen_prices(grid: SnapshotGrid) -> tuple[SnapshotGrid, int, int]:
    """Coarsen published closes, preserving repeated prices and the complete time grid."""
    places = {i.instrument_id: i.units.price_decimal_places for i in grid.instruments}
    rows = []
    known = changed = 0
    # A caller's decimal precision must not decide which price ticks move.
    with localcontext(prec=32):
        for row in grid.observations:
            if row.last_price is not None:
                known += 1
                precision = places[row.instrument_id]
                ticks = Decimal(str(row.last_price)).scaleb(precision)
                even_ticks = max(2, 2 * round(ticks / 2))
                if even_ticks != ticks:
                    changed += 1
                    price = float(Decimal(even_ticks).scaleb(-precision))
                    row = row.model_copy(update={"last_price": price})
            rows.append(row)
    return replace(grid, observations=tuple(rows)), changed, known


def _classes(grid: SnapshotGrid, intervals: tuple[DirectionSpan, ...]) -> NDArray[np.int64]:
    return np.concatenate(
        [
            dense_labels(
                tuple(i for i in intervals if i.instrument_id == instrument.instrument_id),
                grid.step_count,
                instrument_id=instrument.instrument_id,
            )
            for instrument in grid.instruments
        ]
    )


def disagreement_counts(
    sample: LabeledSnapshot, *, duration_only: bool = False
) -> NDArray[np.uint8] | None:
    """Count changed labels under price probes or a separate duration diagnostic.

    The alternative fits probe sensitivity to a convention. They never supply new
    target classes. Human and known-drift labels have no fitted thresholds to probe.
    """
    annotations = sample.annotations
    if annotations.reference_kind != "automatic":
        return None
    policy = annotations.policy
    if is_mixed_direction_policy(policy):
        if sample.export.source.source_id == DRIFT_SOURCE_ID:
            return None
        policy = exchange_policy(policy)
    if not is_exchange_direction_policy(policy):
        raise ValueError("Stability probes require a supported automatic reference policy")

    grid = SnapshotGrid.from_export(sample.export)
    profile = annotations.analysis_profile
    expected = _classes(grid, annotations.intervals)
    counts = np.zeros(expected.shape, dtype=np.uint8)
    if duration_only:
        shift = max(1, round(profile.min_duration / 8))
        for duration in (profile.min_duration - shift, profile.min_duration + shift):
            if 2 <= duration <= MAX_STEPS:
                alternate = profile.model_copy(update={"min_duration": duration})
                spans = annotate_spans(grid, alternate, policy=policy)
                counts += _classes(grid, spans) != expected
    else:
        coarser, changed, _ = coarsen_prices(grid)
        if changed:
            alternative = annotate_spans(coarser, profile, policy=policy)
            counts += _classes(grid, alternative) != expected
        thresholds = tuple(
            threshold
            for factor in (0.9, 1.1)
            if 0 < (threshold := profile.minimum_relative_change * factor) < 1
        )
        for alternative in annotate_movement_thresholds(grid, profile, thresholds, policy=policy):
            counts += _classes(grid, alternative) != expected
    counts[expected < 0] = 0
    return counts


def stability_weights(samples: tuple[LabeledSnapshot, ...]) -> NDArray[np.float64]:
    """Retain every training target. Each disagreement adds one to its divisor."""
    weights = np.ones(sum(len(s.export.observations) for s in samples), dtype=np.float64)
    start = 0
    for sample in samples:
        stop = start + len(sample.export.observations)
        changed = disagreement_counts(sample)
        if changed is not None:
            weights[start:stop] = 1.0 / (1.0 + changed)
        start = stop
    return weights
