"""Reproduce a synthetic price path and its latent direction on the original grid."""

import numpy as np
from numpy.typing import NDArray

from regimex.contracts import MAX_STEPS, Producer
from regimex.directions import (
    DIRECTION_NAMES,
    MIXED_DIRECTION_POLICY,
    PREVIOUS_MIXED_DIRECTION_POLICY,
    AnalysisConfig,
    DirectionAnnotations,
    MixedDirectionPolicy,
    is_mixed_direction_policy,
)
from regimex.exports import (
    ExportInstrument,
    ExportObservation,
    ExportPayloadV2,
    ExportV2,
    HistoricalQuoteCapability,
    InstrumentUnits,
    ModelTimeGrid,
    SnapshotEncoding,
    SourceCapabilities,
    SourceIdentity,
    seal_export,
)
from regimex.market_identity import (
    DRIFT_SOURCE_ID,
    DRIFT_VERSION,
    drift_configuration,
    drift_run_id,
    drift_seed,
)
from regimex.segmentation import DecoderGrid


def _simulate(
    seed: int, steps: int, *, encoding: SnapshotEncoding | None = None
) -> tuple[ExportV2, NDArray[np.int64]]:
    if (
        type(seed) is not int
        or type(steps) is not int
        or not 64 <= steps <= MAX_STEPS
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Controlled drift requires 64 to 4096 steps and a 32-bit seed.")
    rng = np.random.Generator(np.random.PCG64(seed))
    # Boundaries fall on cells at least 32 steps wide, also when the grid has a partial cell.
    # This keeps true regimes and gaps representable at the service's minimum duration.
    cells = steps // 32
    edges = np.arange(cells + 1, dtype=np.int64) * steps // cells
    shapes = ["steady", "reversal", "flat_level_shift"]
    if cells >= 3:
        shapes.append("pause_then_reversal")
    shape = rng.choice(shapes)
    sign = int(rng.choice((-1, 1)))
    left = min(
        max(1, round(float(rng.uniform(0.36, 0.55)) * cells)),
        cells - (2 if shape == "pause_then_reversal" else 1),
    )
    directions = np.full(steps, sign, dtype=np.int64)
    shift = np.zeros(steps)
    if shape == "reversal":
        directions[edges[left] :] = -sign
    elif shape == "pause_then_reversal":
        right = min(cells - 1, left + max(1, round(float(rng.uniform(0.06, 0.16)) * cells)))
        directions[edges[left] : edges[right]] = 0
        directions[edges[right] :] = -sign
    elif shape == "flat_level_shift":
        directions.fill(0)
        shift[edges[left] :] = sign * rng.uniform(0.009, 0.021)

    grid = np.arange(steps)
    rate = rng.uniform(0.00014, 0.00035) * (1 + 0.35 * np.sin(grid / rng.uniform(62, 112)))
    noise = rng.standard_t(5, steps) * rng.choice((0.0005, 0.0015)) * np.sqrt(3 / 5)
    for i in range(1, steps):
        noise[i] = 0.6 * noise[i - 1] + 0.8 * noise[i]
    tick = rng.choice((0.01, 0.20))
    quoted = np.round(
        tick * np.rint(100 * np.exp(np.cumsum(directions * rate) + shift + noise) / tick), 2
    )
    executions = rng.random(steps) < rng.choice((0.22, 0.85))
    executions[::24] = True
    prices = quoted[np.maximum.accumulate(np.where(executions, grid, 0))]
    hidden = np.zeros(steps, dtype=bool)
    if rng.random() < 0.5:
        gap = int(rng.integers(1, cells))
        hidden[edges[gap] : edges[gap + 1]] = True
    instrument = ExportInstrument(
        instrument_id="EUR/USD",
        base_asset="EUR",
        quote_asset="USD",
        initial_price=100.0,
        units=InstrumentUnits(
            price_unit="quote_asset_per_base_asset",
            volume_unit="base_asset",
            price_decimal_places=2,
            volume_decimal_places=0,
        ),
    )
    run_id = drift_run_id(seed, steps)
    result = seal_export(
        ExportPayloadV2(
            schema_version="2.1",
            source=SourceIdentity(
                source_id=DRIFT_SOURCE_ID,
                source_version=DRIFT_VERSION,
                configuration_id=drift_configuration(seed, steps),
                run_id=run_id,
                snapshot_id=run_id,
                state_revision="completed-1",
                run_status="completed",
                consistency="atomic_completed_snapshot",
            ),
            producer=Producer(name=DRIFT_SOURCE_ID, version=DRIFT_VERSION),
            time_grid=ModelTimeGrid(
                origin=0.0,
                unit="simulation_step",
                bin_width=1.0,
                completed_horizon=float(steps),
                step_count=steps,
                interval_bounds="[start,stop)",
                terminal_bin="full_bins_only",
            ),
            capabilities=SourceCapabilities(
                execution_prices="partial" if hidden.any() else "complete",
                trade_aggregates="partial",
                accepted_order_aggregates="unavailable",
                historical_quotes=HistoricalQuoteCapability(
                    mode="unavailable",
                    coverage="unavailable",
                    provenance="This generator observes only prices and execution counts.",
                    complete_event_history_sha256=None,
                    reconstruction_policy=None,
                ),
                price_policy="initial_then_carry",
                trade_count_policy="one_per_partial_execution",
                order_count_policy="accepted_submissions_including_immediate_fills",
                rejected_order_policy="excluded",
            ),
            instruments=(instrument,),
            observations=tuple(
                ExportObservation(
                    instrument_id=instrument.instrument_id,
                    step=i,
                    last_price=None if hidden[i] else float(prices[i]),
                    trade_count=None if hidden[i] else int(executions[i]),
                    trade_volume=None,
                    buy_order_count=None,
                    buy_order_volume=None,
                    sell_order_count=None,
                    sell_order_volume=None,
                    best_bid=None,
                    best_ask=None,
                    bid_state="unknown",
                    ask_state="unknown",
                    price_state="unknown"
                    if hidden[i]
                    else "observed"
                    if executions[i]
                    else "carried",
                )
                for i in range(steps)
            ),
        ),
        encoding=encoding,
    )
    return result, directions


def drift_export(seed: int, steps: int, *, encoding: SnapshotEncoding | None = None) -> ExportV2:
    return _simulate(seed, steps, encoding=encoding)[0]


def drift_annotations(
    export: ExportV2,
    config: AnalysisConfig,
    *,
    policy: MixedDirectionPolicy = MIXED_DIRECTION_POLICY,
) -> DirectionAnnotations:
    """Release latent directions only for a complete reproduction of the recorded native path."""
    if not is_mixed_direction_policy(policy):
        raise ValueError("Controlled-drift references require a mixed reference policy")
    steps = export.time_grid.step_count
    seed = drift_seed(export.source.run_id, steps)
    reproduced, directions = _simulate(seed, steps)
    if export != reproduced:
        raise ValueError("Observation export differs from its declared controlled-drift generator.")
    classes = np.select(
        (directions > 0, directions < 0),
        (DIRECTION_NAMES.index("growth"), DIRECTION_NAMES.index("decline")),
        default=DIRECTION_NAMES.index("sideways"),
    )
    scores = np.eye(len(DIRECTION_NAMES), dtype=np.float64)[classes]
    # Project the latent schedule onto the profile's feasible intervals. A predictor's
    # preference for fewer switches must not erase a representable reference boundary.
    oracle_config = (
        config
        if policy == PREVIOUS_MIXED_DIRECTION_POLICY
        else config.model_copy(update={"decoder_switch_penalty": 0.0})
    )
    return DirectionAnnotations(
        experiment_id=export.source.snapshot_id,
        policy=policy,
        policy_config=config.model_dump(mode="json"),
        intervals=DecoderGrid(export.observations, oracle_config).intervals_from_validated(scores),
    )
