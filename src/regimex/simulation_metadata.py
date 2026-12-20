"""The built-in generators and the supervisor use the same export metadata."""

from regimex.exports import (
    ExportInstrument,
    HistoricalQuoteCapability,
    InstrumentUnits,
    ModelTimeGrid,
    SourceCapabilities,
    SourceIdentity,
)
from regimex.market_identity import (
    DRIFT_SOURCE_ID,
    DRIFT_VERSION,
    drift_configuration,
    drift_run_id,
)


def simulation_grid(steps: int) -> ModelTimeGrid:
    return ModelTimeGrid(
        origin=0.0,
        unit="simulation_step",
        bin_width=1.0,
        completed_horizon=steps,
        step_count=steps,
        interval_bounds="[start,stop)",
        terminal_bin="full_bins_only",
    )


def exchange_source(version: str, configuration_id: str, run_id: str) -> SourceIdentity:
    return SourceIdentity(
        source_id="regimex-exchange",
        source_version=version,
        configuration_id=configuration_id,
        run_id=run_id,
        snapshot_id=run_id,
        state_revision="completed-1",
        run_status="completed",
        consistency="atomic_completed_snapshot",
    )


def drift_source(seed: int, steps: int) -> SourceIdentity:
    run_id = drift_run_id(seed, steps)
    return SourceIdentity(
        source_id=DRIFT_SOURCE_ID,
        source_version=DRIFT_VERSION,
        configuration_id=drift_configuration(seed, steps),
        run_id=run_id,
        snapshot_id=run_id,
        state_revision="completed-1",
        run_status="completed",
        consistency="atomic_completed_snapshot",
    )


EXCHANGE_CAPABILITIES = SourceCapabilities(
    execution_prices="complete",
    trade_aggregates="complete",
    accepted_order_aggregates="complete",
    historical_quotes=HistoricalQuoteCapability(
        mode="retained_snapshots",
        coverage="complete",
        provenance="Closing resting book after all events in each simulation step.",
        complete_event_history_sha256=None,
        reconstruction_policy=None,
    ),
    price_policy="initial_then_carry",
    trade_count_policy="one_per_partial_execution",
    order_count_policy="accepted_submissions_including_immediate_fills",
    rejected_order_policy="excluded",
)

DRIFT_INSTRUMENT = ExportInstrument(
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


def drift_capabilities(*, missing: bool) -> SourceCapabilities:
    return SourceCapabilities(
        execution_prices="partial" if missing else "complete",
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
    )
