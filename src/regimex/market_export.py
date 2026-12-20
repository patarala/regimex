"""Produce sealed observation exports from the native market simulator."""

from regimex.contracts import Producer
from regimex.exports import (
    ExportObservation,
    ExportPayloadV2,
    ExportV2,
    SnapshotEncoding,
    seal_export,
)
from regimex.market import MarketAudit, simulate
from regimex.market_config import GENERATOR_VERSION, GeneratorVersion, MarketConfig, market_seed
from regimex.market_identity import export_instruments, sampled_configuration, sampled_run_id
from regimex.market_sampling import sample_market
from regimex.simulation_metadata import EXCHANGE_CAPABILITIES, exchange_source, simulation_grid


def simulate_export(
    market: MarketConfig,
    *,
    seed: int,
    steps: int,
    configuration_id: str,
    run_id: str,
    generator_version: GeneratorVersion = GENERATOR_VERSION,
    encoding: SnapshotEncoding | None = None,
) -> tuple[ExportV2, MarketAudit]:
    seed = market_seed(seed)
    time_grid = simulation_grid(steps)
    source = exchange_source(generator_version, configuration_id, run_id)
    run = simulate(market, seed, steps, generator_version=generator_version)
    export = seal_export(
        ExportPayloadV2(
            schema_version="2.1",
            source=source,
            producer=Producer(name="regimex-exchange", version=generator_version),
            time_grid=time_grid,
            capabilities=EXCHANGE_CAPABILITIES,
            instruments=export_instruments(market, run.instruments),
            observations=tuple(
                ExportObservation(
                    **row.model_dump(),
                    price_state="observed" if row.trade_count else "carried",
                    bid_state="observed" if row.best_bid is not None else "empty",
                    ask_state="observed" if row.best_ask is not None else "empty",
                )
                for row in run.observations
            ),
        ),
        encoding=encoding,
    )
    return export, run.audit


def sample_snapshot(
    *,
    seed: int,
    steps: int,
    instruments: int,
    generator_version: GeneratorVersion = GENERATOR_VERSION,
) -> ExportV2:
    """Simulate one sampled market with an identity reproducible across invocations."""
    seed = market_seed(seed)
    market = sample_market(seed, instruments)
    identity = sampled_configuration(generator_version, seed, steps, instruments)
    run_id = sampled_run_id(seed, identity)
    export, _ = simulate_export(
        market,
        seed=seed,
        steps=steps,
        configuration_id=identity,
        run_id=run_id,
        generator_version=generator_version,
    )
    return export
