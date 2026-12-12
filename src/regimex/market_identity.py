"""Identify related native simulations when their exports enter a dataset."""

import hashlib
from typing import Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import ConfigDict

from regimex.contracts import Identifier, Instrument, Seed, StrictModel
from regimex.exports import ExportInstrument, ExportV2, InstrumentUnits, decimal_places
from regimex.market_config import MarketConfig, market_seed
from regimex.storage import content_hash

DRIFT_SOURCE_ID = "regimex-controlled-drift"
type MixedRecipeVersion = Literal["2.0"]
MIXED_RECIPE_VERSION: MixedRecipeVersion = "2.0"
type DriftVersion = Literal["1.0"]
DRIFT_VERSION: DriftVersion = "1.0"


VIRTUAL_BASE_ASSETS = ("BTC", "ETH", "SOL", "XRP", "ADA", "LTC", "DOT", "DOGE")


def seeded_instruments(config: MarketConfig, seed: int) -> tuple[Instrument, ...]:
    """Derive asset names from a validated seed without advancing the simulation."""
    assets = sorted(
        VIRTUAL_BASE_ASSETS,
        key=lambda asset: hashlib.sha256(f"market-assets/1.0\0{seed}\0{asset}".encode()).digest(),
    )
    return tuple(
        Instrument(
            instrument_id=f"{asset}/USD",
            base_asset=asset,
            quote_asset="USD",
            initial_price=price,
        )
        for asset, price in zip(
            assets[: len(config.initial_prices)], config.initial_prices, strict=True
        )
    )


def export_instruments(
    config: MarketConfig, instruments: tuple[Instrument, ...]
) -> tuple[ExportInstrument, ...]:
    units = InstrumentUnits(
        price_unit="quote_asset_per_base_asset",
        volume_unit="base_asset",
        price_decimal_places=decimal_places(config.tick_size),
        volume_decimal_places=decimal_places(config.lot_size),
    )
    return tuple(ExportInstrument(**item.model_dump(), units=units) for item in instruments)


class SplitGroup(StrictModel):
    """Source-controlled dependence group, separate from prediction observations.

    A seed is meaningful only within its generator namespace. The namespace must
    remain stable across dataset versions and source aliases. Missing seed means
    an external run, not an observed seed of zero.
    """

    model_config = ConfigDict(revalidate_instances="always")
    namespace: Identifier
    group_id: Identifier
    seed: Seed | None = None


def market_seed_group(seed: int) -> SplitGroup:
    # Asset names changed in generator 4.0. The same stochastic seeds still belong together.
    seed = market_seed(seed)
    return SplitGroup(namespace="regimex-exchange-seed/3.0", group_id=f"seed:{seed}", seed=seed)


def drift_seed_group(seed: int) -> SplitGroup:
    return SplitGroup(
        namespace="regimex-controlled-drift-seed/1.0", group_id=f"seed:{seed}", seed=seed
    )


def drift_configuration(seed: int, steps: int) -> str:
    return content_hash(
        {"source": DRIFT_SOURCE_ID, "version": DRIFT_VERSION, "seed": seed, "steps": steps}
    )


def drift_run_id(seed: int, steps: int) -> str:
    return f"drift:{seed}:{uuid5(NAMESPACE_URL, drift_configuration(seed, steps))}"


def drift_seed(run_id: str, steps: int) -> int:
    try:
        prefix, seed_text, _ = run_id.split(":")
        seed = int(seed_text)
    except ValueError as exc:
        raise ValueError("Invalid native controlled-drift run identity.") from exc
    if prefix != "drift" or not 0 <= seed < 2**32 or run_id != drift_run_id(seed, steps):
        raise ValueError("Invalid native controlled-drift run identity.")
    return seed


def sampled_configuration(version: str, seed: int, steps: int, instruments: int) -> str:
    return content_hash(
        {"generator_version": version, "seed": seed, "steps": steps, "instruments": instruments}
    )


def sampled_run_id(seed: int, configuration_id: str) -> str:
    identifier = uuid5(NAMESPACE_URL, f"regimex:single-market:{configuration_id}")
    return f"sample:{seed}:{identifier}"


def native_seed_group(run_id: str, declared: SplitGroup | None) -> SplitGroup:
    seed = declared.seed if declared is not None else None
    if run_id.startswith("sample:"):
        try:
            _, seed_text, suffix = run_id.split(":")
            seed = int(seed_text)
            identifier = UUID(suffix)
        except ValueError as exc:
            raise ValueError("Invalid native sampled run identity.") from exc
        if identifier.version != 5 or run_id != f"sample:{seed}:{identifier}":
            raise ValueError("Invalid native sampled run identity.")
    if seed is None:
        raise ValueError("This native export requires its original seed group for dataset import.")
    group = market_seed_group(seed)
    if declared is not None and declared != group:
        raise ValueError("The declared split group differs from the native market seed group.")
    return group


def imported_seed_group(
    export: ExportV2, declared: SplitGroup | None, *, require_seed: bool = True
) -> SplitGroup | None:
    source = export.source
    if source.source_id == DRIFT_SOURCE_ID:
        steps = export.time_grid.step_count
        path_seed = drift_seed(source.run_id, steps)
        group = drift_seed_group(path_seed)
        if (
            source.source_version != DRIFT_VERSION
            or source.snapshot_id != source.run_id
            or source.configuration_id != drift_configuration(path_seed, steps)
            or export.producer.name != DRIFT_SOURCE_ID
            or export.producer.version != DRIFT_VERSION
            or (declared is not None and declared != group)
        ):
            raise ValueError(
                "Controlled-drift run, generator or seed differs from the native recipe."
            )
        return group
    if source.source_id != "regimex-exchange":
        return declared
    # Older exchange exports use opaque run IDs. Inspection can preserve an
    # unknown seed, while dataset import requires the original declaration.
    if (
        not require_seed
        and not source.run_id.startswith("sample:")
        and (declared is None or declared.seed is None)
    ):
        return declared
    group = native_seed_group(source.run_id, declared)
    seed = group.seed
    assert seed is not None
    previous_id = str(uuid5(NAMESPACE_URL, f"regimex:single-market:{source.configuration_id}"))
    if source.run_id.startswith("sample:") or source.run_id == previous_id:
        expected = sampled_configuration(
            source.source_version, seed, export.time_grid.step_count, len(export.instruments)
        )
        if expected != source.configuration_id or source.run_id not in (
            previous_id,
            sampled_run_id(seed, expected),
        ):
            raise ValueError("The seed differs from the sampled market configuration.")
    return group
