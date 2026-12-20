"""Reproduce the saved generation recipe and check its evidence before publication."""

from dataclasses import dataclass
from typing import NamedTuple
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import JsonValue

from regimex.admin_contracts import GenerationSpec, SplitPolicy
from regimex.data_catalog import DatasetManifest, Partition
from regimex.exports import ExportInstrument, ExportV2, ModelTimeGrid, SourceIdentity
from regimex.json_input import decode_json
from regimex.market_audit import MarketAudit
from regimex.market_config import MarketConfig
from regimex.market_identity import (
    DRIFT_SOURCE_ID,
    DRIFT_VERSION,
    export_instruments,
    seeded_instruments,
)
from regimex.market_settlement import MarketSettlement
from regimex.simulation_metadata import (
    DRIFT_INSTRUMENT,
    EXCHANGE_CAPABILITIES,
    drift_capabilities,
    drift_source,
    exchange_source,
    simulation_grid,
)
from regimex.storage import content_hash, json_bytes


def generation_recipe(spec: GenerationSpec) -> dict[str, JsonValue]:
    # Jobs created before version pinning must reproduce their original snapshots on retry.
    recipe: dict[str, JsonValue] = {
        "version": "service-exchange/2.0",
        "plan": spec.plan.model_dump(mode="json"),
    }
    version = spec.saved_generator_version
    if version != "4.0":
        recipe.update(version="service-exchange/2.1", generator_version=version)
    if spec.plan.population == "exchange_and_drift":
        if spec.drift_generator_version != DRIFT_VERSION:
            raise ValueError("Unsupported controlled-drift generator version.")
        recipe.update(
            version=f"service-exchange-and-drift/{spec.mixed_recipe_version or '1.0'}",
            generator_version=version,
            drift_generator_version=DRIFT_VERSION,
        )
    return recipe


def partition_layout(groups: int, policy: SplitPolicy) -> tuple[Partition, ...]:
    """Assign the shuffled seed groups, reserving at least one group per partition."""
    if groups < 3:
        raise ValueError("generation requires at least three independent seed groups")
    train = min(groups - 2, max(1, int(groups * policy.train_fraction)))
    validation = min(groups - train - 1, max(1, int(groups * policy.validation_fraction)))
    layout: list[Partition] = ["train"] * train
    layout.extend(["validation"] * validation)
    layout.extend(["test"] * (groups - train - validation))
    return tuple(layout)


class SeedAssignment(NamedTuple):
    seed: int
    partition: Partition
    drift: bool


def seed_assignments(spec: GenerationSpec) -> tuple[SeedAssignment, ...]:
    """Reproduce the corpus and split without generating any market observations."""
    import numpy as np

    seeds = [
        int(np.random.SeedSequence([spec.plan.seed, index]).generate_state(1)[0])
        for index in range(spec.plan.experiment_count)
    ]
    if spec.plan.population == "exchange_and_drift":
        # Drift runs are identified by their seed and grid. Resolve rare 32-bit collisions
        # before assigning populations so every requested experiment has its own identity.
        used: set[int] = set()
        for index, seed in enumerate(seeds):
            while seed in used:
                seed = (seed + 1) % 2**32
            seeds[index] = seed
            used.add(seed)
    # Assign seed groups before simulation. No annotation outcome can influence
    # membership, random seeds, market configuration or experiment retention.
    groups = sorted(set(seeds))
    split_rng = np.random.Generator(np.random.PCG64(spec.splits.seed))
    ordering = split_rng.permutation(groups).tolist()
    drift_seeds: set[int] = set()
    if spec.mixed_recipe_version is not None:
        # Draw the corpus once from the generation seed. Partitioning may shuffle each
        # stratum, but must never choose which simulator produced an experiment.
        corpus_rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence(spec.plan.seed, spawn_key=(1,)))
        )
        drift_seeds = set(corpus_rng.permutation(groups).tolist()[1::2])
        exchange = iter(seed for seed in ordering if seed not in drift_seeds)
        drift = iter(seed for seed in ordering if seed in drift_seeds)
        ordering = [next(drift if index % 2 else exchange) for index in range(len(groups))]
    elif spec.plan.population == "exchange_and_drift":
        # Recipe 1.0 chose the source after the split shuffle. Its saved jobs replay exactly.
        drift_seeds = set(ordering[1::2])
    partitions = dict(zip(ordering, partition_layout(len(groups), spec.splits), strict=True))
    return tuple(SeedAssignment(seed, partitions[seed], seed in drift_seeds) for seed in seeds)


def generation_market(spec: GenerationSpec, seed: int, index: int) -> MarketConfig:
    if spec.plan.market is not None:
        return spec.plan.market
    from regimex.market_sampling import sample_market

    return sample_market(seed, 1 + index % 2)


def exchange_run_id(recipe_sha256: str, index: int) -> str:
    return str(uuid5(NAMESPACE_URL, f"regimex:{recipe_sha256}:{index}"))


def generated_snapshot_id(owner: str, run_id: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"regimex-snapshot:{owner}:{run_id}")


@dataclass(frozen=True, slots=True)
class GeneratedSource:
    identity: SourceIdentity
    grid: ModelTimeGrid
    instruments: tuple[ExportInstrument, ...]
    settlement: MarketSettlement | None = None

    def check_export(self, export: ExportV2) -> None:
        if (
            export.source != self.identity
            or export.producer.version != self.identity.source_version
            or export.producer.name != self.identity.source_id
            or export.instruments != self.instruments
        ):
            raise ValueError("Generated snapshot differs from its pinned source or instruments.")
        if export.time_grid.model_dump_json() != self.grid.model_dump_json():
            raise ValueError("Generated snapshot differs from the requested time grid.")
        if self.settlement is None:
            _check_drift_observations(export)
            return
        if export.capabilities != EXCHANGE_CAPABILITIES:
            raise ValueError("Generated snapshot differs from exchange observation policies.")
        self.settlement.check_export(export)


def _check_drift_observations(export: ExportV2) -> None:
    missing = False
    for row in export.observations:
        missing |= row.last_price is None
        if (
            (row.last_price is None) != (row.trade_count is None)
            or row.trade_count not in (0, 1, None)
            or row.trade_volume is not None
        ):
            raise ValueError("Controlled-drift observations require paired prices and counts.")
    if export.capabilities != drift_capabilities(missing=missing):
        raise ValueError("Generated snapshot differs from controlled-drift observation policies.")


def verify_generation_provenance(
    data: bytes,
    spec: GenerationSpec,
    manifest: DatasetManifest,
    owner: str,
    assignment_sha256: JsonValue,
) -> tuple[GeneratedSource, ...]:
    document = decode_json(data)
    if not isinstance(document, dict):
        raise ValueError("Expected a generation provenance object.")
    members = document.pop("members", None)
    environment = [
        document.pop(name, None) for name in ("numpy_version", "python_version", "platform")
    ]
    recipe = generation_recipe(spec)
    if (
        not isinstance(members, list)
        or len(members) != len(manifest.members)
        or not all(isinstance(item, str) and item for item in environment)
        or json_bytes(document)
        != json_bytes({**recipe, "splits": spec.splits.model_dump(mode="json")})
    ):
        raise ValueError("Generation provenance differs from the requested recipe.")
    manifest.require_native_seed_groups()
    # A worker can produce a self-consistent manifest for the wrong split.
    # Derive the entire ordered membership from the saved job on both sides.
    expected = seed_assignments(spec)
    if len(expected) != len(members) or content_hash(expected) != assignment_sha256:
        raise ValueError("Generation assignments differ from the requested seeds and split.")
    identity = content_hash(recipe)
    grid = simulation_grid(spec.plan.step_count)
    sources = []
    for index, (member, row, assignment) in enumerate(
        zip(manifest.members, members, expected, strict=True)
    ):
        seed = member.split_group.seed
        if (
            not isinstance(row, dict)
            or seed is None
            or seed != assignment.seed
            or member.partition != assignment.partition
            or (member.source_id == DRIFT_SOURCE_ID) != assignment.drift
            or type(row.get("seed")) is not int
            or row["seed"] != seed
            or row.get("snapshot_id") != str(generated_snapshot_id(owner, member.run_id))
            or member.snapshot_id != member.run_id
        ):
            raise ValueError("Generation provenance differs from ordered snapshot membership.")
        if member.source_id == DRIFT_SOURCE_ID:
            source = drift_source(seed, spec.plan.step_count)
            if (
                spec.plan.population != "exchange_and_drift"
                or set(row) != {"snapshot_id", "seed", "source_id", "configuration_id"}
                or row["source_id"] != DRIFT_SOURCE_ID
                or row["configuration_id"] != source.configuration_id
                or member.run_id != source.run_id
            ):
                raise ValueError("Controlled-drift provenance differs from its seed and grid.")
            sources.append(GeneratedSource(source, grid, (DRIFT_INSTRUMENT,)))
            continue
        if (
            member.source_id != "regimex-exchange"
            or member.run_id != exchange_run_id(identity, index)
            or set(row) != {"snapshot_id", "seed", "market", "audit"}
        ):
            raise ValueError("Exchange provenance differs from its recipe and experiment index.")
        market = generation_market(spec, seed, index)
        if json_bytes(row["market"]) != json_bytes(market.model_dump(mode="json")):
            raise ValueError("Exchange provenance differs from the market configuration.")
        instruments = seeded_instruments(market, seed)
        if tuple(item.instrument_id for item in instruments) != member.instrument_ids:
            raise ValueError("Exchange instrument names differ from the original seed.")
        audit = MarketAudit.model_validate_json(json_bytes(row["audit"]))
        sources.append(
            GeneratedSource(
                exchange_source(spec.saved_generator_version, identity, member.run_id),
                grid,
                export_instruments(market, instruments),
                MarketSettlement.checked(market, audit, spec.plan.step_count),
            )
        )
    return tuple(sources)
