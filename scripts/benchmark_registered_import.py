"""Time the in-memory final-reference import check for an already registered dataset."""

import argparse
import json
from datetime import UTC, datetime
from statistics import median
from timeit import Timer
from typing import cast
from uuid import UUID

from regimex import benchmarks
from regimex.admin_contracts import DatasetRecord
from regimex.benchmark_contracts import RegistryState, benchmark_member
from regimex.data_catalog import Partition, SnapshotMember, SplitGroup, seal_dataset
from regimex.infrastructure.benchmark_repository import BenchmarkRepository, Connection
from regimex.service_contracts import Forbidden
from regimex.storage import content_hash

EXPECTED = "Final references require a dataset independent of all exposure history."


def member(index: int) -> SnapshotMember:
    partitions: tuple[Partition, ...] = ("validation", "test", *("train",) * 8)
    return SnapshotMember(
        source_namespace="synthetic",
        source_id="registry-benchmark",
        snapshot_id=f"s-{index}",
        run_id=f"run-{index}",
        export_sha256=f"{index:064x}",
        observation_hashes=(f"{2 * index:064x}", f"{2 * index + 1:064x}"),
        instrument_ids=("BTC/USD", "ETH/USD"),
        step_count=64,
        partition=partitions[index % len(partitions)],
        split_group=SplitGroup(namespace="registry-benchmark", group_id=f"g-{index}", seed=index),
    )


def benchmark(count: int, repeats: int) -> dict[str, object]:
    at = datetime(2026, 1, 1, tzinfo=UTC)
    manifest = seal_dataset("registered", tuple(member(i) for i in range(count)))
    dataset = DatasetRecord(
        owner_id="owner",
        dataset_id=manifest.dataset_id,
        manifest=manifest,
        created_at=at,
        snapshot_ids=tuple(UUID(int=i + 1) for i in range(count)),
    )
    history = benchmarks.DatasetHistory(
        dataset_id=dataset.dataset_id,
        dataset_sha256=manifest.content_sha256,
        recorded_at=at,
        memberships=tuple(
            benchmarks.PartitionMembership(partition=m.partition, member=benchmark_member(m))
            for m in manifest.members
        ),
    )
    registry = benchmarks.BenchmarkRegistry(history=(history,))
    revision = benchmarks.RegistryRevision(revision=0, previous_sha256=None, registry=registry)
    state = RegistryState(
        revision=0, sha256=content_hash(revision.model_dump(mode="json")), registry=registry
    )

    class PreparedRepository(BenchmarkRepository):
        @staticmethod
        def lock(connection: Connection) -> None:
            pass

        @staticmethod
        def load(connection: Connection) -> RegistryState:
            return state

    def reject_duplicate() -> str:
        # A query reaching the sentinel fails immediately. Only the policy branch is timed.
        try:
            PreparedRepository.validate_final_reference_import(
                cast(Connection, None), dataset.owner_id, dataset
            )
        except Forbidden as exc:
            if str(exc) != EXPECTED:
                raise
            return str(exc)
        raise AssertionError("The registered dataset was accepted.")

    timer = Timer(reject_duplicate)
    calls, _ = timer.autorange()
    samples = [seconds * 1000 / calls for seconds in timer.repeat(repeat=repeats, number=calls)]
    return {
        "scope": "Registered dataset rejection, excluding setup, SQL, locks and I/O",
        "members": count,
        "dataset_sha256": manifest.content_sha256,
        "outcome": {"code": "forbidden", "message": EXPECTED},
        "calls_per_sample": calls,
        "samples_ms": samples,
        "median_ms": median(samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=int, default=10_000)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if not 3 <= args.members <= 10_000 or args.repeats < 1:
        parser.error("Use 3 to 10,000 dataset members and at least one timing sample.")
    print(json.dumps(benchmark(args.members, args.repeats), indent=2))


if __name__ == "__main__":
    main()
