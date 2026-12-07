"""Time a fresh experiment's overlap check against a prepared benchmark history."""

import argparse
import json
from statistics import median
from timeit import Timer

from regimex.benchmarks import BenchmarkMember, _member_keys, exposure_keys_overlap


def member(index: int) -> BenchmarkMember:
    return BenchmarkMember(
        source_namespace="exchange",
        experiment_id=f"run-{index}",
        group_id=f"group-{index}",
        seed=index,
        seed_namespace="simulator",
        observation_hashes=(f"{index * 2:064x}", f"{index * 2 + 1:064x}"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-size", type=int, default=10_000)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if args.history_size < 1 or args.repeats < 1:
        parser.error("--history-size and --repeats must be positive")

    history = {key for index in range(args.history_size) for key in _member_keys(member(index))}
    candidate = _member_keys(member(args.history_size))
    if exposure_keys_overlap(candidate, history):
        raise ValueError("The benchmark candidate must be independent of the history.")
    timer = Timer(lambda: exposure_keys_overlap(candidate, history))
    calls, _ = timer.autorange()
    samples = [elapsed * 1e6 / calls for elapsed in timer.repeat(args.repeats, calls)]
    print(
        json.dumps(
            {
                "history_members": args.history_size,
                "history_keys": len(history),
                "candidate_keys": len(candidate),
                "calls_per_sample": calls,
                "median_us": median(samples),
                "samples_us": samples,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
