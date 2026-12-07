"""Time the multiscale partition search on a sparse or fully observed price block."""

import argparse
import json
from statistics import median
from timeit import Timer

from regimex.backends.multiscale_segments import _SCALES, _partitions
from regimex.backends.price_segments import price_blocks
from regimex.contracts import Observation
from regimex.directions import AnalysisConfig
from regimex.storage import content_hash


def observations(spacing: int) -> tuple[Observation, ...]:
    return tuple(
        Observation(
            instrument_id="BTC/USD",
            step=step,
            last_price=100.0 + abs(step % 1024 - 512) / 32 if step % spacing == 0 else None,
            trade_count=None,
            trade_volume=None,
            buy_order_count=None,
            buy_order_volume=None,
            sell_order_count=None,
            sell_order_volume=None,
            best_bid=None,
            best_ask=None,
        )
        for step in range(4096)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("sparse", "dense"), default="sparse")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--expect-cuts-sha256", help="Digest from a reference run")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    # Gaps shorter than min_duration stay in one observed block. The sparse
    # case has enough prices for one supported segment, but never for two.
    config = AnalysisConfig(min_duration=192, minimum_observations=16, minimum_price_coverage=0.005)
    rows = observations(180 if args.case == "sparse" else 1)
    (block,) = price_blocks(rows, config)
    start, prices, prefix, noise = block
    if start != 0 or len(prices) != len(rows):
        raise ValueError("The benchmark requires one observed block covering every step.")

    def partition() -> list[list[int]]:
        return _partitions(prefix, start, config, noise, _SCALES)

    cuts = partition()
    sha256 = content_hash(cuts)
    if args.expect_cuts_sha256 and sha256 != args.expect_cuts_sha256:
        parser.error(f"The partition differs from the reference digest (got {sha256}).")
    timer = Timer(partition)
    calls, _ = timer.autorange()
    samples = [elapsed * 1e6 / calls for elapsed in timer.repeat(args.repeats, calls)]
    print(
        json.dumps(
            {
                "case": args.case,
                "steps": len(rows),
                "observed_prices": int(prefix[-1, 0]),
                "minimum_observations": config.minimum_observations,
                "segments_per_scale": [len(boundaries) - 1 for boundaries in cuts],
                "cuts_sha256": sha256,
                "calls_per_sample": calls,
                "repeats": args.repeats,
                "median_us": median(samples),
                "samples_us": samples,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
