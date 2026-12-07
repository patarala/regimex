"""Time a complete validation pass from model probabilities through decoding and reporting."""

import argparse
import json

import numpy as np
from benchmark_snapshot_workflows import measure

from regimex.application.training import SharedSelectionEvaluator
from regimex.contracts import MAX_STEPS
from regimex.directions import AnalysisConfig
from regimex.exports import SnapshotGrid
from regimex.features import DoubleArray
from regimex.market_export import sample_snapshot
from regimex.model_contracts import ObservationInputs
from regimex.segmentation import annotate
from regimex.storage import content_hash


def fixture(
    experiments: int, steps: int, seed: int
) -> tuple[SharedSelectionEvaluator, DoubleArray]:
    analysis = AnalysisConfig()
    snapshots = [
        sample_snapshot(seed=seed + i, steps=steps, instruments=1 + i % 2)
        for i in range(experiments)
    ]
    inputs = ObservationInputs.from_exports((s.source.snapshot_id, s) for s in snapshots)
    references = []
    for snapshot in snapshots:
        labels = annotate(SnapshotGrid.from_export(snapshot), analysis)
        for instrument in snapshot.instruments:
            references.append(
                tuple(s for s in labels.intervals if s.instrument_id == instrument.instrument_id)
            )

    # A trailing price change supplies reproducible scores with sustained class transitions.
    # This keeps inference and model downloads outside the evaluation benchmark.
    probabilities = []
    for rows in inputs.observations:
        step = np.arange(len(rows))
        log_price = np.log(np.array([row.last_price for row in rows], dtype=np.float64))
        change = log_price - log_price[np.maximum(0, step - analysis.min_duration)]
        directions = np.zeros(len(rows), dtype=np.intp)
        directions[change > analysis.minimum_relative_change] = 1
        directions[change < -analysis.minimum_relative_change] = 2
        scores = np.full((len(rows), 3), 0.1)
        scores[step, directions] = 0.8
        probabilities.append(scores)
    return (
        SharedSelectionEvaluator(inputs, tuple(references), analysis, "automatic"),
        np.concatenate(probabilities),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=int, default=16)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--bootstrap", type=int, default=1000, help="Draws per validation report")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--expect-report-sha256", help="Digest from a reference run")
    args = parser.parse_args()
    if args.experiments < 1 or args.repeats < 1 or args.bootstrap < 0:
        parser.error("Use positive experiment and repeat counts and a nonnegative bootstrap count.")
    if not 1 <= args.steps <= MAX_STEPS or not 0 <= args.seed < 2**32 - args.experiments + 1:
        parser.error(f"Use 1 to {MAX_STEPS} steps and unsigned 32-bit experiment seeds.")
    evaluator, probabilities = fixture(args.experiments, args.steps, args.seed)
    timings = measure(
        lambda: evaluator.evaluate(probabilities, bootstrap_repetitions=args.bootstrap),
        content_hash,
        args.repeats,
    )
    if args.expect_report_sha256 and timings["sha256"] != args.expect_report_sha256:
        parser.error(f"The report differs from the reference digest (got {timings['sha256']}).")
    print(
        json.dumps(
            {
                "seed": args.seed,
                "experiments": args.experiments,
                "steps": args.steps,
                "instrument_sequences": len(evaluator.inputs.info),
                "probability_rows": len(probabilities),
                "bootstrap_repetitions": args.bootstrap,
                "validation_report": timings,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
