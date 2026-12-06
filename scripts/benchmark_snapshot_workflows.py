"""Time generation, automatic labels or a complete saved report on the installed sources."""

import argparse
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from regimex import __version__
from regimex.contracts import MAX_INPUT_BYTES, MAX_STEPS
from regimex.exports import ExportV2
from regimex.storage import content_hash, digest, read_file


def measure[T](
    operation: Callable[[], T], fingerprint: Callable[[T], str], repeats: int
) -> dict[str, object]:
    expected = fingerprint(operation())
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        result = operation()
        times.append((perf_counter_ns() - start) / 1e6)
        if fingerprint(result) != expected:
            raise ValueError("The operation returned different results across repetitions.")
        del result
    return {"median_ms": median(times), "samples_ms": times, "sha256": expected}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    modes = parser.add_subparsers(dest="mode", required=True)
    sample = modes.add_parser("sample", help="Generate a sealed exchange snapshot and label it")
    sample.add_argument("--seed", type=int, default=314159)
    sample.add_argument("--steps", type=int, default=1024)
    sample.add_argument("--instruments", type=int, choices=(1, 2), default=1)
    report = modes.add_parser("report", help="Render a multi-file report from a saved prediction")
    report.add_argument("snapshot", type=Path)
    report.add_argument("result", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    measurements: dict[str, object] = {"regimex_version": __version__, "repeats": args.repeats}
    if args.mode == "sample":
        from regimex.exports import SnapshotGrid
        from regimex.market_export import sample_snapshot
        from regimex.segmentation import annotate

        if not 1 <= args.steps <= MAX_STEPS or not 0 <= args.seed < 2**32:
            parser.error(f"Use 1 to {MAX_STEPS} steps and an unsigned 32-bit seed.")

        def generate() -> ExportV2:
            return sample_snapshot(seed=args.seed, steps=args.steps, instruments=args.instruments)

        grid = SnapshotGrid.from_export(generate())
        measurements.update(
            seed=args.seed,
            steps=args.steps,
            instruments=args.instruments,
            generation=measure(generate, lambda export: export.content_sha256, args.repeats),
            annotation=measure(
                lambda: annotate(grid),
                lambda labels: content_hash(labels.model_dump(mode="json")),
                args.repeats,
            ),
        )
    else:
        from regimex.inspection import parse_report_snapshot
        from regimex.visualization import render_snapshot_report

        snapshot = parse_report_snapshot(read_file(args.snapshot, MAX_INPUT_BYTES))
        prediction = read_file(args.result, MAX_INPUT_BYTES)
        measurements.update(
            snapshot_sha256=snapshot.export.content_sha256,
            result_sha256=hashlib.sha256(prediction).hexdigest(),
        )
        with TemporaryDirectory() as work:
            output = Path(work) / "report"

            def render() -> Path:
                render_snapshot_report((snapshot,), output, results=(prediction,))
                return output

            def report_digest(output: Path) -> str:
                # The manifest covers every file. Remove this sample outside the timed interval.
                result = digest(output / "report-manifest.json")
                shutil.rmtree(output)
                return result

            measurements["report"] = measure(render, report_digest, args.repeats)
    print(json.dumps(measurements, indent=2))


if __name__ == "__main__":
    main()
