"""Compare fresh inference processes with one process that restores a bundle once."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from regimex.storage import read_file, write_json

if TYPE_CHECKING:
    from regimex.features import DoubleArray
    from regimex.model_bundles import ModelBundle
    from regimex.model_contracts import LoadedPredictor
    from regimex.model_registry import InferenceRuntime

ROOT = Path(__file__).resolve().parents[1]
TCN_MANIFEST = "fa222148503cb4b5e3626834dfee7e04baa8939f792b9708109ce34866716506"
SEEDS = (42, 43, 44, 45)


def elapsed_ms(start: int) -> float:
    return (time.perf_counter_ns() - start) / 1_000_000


def read_manifest(bundle: Path, digest: str) -> ModelBundle:
    from regimex.model_bundles import MAX_BUNDLE_MANIFEST_BYTES, ModelBundle

    data = read_file(bundle / "manifest.json", MAX_BUNDLE_MANIFEST_BYTES)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("supply the expected SHA-256 of the bundle manifest")
    return ModelBundle.from_manifest_bytes(data)


def probability_digest(values: DoubleArray, rows: int) -> str:
    import numpy as np

    from regimex.evaluation import probabilities_valid

    if not isinstance(values, np.ndarray) or values.dtype != np.float64:
        raise ValueError("backend probabilities must be a float64 array")
    probabilities_valid(values, rows)
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8")).hexdigest()


def sample_prediction(
    path: Path, predictor: LoadedPredictor, runtime: InferenceRuntime
) -> dict[str, str | int | float]:
    from regimex.application.analysis_computation import snapshot_inputs
    from regimex.exports import parse_export_v2

    start = time.perf_counter_ns()
    snapshot = parse_export_v2(path.read_bytes())
    inputs = snapshot_inputs(snapshot)
    prepared = elapsed_ms(start)
    start = time.perf_counter_ns()
    values = predictor.predict(inputs, runtime=runtime)
    prediction = elapsed_ms(start)
    return {
        "snapshot_sha256": snapshot.content_sha256,
        "probabilities_sha256": probability_digest(values, inputs.row_count),
        "rows": inputs.row_count,
        "prepare_ms": prepared,
        "predict_ms": prediction,
    }


def process_peak_rss() -> int | None:
    if sys.platform != "linux":
        return None
    # getrusage can include the parent's resident memory inherited before exec.
    try:
        with Path("/proc/self/status").open() as stream:
            for line in stream:
                if line.startswith("VmHWM:"):
                    _, amount, unit = line.split()
                    if unit == "kB":
                        return int(amount) * 1024
    except OSError:
        pass
    return None


def predict(bundle: Path, digest: str, exports: list[Path]) -> None:
    from regimex.application.analysis_computation import restore_bundle
    from regimex.model_bundles import verify_model_bundle
    from regimex.model_registry import ArchitectureRegistry, InferenceRuntime

    start = time.perf_counter_ns()
    manifest = read_manifest(bundle, digest)
    runtime = InferenceRuntime(threads=1)
    predictor, manifest = restore_bundle(
        bundle,
        digest,
        manifest.model_version_id,
        manifest.architecture_id,
        runtime,
        ArchitectureRegistry.discover(),
        worker_id="offline-benchmark",
    )
    restoration = elapsed_ms(start)
    samples: list[dict[str, str | float | None]] = []
    for path in exports:
        verification = None
        if samples:
            start = time.perf_counter_ns()
            verify_model_bundle(
                bundle,
                manifest_sha256=digest,
                architecture_id=manifest.architecture_id,
                implementation_version=manifest.implementation_version,
            )
            verification = elapsed_ms(start)
        samples.append({**sample_prediction(path, predictor, runtime), "reverify_ms": verification})
    result = {"restore_ms": restoration, "jobs": samples}
    if (peak := process_peak_rss()) is not None:
        result["peak_rss_bytes"] = peak
    print(json.dumps(result))


def measure(bundle: Path, manifest_sha256: str, exports: list[Path]) -> dict[str, Any]:
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    start = time.perf_counter_ns()
    output = subprocess.check_output(
        [sys.executable, __file__, "--predict", bundle, manifest_sha256, *exports],
        env=env,
    )
    return {"wall_ms": elapsed_ms(start), **json.loads(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / "release/models/tcn")
    parser.add_argument("--manifest-sha256", default=TCN_MANIFEST)
    parser.add_argument(
        "--first",
        choices=["fresh", "reused"],
        default="fresh",
        help="Process mode to measure first (default: fresh)",
    )
    args = parser.parse_args()
    try:
        manifest = read_manifest(args.bundle, args.manifest_sha256)
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot read the model bundle at {args.bundle}: {exc}")

    from regimex import __version__
    from regimex.market_config import GENERATOR_VERSION
    from regimex.market_export import sample_snapshot

    with tempfile.TemporaryDirectory() as directory:
        exports, expected = [], []
        for seed in SEEDS:
            snapshot = sample_snapshot(seed=seed, steps=512, instruments=2)
            path = Path(directory) / f"{seed}.json"
            write_json(path, snapshot.model_dump(mode="json"))
            exports.append(path)
            expected.append(
                (snapshot.content_sha256, snapshot.time_grid.step_count * len(snapshot.instruments))
            )
        if args.first == "reused":
            reused = measure(args.bundle, args.manifest_sha256, exports)
        fresh = [measure(args.bundle, args.manifest_sha256, [path]) for path in exports]
        if args.first == "fresh":
            reused = measure(args.bundle, args.manifest_sha256, exports)
    for (digest, rows), one, same in zip(expected, fresh, reused["jobs"], strict=True):
        (job,) = one["jobs"]
        if any((item["snapshot_sha256"], item["rows"]) != (digest, rows) for item in (job, same)):
            raise ValueError(f"Prediction does not cover the expected snapshot {digest}")
        if job["probabilities_sha256"] != same["probabilities_sha256"]:
            raise ValueError(f"Different class probabilities for {digest}")
    result = {
        "model_version": manifest.model_version_id,
        "regimex_version": __version__,
        "generator_version": GENERATOR_VERSION,
        "first_mode": args.first,
        "manifest_sha256": args.manifest_sha256,
        "threads": 1,
        "seeds": SEEDS,
        "steps": 512,
        "instruments": 2,
        "fresh_processes": fresh,
        "reused_process": reused,
        "fresh_total_wall_ms": sum(p["wall_ms"] for p in fresh),
        "fresh_median_wall_ms": statistics.median(p["wall_ms"] for p in fresh),
        "probabilities_bitwise_equal": True,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--predict"]:
        predict(Path(sys.argv[2]), sys.argv[3], [Path(p) for p in sys.argv[4:]])
    else:
        main()
