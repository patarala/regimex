"""Replay the reserved comparison of two exchange reference policies against known directions."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from check_execution_label_quality import stress_paths

from regimex.controlled_drift import drift_annotations, drift_export
from regimex.directions import AnalysisConfig, AutomaticPolicy
from regimex.evaluation import _segment_counts, dense_labels
from regimex.market_export import sample_snapshot
from regimex.segmentation import retrospective_intervals
from regimex.storage import json_bytes, write_new_file

POLICIES: tuple[AutomaticPolicy, AutomaticPolicy] = (
    "retrospective-directions/4.1",
    "retrospective-directions/4.2",
)
PROFILE = AnalysisConfig(version="2.2")


def views(domain: str, seed: int, index: int, steps: int):
    if domain == "stress":
        for shape, _, rows, reference in stress_paths(seed, index, crossed=True):
            yield shape, rows, reference
    elif domain == "native_drift":
        export = drift_export(seed, steps)
        reference = drift_annotations(export, PROFILE, policy="exchange-and-drift/2.1")
        yield domain, export.observations, reference.intervals
    else:
        export = sample_snapshot(seed=seed, steps=steps, instruments=1, generator_version="4.1")
        yield domain, export.observations, None


def score_group(domain: str, seed: int, index: int, steps: int) -> dict:
    counts = np.zeros((2, 3, 3), dtype=np.int64)
    flat = np.zeros((2, 2), dtype=np.int64)
    changes = np.zeros((2, 2), dtype=np.int64)
    for shape, rows, reference in views(domain, seed, index, steps):
        baseline = None
        for i, policy in enumerate(POLICIES):
            intervals = retrospective_intervals(rows, PROFILE, policy=policy)
            directions = dense_labels(intervals, len(rows))
            if baseline is None:
                baseline = directions
            available = directions >= 0
            np.testing.assert_array_equal(available, baseline >= 0)
            changes[i] += [np.count_nonzero(directions != baseline), available.sum()]
            if reference is not None:
                np.testing.assert_array_equal(available, dense_labels(reference, len(rows)) >= 0)
                counts[i] += _segment_counts(reference, intervals)
                if shape in ("flat", "level-shift"):
                    flat[i] += [np.count_nonzero(directions > 0), available.sum()]
    return {
        "domain": domain,
        "i": index,
        "seed": seed,
        "steps": steps,
        "counts": counts.tolist(),
        "flat_directional_steps": flat.tolist(),
        "changed_steps": changes.tolist(),
    }


def macro_f1(counts):
    matches = counts[..., 0]
    denominator = 2 * matches + counts[..., 1] + counts[..., 2]
    return np.divide(
        2 * matches, denominator, where=denominator > 0, out=np.zeros_like(matches, dtype=float)
    ).mean(axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New comparison JSON")
    parser.add_argument("--split", choices=("validation", "confirmation"), default="confirmation")
    args = parser.parse_args()
    groups = []
    scores = {}
    deltas = []
    rng = np.random.default_rng(9071451)
    for domain, size in (("native_drift", 64), ("stress", 24), ("exchange", 24)):
        count = size * (3 if args.split == "confirmation" else 1)
        panel = []
        for i in range(count):
            # Each reserved seed cleared the prior exposure inventories on its first draw.
            key = f"regimex-fit-intercept-20261205/{args.split}/{domain}/{i}/0"
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
            panel.append(score_group(domain, seed, i, (256, 512, 1024)[i % 3]))
        groups.extend(panel)
        if domain == "exchange":
            continue
        counts = np.asarray([group["counts"] for group in panel])
        scores[domain] = macro_f1(counts.sum(axis=0)).tolist()
        # All observation densities and stress shapes from each seed share a draw.
        draws = []
        for _ in range(40):
            sample = rng.integers(count, size=(100, count))
            resampled = macro_f1(counts[sample].sum(axis=1))
            draws.extend(resampled[:, 1] - resampled[:, 0])
        deltas.append(draws)
    scores["mean"] = np.mean(list(scores.values()), axis=0).tolist()
    result = {
        "split": args.split,
        "policies": POLICIES,
        "scores": scores,
        "paired_delta_95": np.quantile(np.mean(deltas, axis=0), [0.025, 0.975]).tolist(),
        "groups": groups,
    }
    write_new_file(args.output, json_bytes(result))


if __name__ == "__main__":
    main()
