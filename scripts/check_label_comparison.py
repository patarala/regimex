"""Compare interval scores on the outputs of check_execution_label_quality.py."""

import argparse
import re
from pathlib import Path

import numpy as np
from check_execution_label_quality import LENGTHS, SHAPES
from check_execution_labels import METHODS
from confirm_trend_pauses import STRESS, STRESS_LENGTHS

from regimex.directions import DIRECTION_NAMES
from regimex.json_input import decode_json
from regimex.storage import json_bytes


def macro_f1(counts):
    matched, extra, missed = np.moveaxis(counts, -1, 0)
    total = 2 * matched + extra + missed
    return np.divide(
        2 * matched, total, out=np.zeros_like(total, dtype=float), where=total > 0
    ).mean(-1)


def paired_counts(observations, method, reference, size, steps=None):
    lengths = STRESS_LENGTHS if size == "stress" else (int(size),)
    if steps is not None and (type(steps) is not int or steps not in lengths):
        raise ValueError(f"Unexpected observation grid in {size}")
    # Panels recorded before the row count was saved have only a panel-wide upper bound.
    limit = max(lengths) if steps is None else steps
    counts = {}
    for name in (method, reference):
        raw = observations.get(name)
        if not (
            isinstance(raw, list)
            and len(raw) == 3
            and all(
                isinstance(triple, list)
                and len(triple) == 3
                and all(type(value) is int and 0 <= value <= limit for value in triple)
                for triple in raw
            )
        ):
            raise ValueError(f"Invalid interval counts for {name} in {size}")
        counts[name] = np.asarray(raw, dtype=np.int64)
        matrix = counts[name]
        matched = matrix[:, 0].sum()
        if matched + matrix[:, 1].sum() > limit or matched + matrix[:, 2].sum() > limit:
            raise ValueError(
                f"Interval counts for {name} exceed the number of grid steps in {size}"
            )
    left, right = counts[method], counts[reference]
    if not np.array_equal(left[:, 0] + left[:, 2], right[:, 0] + right[:, 2]):
        raise ValueError("The methods were measured against different reference intervals")
    return counts


# Multinomial weights are int64. Bound the scratch space independently of seed count.
BOOTSTRAP_WEIGHT_BYTES = 4 * 1024**2
BOOTSTRAP_DRAWS = 5000


def bootstrap_views(groups, shapes, views, methods, random):
    n = len(groups)
    counts = {
        (view, method): np.stack(
            [sum(groups[seed][shape, view][method] for shape in shapes) for seed in sorted(groups)]
        )
        for view in views
        for method in methods
    }
    estimates = {key: np.empty(1 + BOOTSTRAP_DRAWS) for key in counts}
    for key, matrix in counts.items():
        estimates[key][0] = macro_f1(matrix.sum(axis=0))
    probabilities = np.full(n, 1 / n)
    batch_size = max(1, BOOTSTRAP_WEIGHT_BYTES // (n * np.dtype(np.int64).itemsize))
    for start in range(0, BOOTSTRAP_DRAWS, batch_size):
        stop = min(BOOTSTRAP_DRAWS, start + batch_size)
        # Paired methods and views must use the same draws.
        weights = random.multinomial(n, probabilities, size=stop - start)
        for key, matrix in counts.items():
            pooled = (weights @ matrix.reshape(n, 9)).reshape(-1, 3, 3)
            estimates[key][1 + start : 1 + stop] = macro_f1(pooled)
    return {view: np.stack([estimates[view, method] for method in methods]) for view in views}


def compare(files, method, reference):
    if method == reference:
        raise ValueError("Select two distinct methods")
    panels = {}
    implementation = None
    resolved_pair = None
    for path in files:
        panel = decode_json(path.read_bytes())
        size = panel["steps"]
        if size in panels or panel["class_order"] != list(DIRECTION_NAMES):
            raise ValueError(f"Repeated panel size or incompatible direction order in {path}")
        hashes = panel["files"]
        if (
            not hashes
            or not isinstance(hashes, dict)
            or not all(
                isinstance(h, str) and re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes.values()
            )
        ):
            raise ValueError(f"Invalid producer fingerprints in {path}")
        if implementation is not None and hashes != implementation:
            raise ValueError("The panels were generated with different implementations")
        methods = panel["methods"]
        if not isinstance(methods, list) or not all(isinstance(m, str) for m in methods):
            raise ValueError(f"Invalid panel methods in {path}")
        if len(set(methods)) != len(methods) or not {method, reference}.issubset(methods):
            raise ValueError(f"The requested methods were not measured in {path}")
        resolved = panel.get("resolved_methods")
        if resolved is not None:
            if (
                not isinstance(resolved, dict)
                or set(resolved) != set(methods)
                or any(not isinstance(value, str) or not value for value in resolved.values())
            ):
                raise ValueError("The panel must identify the implementation of each method")
            pair = resolved[method], resolved[reference]
            if pair[0] == pair[1] or (resolved_pair is not None and pair != resolved_pair):
                raise ValueError("Comparison requires two distinct and consistent label methods")
            resolved_pair = pair
        implementation = hashes
        panels[size] = panel
    sizes = (*map(str, LENGTHS), "stress")
    if set(panels) != set(sizes):
        raise ValueError("Supply one input for each of 256, 512, 1024 and stress")
    random = np.random.default_rng(253071)
    seen = set()
    cells = {}
    supported = {}
    for size in sizes:
        panel = panels[size]
        if type(panel["groups"]) is not int or panel["groups"] < 1:
            raise ValueError(f"Invalid seed group count in {size}")
        groups = {}
        case_lengths = {}
        for row in panel["records"]:
            if type(row["seed"]) is not int or not 0 <= row["seed"] < 2**32:
                raise ValueError(f"Invalid seed identifier in {size}")
            if (
                "steps" in row
                and case_lengths.setdefault((row["seed"], row["shape"]), row["steps"])
                != row["steps"]
            ):
                raise ValueError(f"Paired views use different grid lengths in {size}")
            key = row["shape"], row["view"]
            group = groups.setdefault(row["seed"], {})
            if key in group:
                raise ValueError(f"Repeated shape and view in seed {row['seed']}")
            group[key] = paired_counts(row["counts"], method, reference, size, row.get("steps"))
        if seen.intersection(groups) or len(groups) != panel["groups"] or not groups:
            raise ValueError(f"Repeated or missing seed groups in {size}")
        first_seed = panel.get("first_seed", min(groups))
        if (
            type(first_seed) is not int
            or first_seed != min(groups)
            or max(groups) - first_seed + 1 != len(groups)
        ):
            raise ValueError(
                f"Measured seeds differ from the scheduled contiguous cohort in {size}"
            )
        seen.update(groups)
        views = ["stress"] if size == "stress" else ["complete", "masked"]
        if size == "stress" and any(
            "dense" in [view for _, view in group] for group in groups.values()
        ):
            views += ["dense", "sparse"]
        shapes = STRESS if size == "stress" else SHAPES
        expected = {(shape, view) for shape in shapes for view in views}
        if any(group.keys() != expected for group in groups.values()):
            raise ValueError(f"Incomplete seed group in {size}")
        for view, estimates in bootstrap_views(
            groups, shapes, views, (method, reference), random
        ).items():
            supported[f"{size}/{view}"] = len(groups) >= 2
            cells[f"{size}/{view}"] = estimates
    aggregates = {
        size: np.mean([cells[f"{size}/{view}"] for view in ("complete", "masked")], axis=0)
        for size in sizes[:-1]
    }
    aggregates["known_drift"] = np.mean(list(aggregates.values()), axis=0)
    supported.update({size: supported[f"{size}/complete"] for size in sizes[:-1]})
    supported["known_drift"] = all(supported[size] for size in sizes[:-1])
    aggregates["all_views"] = np.mean(list(cells.values()), axis=0)
    supported["all_views"] = all(supported.values())
    results = {}
    for key, (selected, previous) in (cells | aggregates).items():
        delta = selected - previous
        results[key] = {
            method: float(selected[0]),
            reference: float(previous[0]),
            "difference": float(delta[0]),
            "paired_95_percent": np.quantile(delta[1:], [0.025, 0.975]).tolist()
            if supported[key]
            else None,
        }
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panels", nargs=4, type=Path)
    cli.add_argument("--method", choices=METHODS, default="combined")
    cli.add_argument("--reference", choices=METHODS, default="current")
    args = cli.parse_args()
    if args.method == args.reference:
        cli.error("Select two distinct methods")
    print(json_bytes(compare(args.panels, args.method, args.reference)).decode())


if __name__ == "__main__":
    main()
