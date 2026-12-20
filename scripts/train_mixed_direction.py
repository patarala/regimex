"""Fit forests against mixtures of native profile labels and independent latent drift."""

import argparse
import hashlib
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from evaluation_receipts import read_inventory
from latent_direction_training import (
    FIRST_SEED,
    LENGTHS,
    PATHS,
    SOURCE_ID,
    generate,
    observations,
    recipe,
)
from snapshot_locations import snapshot_locations
from train_large_direction import PROFILE, SEED, extract, verify_fit_receipts

from regimex import price_fits
from regimex.backends import adaptive_forest, multiscale_segments, price_segments
from regimex.backends.adaptive import environment
from regimex.data_catalog import (
    DatasetManifest,
    ReferenceSet,
    content_hash,
    validate_reference_membership,
)
from regimex.directions import is_mixed_direction_policy
from regimex.external_evaluations import read_evidence_file
from regimex.model_registry import AdaptiveParameters
from regimex.storage import digest, output_directory, read_file, write_json

MIXTURES = {"mixed-10": 0.10, "mixed-25": 0.25, "mixed-45": 0.45}
PARAMETERS = AdaptiveParameters(
    trees=80, max_depth=15, feature_set="multiscale", sample_weighting="interval"
)


def hashes(prices, counts, targets):
    observation_hash = content_hash(
        {
            "last_price": [None if np.isnan(p) else float(p) for p in prices],
            "trade_count": [None if c < 0 else int(c) for c in counts],
        }
    )
    return observation_hash, content_hash(targets.tolist())


def build_path(index, *, folder):
    seed, steps = FIRST_SEED + index, LENGTHS[index % len(LENGTHS)]
    prices, counts, _, targets = generate(seed, steps, PROFILE)
    path = folder / f"{seed}.npz"
    np.savez_compressed(path, prices=prices, counts=counts, targets=targets)
    observation_hash, target_hash = hashes(prices, counts, targets)
    return {
        "seed": seed,
        "steps": steps,
        "observations_sha256": observation_hash,
        "targets_sha256": target_hash,
        "file_sha256": digest(path),
        "classified_steps": int((targets >= 0).sum()),
    }


def prepare(data, workers):
    with output_directory(data / "latent-training") as dest:
        write_json(dest / "recipe.json", recipe())
        paths = dest / "paths"
        paths.mkdir()
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            records = list(
                pool.map(
                    partial(build_path, folder=paths),
                    range(PATHS),
                    chunksize=8,
                    buffersize=workers * 2,
                )
            )
        manifest = {
            "source_id": SOURCE_ID,
            "experiment_count": len(records),
            "classified_steps": sum(r["classified_steps"] for r in records),
            "recipe_sha256": digest(dest / "recipe.json"),
            "exports_sha256": content_hash(
                [(r["seed"], r["observations_sha256"]) for r in records]
            ),
            "references_sha256": content_hash([(r["seed"], r["targets_sha256"]) for r in records]),
            "members": records,
        }
        write_json(dest / "manifest.json", manifest)


def latent_table(record, *, folder):
    path = folder / "paths" / f"{record['seed']}.npz"
    expected_steps = LENGTHS[(record["seed"] - FIRST_SEED) % len(LENGTHS)]
    maximum = 4096 + 16 * expected_steps
    data = read_file(path, 3 * maximum + 4096)
    if hashlib.sha256(data).hexdigest() != record["file_sha256"]:
        raise ValueError("Latent training file differs from its manifest")
    names = ("prices.npy", "counts.npy", "targets.npy")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sorted(archive.namelist()) != sorted(names):
            raise ValueError("Unexpected latent training archive members")
        arrays = []
        for name in names:
            if archive.getinfo(name).file_size > maximum:
                raise ValueError("Latent training array exceeds its registered grid")
            with archive.open(name) as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError("Unsupported latent array encoding")
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=4096)
                if shape != (expected_steps,) or dtype.kind not in "iuf" or dtype.itemsize > 16:
                    raise ValueError(
                        "Latent training grid differs from the registered seed and length"
                    )
                payload = stream.read()
                if len(payload) != expected_steps * dtype.itemsize:
                    raise ValueError("Latent array size disagrees with its header")
                arrays.append(np.frombuffer(payload, dtype=dtype))
    prices, counts, targets = arrays
    if record["steps"] != expected_steps or any(
        values.shape != (expected_steps,) for values in (prices, counts, targets)
    ):
        raise ValueError("Latent training grid differs from the registered seed and length")
    if targets.dtype.kind not in "iu" or not np.isin(targets, (-1, 0, 1, 2)).all():
        raise ValueError("Latent targets must be integer direction indices or -1")
    if prices.dtype.kind != "f" or np.isinf(prices).any() or np.any(prices <= 0):
        raise ValueError("Latent prices must be positive finite values or NaN")
    if counts.dtype.kind not in "iu" or np.any(counts < -1) or np.any(counts > 2**31 - 1):
        raise ValueError("Latent execution counts must be nonnegative integers or -1")
    if record["classified_steps"] != int((targets >= 0).sum()):
        raise ValueError("Latent classified step count differs from the training targets")
    if hashes(prices, counts, targets) != (record["observations_sha256"], record["targets_sha256"]):
        raise ValueError("Unexpected latent training observations or targets")
    rows = observations(prices, counts)
    return adaptive_forest.training_rows(
        multiscale_segments.features(rows, PROFILE), targets.astype(np.int64, copy=False)
    )


def class_totals(tables, field):
    return np.sum(
        [
            np.bincount(t.table[:, -1].astype(np.int64), weights=getattr(t, field), minlength=3)
            for t in tables
        ],
        axis=0,
    )


def mixture(native, latent, fraction):
    """Keep the class prior fixed while changing each source's share of every class."""
    if not 0 < fraction < 1:
        raise ValueError("Mixed training requires a nonzero share for both sources")
    combined_counts = class_totals(native, "counts") + class_totals(latent, "counts")
    output = []
    for rows, share in ((native, 1 - fraction), (latent, fraction)):
        measured = class_totals(rows, "interval_weights")
        if np.any(measured <= 0):
            raise ValueError("Each training population must contain all three directions")
        multipliers = share * combined_counts / measured
        output.extend(
            replace(
                row,
                interval_weights=row.interval_weights
                * multipliers[row.table[:, -1].astype(np.int64)],
            )
            for row in rows
        )
    return output


def verified_latent_manifest(latent_dir, *, require_current_recipe):
    manifest, _ = read_inventory(latent_dir / "manifest.json")
    records = manifest["members"]
    seeds = [r["seed"] for r in records]
    if (
        seeds != list(range(FIRST_SEED, FIRST_SEED + PATHS))
        or manifest["source_id"] != SOURCE_ID
        or manifest["experiment_count"] != len(records)
        or (require_current_recipe and manifest["recipe_sha256"] != content_hash(recipe()))
        or manifest["recipe_sha256"] != digest(latent_dir / "recipe.json")
        or manifest["classified_steps"] != sum(r["classified_steps"] for r in records)
        or manifest["exports_sha256"]
        != content_hash([(r["seed"], r["observations_sha256"]) for r in records])
        or manifest["references_sha256"]
        != content_hash([(r["seed"], r["targets_sha256"]) for r in records])
        or any(
            type(r["seed"]) is not int
            or r["steps"] != LENGTHS[i % len(LENGTHS)]
            or type(r["classified_steps"]) is not int
            or not 0 <= r["classified_steps"] <= r["steps"]
            for i, r in enumerate(records)
        )
    ):
        raise ValueError("Unexpected latent training membership")
    return manifest


def fit(data, workers):
    folder = data / "train"
    dataset = DatasetManifest.for_modeling((folder / "dataset.json").read_bytes())
    labels = ReferenceSet.model_validate_json((folder / "references.json").read_bytes())
    training_receipt, train_receipt_sha = read_evidence_file(folder / "reservation.json")
    reserve, population_sha = read_evidence_file(data / "reservation.json")
    locations, locations_sha = read_inventory(folder / "locations.json")
    if (
        labels.content_sha256 != reserve["references_sha256"]["train"]
        or labels.partition != "train"
        or labels.kind != "automatic"
        or is_mixed_direction_policy(labels.policy)
        or labels.analysis_profile != PROFILE
        or dataset.content_sha256 != training_receipt["dataset_sha256"]
        or dataset.content_sha256 != reserve["dataset_sha256"]
        or locations_sha != reserve["locations_sha256"]["train"]
    ):
        raise ValueError("Native training partition differs from the reserved population")
    validate_reference_membership(dataset, labels)
    members = [m for m in dataset.members if m.partition == "train"]
    paths = snapshot_locations(locations, members)
    items = [
        (m, ref, paths[m.source_namespace, m.snapshot_id])
        for m, ref in zip(members, labels.members, strict=True)
    ]
    latent_dir = data / "latent-training"
    latent_sha = digest(latent_dir / "manifest.json")
    manifest = verified_latent_manifest(latent_dir, require_current_recipe=True)
    records = manifest["members"]
    if {r["seed"] for r in records}.intersection(m.split_group.seed for m in dataset.members):
        raise ValueError("Overlapping native and latent training seeds")
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        native = []
        native_features = partial(
            extract, folder=folder, reference_policy=labels.policy, feature_sets=("multiscale",)
        )
        for i, block in enumerate(
            pool.map(native_features, items, chunksize=2, buffersize=workers * 2), 1
        ):
            native.extend(block["multiscale"])
            if i % 384 == 0:
                print(f"Extracted {i}/{len(items)} native experiments", flush=True)
        latent = list(
            pool.map(
                partial(latent_table, folder=latent_dir),
                records,
                chunksize=3,
                buffersize=workers * 2,
            )
        )
    census = class_totals(native, "counts").astype(np.int64).tolist()
    additional = {k: v for k, v in manifest.items() if k != "members"}
    additional["manifest_sha256"] = latent_sha
    evidence = {
        "parameters": PARAMETERS.model_dump(mode="json"),
        "feature_version": multiscale_segments.FEATURE_VERSION,
        "seed": SEED,
        "threads": 1,
        "feature_workers": workers,
        "environment": environment(),
        "dataset_sha256": dataset.content_sha256,
        "references_sha256": labels.content_sha256,
        "training_receipt_sha256": train_receipt_sha,
        "population_receipt_sha256": population_sha,
        "training_experiments": len(members),
        "training_sequences": len(native),
        "labeled_steps_by_class": census,
        "additional_labeled_steps_by_class": class_totals(latent, "counts")
        .astype(np.int64)
        .tolist(),
        "source_sha256": {
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("train_large_direction.py"),
                Path(adaptive_forest.__file__),
                Path(multiscale_segments.__file__),
                Path(price_fits.__file__),
                Path(price_segments.__file__),
            )
        },
    }
    with output_directory(data / "fitted") as stage:
        for name, fraction in MIXTURES.items():
            rows = mixture(native, latent, fraction)
            forest = adaptive_forest.fit_training_rows(
                rows,
                interval_weighting=True,
                trees=PARAMETERS.trees,
                max_depth=PARAMETERS.max_depth,
                seed=SEED,
            )
            forest.validate(trees=PARAMETERS.trees, max_depth=PARAMETERS.max_depth)
            path = stage / f"{name}.npz"
            forest.save(path)
            write_json(
                stage / f"{name}.json",
                {
                    **evidence,
                    "weights_sha256": digest(path),
                    "numeric_bytes": forest.numeric_bytes,
                    "additional_training_source": {**additional, "weight_fraction": fraction},
                },
            )
            print(f"Trained {name} ({forest.numeric_bytes:,} numeric bytes)", flush=True)

        verify_fit_receipts(folder, train_receipt_sha, population_sha)
        if digest(latent_dir / "manifest.json") != latent_sha:
            raise ValueError("Latent training membership changed while fitting")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    (prepare if args.phase == "prepare" else fit)(args.data, args.workers)


if __name__ == "__main__":
    main()
