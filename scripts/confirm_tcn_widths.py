"""Evaluate the selected TCN-width bundles once on independent synthetic experiments."""

import argparse
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from statistics import mean

import numpy as np
from compare_profile_21 import RUNTIME, sha256, write
from compare_tcn_widths import (
    BASELINE_PARAMETERS,
    DATASET_SHA256,
    POLICY,
    PROFILE,
    WIDTHS,
    best_checkpoints,
    generate,
    width_parameters,
)
from evaluation_receipts import open_evaluation, read_inventory

from regimex.admin_contracts import GenerationSpec, RawGenerationPlan, SplitPolicy
from regimex.application.training import (
    SharedSelectionEvaluator,
    observation_inputs,
    reference_intervals,
)
from regimex.backends.baseline import BaselineBackend
from regimex.backends.tcn import TCNBackend
from regimex.benchmark_contracts import dataset_identity_keys
from regimex.data_catalog import DatasetManifest, ReferencePartition, content_hash
from regimex.directions import is_exchange_direction_policy
from regimex.evaluation import paired_bootstrap
from regimex.json_input import decode_json
from regimex.model_bundles import ModelBundle
from regimex.model_registry import BASELINE_DEFAULT_POLICY
from regimex.storage import output_directory

POPULATIONS = tuple(
    GenerationSpec(
        dataset_id=f"tcn-confirmation-{length}",
        plan=RawGenerationPlan(seed=1604583900 + length, experiment_count=34, step_count=length),
        splits=SplitPolicy(seed=821177000 + length, train_fraction=0.01, validation_fraction=0.95),
    )
    for length in (256, 512)
)
DRAWS, BOOTSTRAP_SEED = 2000, 1729
CONFIRMATION_SHA256 = "33826a9c877dd4da6215fcb8b6a602ccc1eab18f87d6ca5f0b41c0bc2365db1d"


def check_selection(folder: Path, receipt: dict, model, manifest: ModelBundle) -> None:
    evidence = manifest.training
    if manifest.architecture_id == "baseline":
        if (
            model.configuration.parameters != BASELINE_PARAMETERS
            or model.configuration.training_policy != BASELINE_DEFAULT_POLICY
        ):
            raise ValueError("Width comparison requires its registered baseline recipe")
        if receipt["interval_macro_f1"] != evidence.validation_segment_macro_f1:
            raise ValueError("Baseline receipt disagrees with the verified selection")
        return
    width = model.configuration.parameters.channels
    if (
        folder.name != f"tcn-{width}-channels"
        or model.configuration.parameters != width_parameters(width)
        or receipt["channels"] != width
        or model.configuration.training_policy != POLICY
    ):
        raise ValueError("Width comparison requires its registered architecture and update budget")
    per_seed = best_checkpoints(folder)
    selected = max(per_seed, key=lambda row: row["interval_macro_f1"])
    if (
        receipt["per_seed"] != per_seed
        or receipt["mean_interval_macro_f1"] != mean(row["interval_macro_f1"] for row in per_seed)
        or selected["seed"] != evidence.selected_seed
        or selected["interval_macro_f1"] != evidence.validation_segment_macro_f1
    ):
        raise ValueError("Width receipt disagrees with the verified validation checkpoints")


def load_models(fitted: Path, development: DatasetManifest):
    models, manifests = {}, {}
    supervision = None
    for name in ("baseline", *(f"tcn-{width}-channels" for width in WIDTHS)):
        folder = fitted / name
        receipt = decode_json((fitted / f"{name}-validation.json").read_bytes())
        digest = receipt["bundle_sha256"]
        manifest_bytes = (folder / "manifest.json").read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != digest:
            raise ValueError(f"{name} no longer matches its frozen selection")
        manifest = ModelBundle.from_manifest_bytes(manifest_bytes)
        evidence = manifest.training
        backend = BaselineBackend() if name == "baseline" else TCNBackend()
        predictor = backend.load_bundle(folder, manifest_sha256=digest, runtime=RUNTIME)
        if (
            predictor.analysis != PROFILE
            or evidence.dataset_sha256 != development.content_sha256
            or evidence.validation_population_sha256 != development.content_sha256
            or evidence.split_manifest_sha256 != development.split_manifest_sha256
            or evidence.parent_models
            or evidence.additional_training_sources
        ):
            raise ValueError(f"{name} uses a different profile or development population")
        references = (evidence.labels, evidence.validation_references)
        if supervision is not None and references != supervision:
            raise ValueError(
                "Width comparison requires identical training and validation references"
            )
        supervision = references
        check_selection(folder, receipt, predictor, manifest)
        models[name], manifests[name] = predictor, digest
    policy = supervision[1].policy
    if supervision[1].kind != "automatic" or not is_exchange_direction_policy(policy):
        raise ValueError("Confirmation requires replayable automatic exchange validation labels")
    return models, manifests, policy


def length_stratified_draws(
    lengths: dict[str, int], repetitions: int, seed: int
) -> Iterator[list[int]]:
    by_length: dict[int, list[int]] = {}
    for index, key in enumerate(sorted(lengths)):
        by_length.setdefault(lengths[key], []).append(index)
    rng = np.random.default_rng(seed)
    groups = [np.asarray(by_length[key]) for key in sorted(by_length)]
    for _ in range(repetitions):
        yield np.concatenate([rng.choice(group, size=len(group)) for group in groups]).tolist()


def audit_population(
    development: DatasetManifest, fresh: DatasetManifest, exposure: Path | None
) -> dict:
    old_seeds = {m.split_group.seed for m in development.members}
    keys = {content_hash(k) for k in dataset_identity_keys(development.members)}
    inventory_digest = None
    if exposure:
        prior, inventory_digest = read_inventory(exposure)
        prior_seeds = prior.get("excluded_seeds")
        identifiers = prior.get("identity_keys_sha256")
        if not isinstance(prior_seeds, list) or not all(
            type(value) is int and 0 <= value < 2**32 for value in prior_seeds
        ):
            raise ValueError("Exposure seeds must be unsigned 32-bit integers")
        if not isinstance(identifiers, list) or not all(
            isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")
            for value in identifiers
        ):
            raise ValueError("Exposure identities must be SHA-256 digests")
        old_seeds.update(prior["excluded_seeds"])
        keys.update(prior["identity_keys_sha256"])
    seeds = {m.split_group.seed for m in fresh.members}
    if None in seeds:
        raise ValueError("Synthetic confirmation requires a generator seed for every member")
    old_seeds.discard(None)
    new_keys = {content_hash(k) for k in dataset_identity_keys(fresh.members)}
    if len(seeds) != len(fresh.members) or seeds & old_seeds or keys & new_keys:
        raise ValueError("The confirmation cohort repeats a generator seed or an exposed identity")
    return {
        "dataset_sha256": fresh.content_sha256,
        "new_seeds": len(seeds),
        "new_keys": len(new_keys),
        "prior_seeds": len(old_seeds),
        "prior_keys": len(keys),
        "external_inventory_sha256": inventory_digest,
    }


def confirm(fitted: Path, exposure: Path | None) -> None:
    development = DatasetManifest.for_modeling((fitted / "dataset.json").read_bytes())
    if development.content_sha256 != DATASET_SHA256:
        raise ValueError("The models must come from the original width comparison")
    models, manifests, policy = load_models(fitted, development)
    plan = {
        "manifests": manifests,
        "training_dataset_sha256": development.content_sha256,
        "populations": [p.model_dump(mode="json") for p in POPULATIONS],
        "partition": "validation",
        "profile": PROFILE.model_dump(mode="json"),
        "runtime": RUNTIME.model_dump(mode="json"),
        "primary_difference": "TCN 48 minus TCN 32",
        "metric": "decoded interval macro-F1 at IoU >= 0.5",
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_strata": "experiment length",
        "reference_policy": policy,
        "external_inventory_sha256": sha256(exposure) if exposure else None,
        "script_sha256": sha256(Path(__file__)),
    }
    # Persist the frozen inputs across interrupted runs; publish completed outputs together.
    opening = fitted / "confirmation-opening"
    opening.mkdir(exist_ok=True)
    with open_evaluation(opening, plan), output_directory(fitted / "confirmation") as output:
        write(output / "plan.json", plan)
        result = score_confirmation(output, development, exposure, models, plan)
    print(json.dumps(result, indent=2), flush=True)


def score_confirmation(output, development, exposure, models, plan):
    corpus = generate(output, POPULATIONS, "tcn-width-confirmation", CONFIRMATION_SHA256)
    independence = audit_population(development, corpus.dataset, exposure)
    if independence["external_inventory_sha256"] != plan["external_inventory_sha256"]:
        raise ValueError("Exposure inventory changed after the confirmation was opened")
    write(output / "independence.json", independence)
    refs, labels = corpus.references("validation", profile=PROFILE, policy=plan["reference_policy"])
    samples = ReferencePartition(corpus.dataset, refs).load(
        snapshot_reader=corpus.snapshot,
        reference_reader=lambda _, member: labels[member.source_namespace, member.snapshot_id],
    )
    lengths = [s.export.time_grid.step_count for s in samples]
    if len(samples) != 64 or lengths.count(256) != 32 or lengths.count(512) != 32:
        raise ValueError("Unexpected confirmation cohort size or experiment lengths")
    inputs = observation_inputs(samples)
    evaluator = SharedSelectionEvaluator(inputs, reference_intervals(samples), PROFILE, refs.kind)
    scores, counts = {}, {}
    for name, model in models.items():
        report = evaluator.evaluate(model.predict(inputs, runtime=RUNTIME))
        write(output / f"{name}.json", report)
        scores[name] = report["segment_macro_f1"]
        if name in ("tcn-32-channels", "tcn-48-channels"):
            counts[name] = {
                item["experiment_id"]: tuple(
                    np.array(item[field], dtype=np.int64)
                    for field in (
                        "segment_counts",
                        "point_counts",
                        "boundary_counts",
                        "typed_boundary_counts",
                    )
                )
                for item in report["experiment_statistics"]
            }
    difference = paired_bootstrap(
        counts["tcn-32-channels"],
        counts["tcn-48-channels"],
        repetitions=DRAWS,
        seed=BOOTSTRAP_SEED,
        index_samples=length_stratified_draws(
            {item.experiment_id: item.step_count for item in inputs.info}, DRAWS, BOOTSTRAP_SEED
        ),
    )["metrics"]["segment_macro_f1"]
    result = {
        "reference_sha256": refs.content_sha256,
        "experiments": len(samples),
        "instrument_sequences": len(inputs.info),
        "interval_macro_f1": scores,
        "tcn_48_minus_32": difference,
    }
    write(output / "results.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fitted", type=Path, help="Output of compare_tcn_widths.py")
    parser.add_argument(
        "--exposure-index", type=Path, help="Additional prior seed and identity digests."
    )
    args = parser.parse_args()
    confirm(args.fitted, args.exposure_index)
