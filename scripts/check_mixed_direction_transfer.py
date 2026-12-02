"""Evaluate mixed-supervision forests against drift specified before generating prices."""

import argparse
from pathlib import Path

import check_adaptive_gap_transfer as replay
from check_forest_training_transfer import evaluate_group
from compare_adaptive_intervals import BUNDLE, BUNDLE_SHA, CONTROL
from compare_profile_21 import RUNTIME
from evaluation_receipts import (
    check_native_selection,
    checked_plan_digest,
    open_evaluation,
    read_inventory,
)

from regimex.backends.adaptive import AdaptiveBackend
from regimex.data_catalog import DatasetManifest
from regimex.external_evaluations import read_evidence_file
from regimex.storage import digest, json_bytes, write_new_file
from regimex.terminal_training import register_frozen_selection

GROUPS = {
    "validation": range(3_961_177_100, 3_961_177_132),
    "test": range(3_961_177_200, 3_961_177_264),
}
NATIVE_MODEL = "multiscale-balanced"
NATIVE_SHA = "e60f2a3f4de68436a396e904b1781492df94de5531f1c9b5bf7d55989e6d5495"
MIXED = ("mixed-10", "mixed-25", "mixed-45")
DATA = Path("var/verification/direction-mixed-v2")
COMPARISON = Path("var/verification/direction-mixed-evaluation-v2")
TRANSFER = Path("var/verification/direction-mixed-transfer-v2")
NATIVE_BUNDLE = Path("var/release/direction-large-v1/bundle")


def protocol():
    return {
        "protocol": {**replay.protocol(), "groups": {k: list(v) for k, v in GROUPS.items()}},
        "scoring_sha256": digest(Path(__file__).with_name("check_forest_training_transfer.py")),
        "control_bundle_sha256": BUNDLE_SHA,
        "native_only_bundle_sha256": NATIVE_SHA,
        "validation_models": [CONTROL, NATIVE_MODEL, *MIXED],
        "final_models": "Release and frozen selection from joint validation only.",
    }


def measure(groups, names, predict):
    if not groups or len(set(groups)) != len(groups) or not names or len(set(names)) != len(names):
        raise ValueError("Controlled evaluation requires distinct groups and candidate names")
    totals = {name: replay.Totals() for name in names}
    for index, seed in enumerate(groups):
        evaluate_group(seed, index, predict, totals)
        if (index + 1) % 16 == 0:
            print(f"Scored {index + 1}/{len(groups)} drift groups", flush=True)
    return {name: counters.summary() for name, counters in totals.items()}


def score(phase, output, data, comparison, control, native_bundle):
    if phase not in GROUPS:
        raise ValueError("Unknown transfer phase")
    plan = output / "plan.json"
    selection = comparison / "selection"
    plan_sha = checked_plan_digest(plan, protocol())
    dataset = DatasetManifest.for_modeling((data / "dataset.json").read_bytes())
    seeds = set(GROUPS["validation"]) | set(GROUPS["test"])
    if seeds.intersection(m.split_group.seed for m in dataset.members):
        raise ValueError("Controlled and native evaluation populations overlap")
    prior = data / "prior.json"
    reservation, receipt_sha = read_evidence_file(data / "reservation.json")
    if dataset.content_sha256 != reservation["dataset_sha256"]:
        raise ValueError("Native dataset differs from the reserved population")
    prior_record, prior_sha = read_inventory(prior)
    if prior_sha != reservation["prior_sha256"] or not seeds.issubset(
        prior_record["excluded_seeds"]
    ):
        raise ValueError("Controlled benchmark groups are missing from the native reservation")
    opening = {"plan_sha256": plan_sha, "dataset_sha256": dataset.content_sha256}
    if phase == "validation":
        from evaluate_mixed_direction import load_validation_models

        if selection.exists():
            raise ValueError("Joint validation has already selected a model")
        weights = {name: data / "fitted" / f"{name}.npz" for name in MIXED}
        weights.update(
            {CONTROL: control / "weights.npz", NATIVE_MODEL: native_bundle / "weights.npz"}
        )
        weight_hashes = {k: digest(path) for k, path in weights.items()}
        models = load_validation_models(data, control, native_bundle)
        if set(models) != {CONTROL, NATIVE_MODEL, *MIXED}:
            raise ValueError("Unexpected validation candidates")
        if digest(native_bundle / "manifest.json") != NATIVE_SHA:
            raise ValueError("Unexpected native-only bundle")
    else:
        freeze = selection / "freeze.json"
        frozen, freeze_sha = read_evidence_file(freeze)
        check_native_selection(data, frozen)
        name = frozen["challenger"]
        if name not in (NATIVE_MODEL, *MIXED) or frozen["control_bundle_sha256"] != BUNDLE_SHA:
            raise ValueError("Unexpected final comparison")
        weights = {CONTROL: control / "weights.npz", name: selection / "bundle" / "weights.npz"}
        weight_hashes = {k: digest(path) for k, path in weights.items()}
        backend = AdaptiveBackend()
        models = {
            CONTROL: backend.load_bundle(control, manifest_sha256=BUNDLE_SHA, runtime=RUNTIME),
            name: backend.load_bundle(
                selection / "bundle", manifest_sha256=frozen["bundle_sha256"], runtime=RUNTIME
            ),
        }
        opening.update(freeze_sha256=freeze_sha, challenger=name)
    opening["weights_sha256"] = weight_hashes
    destination = output / f"{phase}.json"
    with open_evaluation(output, opening, phase=phase):

        def predict(inputs):
            return {key: model.predict(inputs, runtime=RUNTIME) for key, model in models.items()}

        groups = GROUPS[phase]
        results = measure(groups, models, predict)
        checks = {k: replay.gate(results[CONTROL], v) for k, v in results.items() if k != CONTROL}
        if opening["weights_sha256"] != {k: digest(path) for k, path in weights.items()}:
            raise ValueError("Model weights changed during scoring")
        if digest(data / "reservation.json") != receipt_sha or digest(prior) != prior_sha:
            raise ValueError("Native exposure inventory changed during scoring")
        if phase == "validation" and selection.exists():
            raise ValueError("Selection closed during validation scoring")
        if digest(plan) != opening["plan_sha256"] or (
            phase == "test" and digest(selection / "freeze.json") != opening["freeze_sha256"]
        ):
            raise ValueError("Registered comparison changed during scoring")
        write_new_file(
            destination,
            json_bytes(
                {
                    **opening,
                    "groups": len(groups),
                    "paired_paths": len(groups) * len(replay.SHAPES) * len(replay.MARKETS),
                    "results": results,
                    "checks": checks,
                }
            ),
        )

    if phase == "test":
        register_frozen_selection(comparison, controlled_final=destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reserve", "validation", "test"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--comparison", type=Path, default=COMPARISON)
    parser.add_argument("--output", type=Path, default=TRANSFER)
    parser.add_argument("--control", type=Path, default=BUNDLE)
    parser.add_argument("--native-bundle", type=Path, default=NATIVE_BUNDLE)
    args = parser.parse_args()
    if args.phase == "reserve":
        if (args.comparison / "selection").exists():
            raise ValueError("Register both populations before model selection")
        write_new_file(args.output / "plan.json", json_bytes(protocol()))
    else:
        score(args.phase, args.output, args.data, args.comparison, args.control, args.native_bundle)
