"""Reserve and score independent drift paths for fixed probability blends."""

import argparse
from pathlib import Path

import check_adaptive_gap_transfer as replay
from check_mixed_direction_transfer import NATIVE_BUNDLE, NATIVE_MODEL, NATIVE_SHA, measure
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
    "validation": range(3_961_177_300, 3_961_177_332),
    "test": range(3_961_177_400, 3_961_177_464),
}
FRACTIONS = {"blend-125": 0.125, "blend-250": 0.25, "blend-375": 0.375, "blend-500": 0.5}
PARENTS = {CONTROL: BUNDLE_SHA, NATIVE_MODEL: NATIVE_SHA}


def design():
    return {
        "protocol": {**replay.protocol(), "groups": {k: list(v) for k, v in GROUPS.items()}},
        "scoring_sha256": digest(Path(__file__).with_name("check_forest_training_transfer.py")),
        "fractions": FRACTIONS,
        "parents": PARENTS,
        "final_models": "Release and the selected blend, loaded from their frozen bundles.",
    }


def checked_population(data):
    dataset = DatasetManifest.for_modeling((data / "dataset.json").read_bytes())
    receipt = data / "reservation.json"
    registration, receipt_sha = read_evidence_file(receipt)
    if registration["dataset_sha256"] != dataset.content_sha256:
        raise ValueError("The drift groups and native data do not match their reservations")
    inventory, inventory_sha = read_inventory(data / "prior.json")
    groups = set(GROUPS["validation"]) | set(GROUPS["test"])
    if (
        inventory_sha != registration["prior_sha256"]
        or not groups.issubset(inventory["excluded_seeds"])
        or groups.intersection(m.split_group.seed for m in dataset.members)
    ):
        raise ValueError("The drift groups and native data do not match their reservations")
    return dataset.content_sha256, receipt_sha


def bind_validation(output, data):
    """Link the independent drift evaluation to the native cohort checked for overlap."""
    dataset_sha, receipt_sha = checked_population(data)
    results = output / "validation.json"
    plan_sha = digest(output / "plan.json")
    measured, result_sha = read_evidence_file(results)
    binding = output / "population-binding.json"
    if measured["plan_sha256"] != plan_sha:
        raise ValueError("The drift validation result belongs to another population")
    # Completed historical scores can replay an existing binding. New bindings
    # require the native receipt that was present when the drift paths were scored.
    legacy_binding = binding.exists() and not {"dataset_sha256", "reservation_sha256"}.intersection(
        measured
    )
    native = measured.get("dataset_sha256"), measured.get("reservation_sha256")
    if not legacy_binding and native != (dataset_sha, receipt_sha):
        raise ValueError("The drift validation result belongs to another population")
    evidence = {
        "dataset_sha256": dataset_sha,
        "reservation_sha256": receipt_sha,
        "plan_sha256": plan_sha,
        "validation_sha256": result_sha,
    }
    if binding.exists():
        if replay.read(binding) != evidence:
            raise ValueError("Registered native population binding has changed")
    else:
        write_new_file(binding, json_bytes(evidence))


def score(phase, output, data, comparison, control, native_bundle):
    if phase not in GROUPS:
        raise ValueError("Unknown transfer phase")
    plan = output / "plan.json"
    plan_sha = checked_plan_digest(plan, design())
    dataset_sha, receipt_sha = checked_population(data)
    binding = {
        "plan_sha256": plan_sha,
        "parents": PARENTS,
        "fractions": FRACTIONS,
        "dataset_sha256": dataset_sha,
        "reservation_sha256": receipt_sha,
    }
    selection = comparison / "selection"
    if phase == "validation":
        from evaluate_ensemble_direction import validation_probabilities

        if selection.exists():
            raise ValueError("Model selection is already closed")
        predict = validation_probabilities(control, native_bundle)
        names = (*PARENTS, *FRACTIONS)
    else:
        freeze = selection / "freeze.json"
        frozen, freeze_sha = read_evidence_file(freeze)
        check_native_selection(data, frozen)
        name = frozen["challenger"]
        if name not in FRACTIONS or frozen["control_bundle_sha256"] != BUNDLE_SHA:
            raise ValueError("The frozen comparison does not match the registered candidates")
        backend = AdaptiveBackend()
        models = {
            CONTROL: backend.load_bundle(control, manifest_sha256=BUNDLE_SHA, runtime=RUNTIME),
            name: backend.load_bundle(
                selection / "bundle", manifest_sha256=frozen["bundle_sha256"], runtime=RUNTIME
            ),
        }
        names = tuple(models)
        binding.update(freeze_sha256=freeze_sha, challenger=name)

        def predict(inputs):
            return {key: model.predict(inputs, runtime=RUNTIME) for key, model in models.items()}

    result = output / f"{phase}.json"
    with open_evaluation(output, binding, phase=phase):
        groups = GROUPS[phase]
        results = measure(groups, names, predict)
        if checked_population(data) != (dataset_sha, receipt_sha):
            raise ValueError("Native cohort changed during transfer scoring")
        if phase == "validation" and selection.exists():
            raise ValueError("Selection closed during validation scoring")
        if digest(plan) != binding["plan_sha256"] or (
            phase == "test" and digest(selection / "freeze.json") != binding["freeze_sha256"]
        ):
            raise ValueError("Registered comparison changed during scoring")
        checks = {
            key: replay.gate(results[CONTROL], val)
            for key, val in results.items()
            if key != CONTROL
        }
        write_new_file(
            result,
            json_bytes(
                {
                    **binding,
                    "groups": len(groups),
                    "paired_paths": len(groups) * len(replay.SHAPES) * len(replay.MARKETS),
                    "results": results,
                    "checks": checks,
                }
            ),
        )

    if phase == "test":
        register_frozen_selection(comparison, controlled_final=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reserve", "validation", "bind", "test"))
    parser.add_argument("--data", type=Path, default=Path("var/verification/direction-ensemble-v3"))
    parser.add_argument(
        "--comparison", type=Path, default=Path("var/verification/direction-ensemble-evaluation-v3")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("var/verification/direction-ensemble-transfer-v3")
    )
    parser.add_argument("--control", type=Path, default=BUNDLE)
    parser.add_argument("--native-bundle", type=Path, default=NATIVE_BUNDLE)
    args = parser.parse_args()
    if args.phase == "reserve":
        if (args.comparison / "selection").exists():
            raise ValueError("Register transfer groups before selection")
        write_new_file(args.output / "plan.json", json_bytes(design()))
    elif args.phase == "bind":
        bind_validation(args.output, args.data)
    else:
        score(args.phase, args.output, args.data, args.comparison, args.control, args.native_bundle)
        if args.phase == "validation":
            bind_validation(args.output, args.data)
