"""Measure changes to frozen direction-32/2.1 predictions on paired incomplete exports."""

import argparse
import hashlib
import platform
from importlib.metadata import version
from itertools import batched
from pathlib import Path

import numpy as np

from regimex.admin_contracts import GenerationSpec, RawGenerationPlan
from regimex.application.analysis_computation import snapshot_inputs
from regimex.application.dataset_generation import generate_dataset
from regimex.backends.baseline import BaselineBackend
from regimex.backends.tcn import TCNBackend
from regimex.benchmark_contracts import dataset_identity_keys
from regimex.data_catalog import (
    DatasetManifest,
    SnapshotGrid,
    SourceSnapshot,
    content_hash,
    create_snapshot_member,
)
from regimex.directions import (
    DIRECTION_NAMES,
    PREVIOUS_DIRECTION_POLICY,
    AnalysisConfig,
    is_exchange_direction_policy,
)
from regimex.evaluation import probabilities_valid, validate_interval_grid
from regimex.export_robustness import (
    INSUFFICIENT,
    NO_TRADES,
    SCENARIOS,
    WINDOW,
    masked_export,
    paired_metrics,
    statuses,
)
from regimex.exports import load_export_v2
from regimex.json_input import decode_json
from regimex.model_bundles import ModelBundle
from regimex.model_registry import InferenceRuntime
from regimex.observation_availability import known_no_executions
from regimex.segmentation import annotate, decode
from regimex.storage import json_bytes, output_directory, write_new_file

DATASET_SHA256 = "a8f58746e20f3a55809233e0c18671aaf700e257b489b470e3966d68c3657d79"
GENERATION = GenerationSpec(
    dataset_id="incomplete-exports-21",
    plan=RawGenerationPlan(seed=318751406, experiment_count=48, step_count=512),
)
PROFILE = AnalysisConfig(version="2.1")
RUNTIME = InferenceRuntime(threads=2, max_batch_size=8)


def prepare_masked_members(paths, members, *, scenarios=SCENARIOS):
    variants = []
    for path, member in zip(paths, members, strict=True):
        pristine = member.bind_export(load_export_v2(path)).export
        for scenario in scenarios:
            export = masked_export(pristine, scenario)
            source = SourceSnapshot(
                source_namespace=member.source_namespace,
                split_group=member.split_group,
                export=export,
            )
            variants.append(create_snapshot_member(source, member.partition))
            directory = path.parent / scenario
            directory.mkdir(exist_ok=True)
            (directory / path.name).write_bytes(json_bytes(export.model_dump(mode="json")))
    return tuple(variants)


def registered_views(paths, members, variants, *, scenarios=SCENARIOS):
    """Load the reserved pristine export and its masked counterparts for scoring."""
    batches = batched(variants, len(scenarios), strict=True)
    for path, member, group in zip(paths, members, batches, strict=True):
        pristine = member.bind_export(load_export_v2(path)).export
        masked = {}
        for scenario, variant in zip(scenarios, group, strict=True):
            if (
                variant.source_namespace != member.source_namespace
                or variant.source_id != member.source_id
                or variant.run_id != member.run_id
                or variant.split_group != member.split_group
                or variant.partition != member.partition
                or variant.instrument_ids != member.instrument_ids
                or variant.step_count != member.step_count
            ):
                raise ValueError(
                    "Masked and original views must belong to the same experiment and grid"
                )
            view = variant.bind_export(load_export_v2(path.parent / scenario / path.name)).export
            if view.content_sha256 != masked_export(pristine, scenario).content_sha256:
                raise ValueError("Masked data do not implement the reserved scenario")
            masked[scenario] = view
        yield pristine, masked


def _prepare(output, bundles, history, policy):
    index_bytes = history.read_bytes() if history else None
    freeze = decode_json((bundles / "freeze.json").read_bytes())
    protocol = {
        "generation": GENERATION.model_dump(mode="json"),
        "profile": PROFILE.model_dump(mode="json"),
        "runtime": RUNTIME.model_dump(mode="json"),
        "bundles": freeze["bundles"],
        "window": WINDOW,
        "scenarios": SCENARIOS,
        "reference_policy": policy,
        "reference": "Automatic direction-32/2.1 intervals on each pristine instrument",
        "metrics": [
            "Common reference-eligible direction coverage: point macro-F1 and changed directions",
            "Original grid: lost and gained coverage, no_trades and insufficient_data",
            "Perturbed region: fixed window for gaps; entire grid for price_only.",
            "Status on affected steps, observed zero executions, and pristine no_trades.",
        ],
        "history_sha256": hashlib.sha256(index_bytes).hexdigest() if index_bytes else None,
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scikit-learn", "torch")},
        },
    }
    (output / "protocol.json").write_bytes(json_bytes(protocol))
    generated = generate_dataset(GENERATION, output, "incomplete-exports")
    dataset = DatasetManifest.for_modeling(json_bytes(generated["manifest"]))
    if dataset.content_sha256 != DATASET_SHA256:
        raise ValueError("Generated data differ from the recorded population")
    paths = [output / item["path"] for item in generated["snapshots"]]
    variants = prepare_masked_members(paths, dataset.members)
    (output / "masked-members.json").write_bytes(
        json_bytes([member.model_dump(mode="json") for member in variants])
    )
    seeds = {member.split_group.seed for member in dataset.members}
    identities = {content_hash(key) for key in dataset_identity_keys(dataset.members)}
    all_identities = identities | {content_hash(key) for key in dataset_identity_keys(variants)}
    receipt = {
        "pristine_keys": len(identities),
        "masked_exports": len(variants),
        "dataset_sha256": dataset.content_sha256,
        "new_seeds": sorted(seeds),
        "new_identity_keys_sha256": sorted(all_identities),
    }
    if index_bytes is not None:
        index = decode_json(index_bytes)
        if seeds.intersection(index["excluded_seeds"]) or all_identities.intersection(
            index["identity_keys_sha256"]
        ):
            raise ValueError("Generated experiments overlap the exposure index; scoring stopped")
        successor = {
            **index,
            "previous_sha256": protocol["history_sha256"],
            "scope": "Prior exposures and the pristine and masked incomplete-export snapshots.",
            "current_dataset_paths": ["dataset.json"],
            "excluded_seeds": sorted(set(index["excluded_seeds"]).union(seeds)),
            "identity_keys_sha256": sorted(
                set(index["identity_keys_sha256"]).union(all_identities)
            ),
        }
        (output / "exposure-index.json").write_bytes(json_bytes(successor))
        receipt.update(
            prior_seeds=len(index["excluded_seeds"]),
            prior_identity_keys=len(index["identity_keys_sha256"]),
        )
    (output / "dataset.json").write_bytes(json_bytes(generated["manifest"]))
    (output / "reservation.json").write_bytes(json_bytes(receipt))
    return freeze["bundles"], [p.relative_to(output) for p in paths], dataset.members, variants


def prepare(output, bundles, history, policy=PREVIOUS_DIRECTION_POLICY):
    with output_directory(output) as stage:
        ids, paths, members, variants = _prepare(stage, bundles, history, policy)
    return ids, registered_views([output / path for path in paths], members, variants)


def dense_states(intervals, steps):
    if not intervals or steps < 1:
        raise ValueError("Expected a complete nonempty instrument grid")
    validate_interval_grid(tuple(intervals), intervals[0].instrument_id, steps)
    states = np.empty(steps, dtype=np.int64)
    for item in intervals:
        if item.direction is None:
            state = NO_TRADES if item.status == "no_trades" else INSUFFICIENT
        else:
            state = DIRECTION_NAMES.index(item.direction.value)
        states[item.start : item.stop] = state
    return states


def predictions(model, inputs):
    probabilities = model.predict(inputs, runtime=RUNTIME)
    probabilities_valid(probabilities, inputs.row_count)
    start = 0
    states = []
    for rows in inputs.observations:
        stop = start + len(rows)
        intervals = decode(probabilities[start:stop], rows, model.analysis)
        states.append(dense_states(intervals, len(rows)))
        start = stop
    return np.concatenate(states)


def evaluate(views, models, *, policy=PREVIOUS_DIRECTION_POLICY):
    series = {name: {key: [] for key in ("pristine", *SCENARIOS)} for name in models}
    reference, windows, zeros = [], [], []
    instruments = 0
    experiments = 0
    identities = set()
    for export, masked in views:
        if export.content_sha256 in identities:
            raise ValueError("The robustness cohort contains a repeated pristine export")
        identities.add(export.content_sha256)
        experiments += 1
        inputs = snapshot_inputs(export)
        annotations = annotate(SnapshotGrid.from_export(export), PROFILE, policy=policy)
        for info, rows in zip(inputs.info, inputs.observations, strict=True):
            intervals = [i for i in annotations.intervals if i.instrument_id == info.instrument_id]
            reference.append(dense_states(intervals, len(rows)))
            windows.append([WINDOW[0] <= row.step < WINDOW[1] for row in rows])
            zeros.append([known_no_executions(row) for row in rows])
            instruments += 1
        if set(masked) != set(SCENARIOS):
            raise ValueError("Missing or unexpected masked view for a paired experiment")
        for name, model in models.items():
            series[name]["pristine"].append(predictions(model, inputs))
        for scenario, variant in masked.items():
            masked_inputs = snapshot_inputs(variant)
            for name, model in models.items():
                series[name][scenario].append(predictions(model, masked_inputs))
    target = np.concatenate(reference)
    window = np.concatenate(windows)
    zero = np.concatenate(zeros)
    result = {}
    for name, variants in series.items():
        pristine = np.concatenate(variants["pristine"])
        result[name] = {
            scenario: paired_metrics(
                target,
                pristine,
                np.concatenate(variants[scenario]),
                np.ones_like(window) if scenario == "price_only" else window,
                zero,
            )
            for scenario in SCENARIOS
        }
    return {
        "experiments": experiments,
        "instrument_series": instruments,
        "models": result,
        "reference_status": statuses(target),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundles", type=Path, required=True, help="Comparison folder with freeze.json"
    )
    parser.add_argument(
        "--exposure-index",
        type=Path,
        help="Historical seed and identity hashes for an independent overlap audit",
    )
    parser.add_argument("--output", type=Path, required=True, help="New directory for run evidence")
    args = parser.parse_args()
    digests = decode_json((args.bundles / "freeze.json").read_bytes())["bundles"]
    models = {
        name: backend.load_bundle(
            args.bundles / name, manifest_sha256=digests[name], runtime=RUNTIME
        )
        for name, backend in (("baseline", BaselineBackend()), ("tcn", TCNBackend()))
    }
    if any(model.analysis != PROFILE for model in models.values()):
        raise ValueError("The bundles must use direction-32/2.1 with the frozen configuration")
    policies = {
        ModelBundle.model_validate_json(
            (args.bundles / name / "manifest.json").read_bytes()
        ).training.validation_references.policy
        for name in models
    }
    if len(policies) != 1 or not is_exchange_direction_policy(next(iter(policies))):
        raise ValueError("Both models must use the same automatic exchange reference policy")
    policy = policies.pop()
    reserved, views = prepare(args.output, args.bundles, args.exposure_index, policy)
    if reserved != digests:
        raise ValueError("Frozen bundle identities changed during preparation")
    result = evaluate(views, models, policy=policy)
    write_new_file(args.output / "results.json", json_bytes(result))
    print(args.output / "results.json")


if __name__ == "__main__":
    main()
