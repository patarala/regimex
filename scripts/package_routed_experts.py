"""Package the frozen routed experts with their validation and independent interval scores."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from regimex.benchmarks import DirectionSemantics
from regimex.data_catalog import analysis_profile_hash
from regimex.direction_quality import (
    COMPOSITE_REFERENCE_POLICY,
    DirectionQualityReport,
    GroupCounts,
    MeasuredCohort,
)
from regimex.directions import DECODER_VERSION, DIRECTION_NAMES, AnalysisConfig
from regimex.model_bundles import ParentModelEvidence, ReferenceIdentity, TrainingEvidence
from regimex.storage import content_hash, json_bytes, output_directory, write_new_file

MODEL_ID = "routed-experts-20261129"
PORTABLE_MANIFEST = "84706255f3b57b3c9b803c2cf37796c108aff93bb328b997294446b3d385a006"
CALIBRATION_RECEIPT = "e6588e4ee96dcee22271e8bdc8a817c2c626b8888842213f0ee609f9a4d8f076"
EXPERT_CORPUS = "b4f5265b2938c217bed195b6f45ae420f40b44f9f2dc1008a04e91e3e2ffaac7"
CHOICE = "calibrated-trees"
DOMAINS = ("exchange", "drift")
METRIC = "decoded_segment_macro_f1/iou-0.50"


def verified_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Evidence digest differs for {path.name}")
    return data


def verified_json(path: Path, expected: str):
    return json.loads(verified_bytes(path, expected))


def reference(name, labeled_files_sha256, semantics):
    return ReferenceIdentity(
        reference_set_id=name,
        kind="automatic",
        policy=COMPOSITE_REFERENCE_POLICY,
        content_sha256=labeled_files_sha256,
        direction_semantics_sha256=semantics,
    )


def expert_lineage(root, parents, semantics):
    corpus = verified_json(root / "expanded-training-20261129/corpus-digests.json", EXPERT_CORPUS)
    if Counter(row[0] for row in corpus) != {"train": 6144, "validation": 224}:
        raise ValueError("Incomplete expert corpus")
    # These archived records bind both observations and labels. Do not deserialize their pickles.
    refs = {
        split: reference(
            f"expert-{split}",
            content_hash([[r[3], r[5]] for r in corpus if r[0] == split]),
            semantics,
        )
        for split in ("train", "validation")
    }
    sources = {
        "segment": root / "segment-expansion-20261129/runs/6144-three-16-s173/done.json",
        "temporal": root / "full-resolution-20261129/runs/6144-tcn-s11-primary/done.json",
    }
    lineage = []
    for (family, path), weights in zip(sources.items(), parents["weights"], strict=True):
        pin = parents[family]["record_sha256"]
        record = verified_json(path, pin)
        if record["size"] != 6144 or record["weights_sha256"] != weights:
            raise ValueError(f"Unexpected expert training record for {family}")
        lineage.append(
            ParentModelEvidence(
                model_version_id=f"{family}-6144-seed-{record['seed']}",
                manifest_sha256=pin,
                dataset_sha256=EXPERT_CORPUS,
                split_manifest_sha256=EXPERT_CORPUS,
                labels=refs["train"],
                validation_references=refs["validation"],
            )
        )
    return tuple(lineage)


def calibration_evidence(root, metadata):
    folder = root / "long-direction-20261129/adaptation"
    calibration = verified_json(folder / "complete.json", CALIBRATION_RECEIPT)
    originals = root / "large-expert-mixtures-20261129"
    parent = verified_json(originals / "freeze.json", metadata["fitted"]["parent_freeze_sha256"])
    binding = parent["comparisons"]["new"]["binding"]
    parents = verified_json(originals / "new-parents.json", binding["parents_sha256"])
    tree = verified_json(folder / "trees.json", calibration["models"][CHOICE]["receipt_sha256"])
    if (
        tree["sha256"] != metadata["fitted"]["calibration_sha256"]
        or parents["weights"] != [metadata["fitted"][f"{k}_sha256"] for k in ("segment", "tcn")]
        or calibration["sources"]["old_training_cache"] != binding["cache_sha256"]
        or calibration["parent_freeze"] != metadata["fitted"]["parent_freeze_sha256"]
    ):
        raise ValueError("Calibration receipts identify different fitted components")
    audit = verified_json(originals / "data-audit.json", binding["audit_sha256"])
    groups = verified_json(originals / "groups.json", audit["manifest_sha256"])["train"]
    retired_pin = calibration["sources"]["retired_listing"]
    retired = verified_json(
        root / "expanded-training-20261129/confirm/panel-sha256.json", retired_pin
    )
    if len(groups) != 3072 or len(retired) != 288 or tree["fit_series"] != 5464:
        raise ValueError("Incomplete router calibration corpus")
    membership = {"original": [(g["group"], g["sha256"]) for g in groups], "retired": retired}
    return calibration, parents, membership


def interval_counts(counts):
    if len(counts) != 3:
        raise ValueError("Expected counts for three direction classes")
    result = []
    for row in counts:
        if len(row) != 5:
            raise ValueError("Malformed archived interval counts")
        ref, predicted, matched = row[:3]
        if any(type(n) is not int or n < 0 for n in (ref, predicted, matched)) or matched > min(
            ref, predicted
        ):
            raise ValueError("Inconsistent archived interval counts")
        result.append((matched, predicted - matched, ref - matched))
    return tuple(result)


def measured_rows(folder, groups, records, split):
    roster = {}
    identities = set()
    for group in groups:
        if group["split"] != split:
            continue
        key = group["domain"], group["seed"]
        identity = group["observation_identity_sha256"]
        if key in roster or identity in identities:
            raise ValueError("Duplicate group in the sealed cohort")
        roster[key] = group
        identities.add(identity)
    counts = {domain: [] for domain in DOMAINS}
    references = {domain: [] for domain in DOMAINS}
    for line in records.splitlines():
        score = json.loads(line)
        if score["model"] != CHOICE:
            continue
        domain, seed = score["domain"], score["seed"]
        group = roster.pop((domain, seed), None)
        if group is None or any(
            score[k] != group[k] for k in ("length", "steps", "sequences", "split")
        ):
            raise ValueError("Scored group differs from the sealed cohort")
        data = verified_bytes(
            folder / "panels" / split / f"{domain}-{score['length']}-{seed}.json.gz",
            group["sha256"],
        )
        observed = json.loads(gzip.decompress(data))
        truth = observed["truth"] if domain == "exchange" else [s["truth"] for s in observed]
        identity = group["observation_identity_sha256"]
        references[domain].append((identity, content_hash(truth)))
        counts[domain].append(
            GroupCounts(group_sha256=identity, counts=interval_counts(score["counts"]))
        )
    if roster:
        raise ValueError("Scores missing for a sealed group")
    return tuple(
        MeasuredCohort(
            reference="simulator" if domain == "exchange" else "known_direction",
            split="validation" if split == "development" else "independent",
            reference_sha256=content_hash(sorted(references[domain])),
            groups=tuple(sorted(counts[domain], key=lambda g: g.group_sha256)),
        )
        for domain in DOMAINS
    )


def checked_scores(rows, report_scores, protocol_pin):
    report = DirectionQualityReport(
        class_names=DIRECTION_NAMES,
        metric=METRIC,
        bundle_sha256="0" * 64,
        protocol_sha256=protocol_pin,
        rows=rows,
    )
    summary = report.summarize(content_hash(report.model_dump(mode="json")))
    scores = {
        domain: row.interval_macro_f1 for domain, row in zip(DOMAINS, summary.rows, strict=True)
    }
    scores["balanced"] = sum(scores.values()) / 2
    for name, actual in scores.items():
        if not math.isclose(actual, report_scores[name]["f1_50"], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Archived {name} interval F1 differs from the per-group counts")
    return scores


def package(root, destination):
    from regimex.backends.routed_codec import import_portable_bundle
    from regimex.model_contracts import BundleProvenance

    folder = root / "guarded-routing-20261129"
    portable = folder / "inference-bundle"
    metadata = verified_json(portable / "manifest.json", PORTABLE_MANIFEST)
    pins = metadata["evidence"]
    report = verified_json(folder / "report.json", pins["report_sha256"])
    freeze = verified_json(folder / "freeze.json", pins["freeze_sha256"])
    receipt = verified_json(
        folder / "confirmation-receipt.json", pins["confirmation_receipt_sha256"]
    )
    if (
        receipt != {k: pins[k] for k in ("confirmation_sha256", "freeze_sha256")}
        or report["retained"] != CHOICE
        or not report["promote"]
        or freeze["selected"] != CHOICE
        or any(
            report[k] != freeze[k]
            for k in ("development_sha256", "cohorts_sha256", "protocol_sha256")
        )
        or report["confirmation_sha256"] != pins["confirmation_sha256"]
        or report["freeze_sha256"] != pins["freeze_sha256"]
    ):
        raise ValueError("Selection and confirmation receipts differ")
    protocol = verified_json(folder / "protocol.json", freeze["protocol_sha256"])
    cohorts = verified_json(folder / "cohorts-manifest.json", freeze["cohorts_sha256"])
    audit = cohorts["audit"]
    if (
        not audit["complete"]
        or audit["whole_seed_intersection"]
        or audit["split_groups"] != {"development": 192, "confirmation": 720}
    ):
        raise ValueError("Incomplete or overlapping development and confirmation cohorts")
    rows = {}
    scores = {}
    for split in ("development", "confirmation"):
        measurements = verified_bytes(folder / f"{split}.jsonl", report[f"{split}_sha256"])
        rows[split] = measured_rows(folder, cohorts["groups"], measurements, split)
        scores[split] = checked_scores(
            rows[split], report[split][CHOICE], report["protocol_sha256"]
        )

    calibration, parents, membership = calibration_evidence(root, metadata)
    config = AnalysisConfig.model_validate(metadata["decoder"])
    profile_pin = analysis_profile_hash(config)
    semantics = content_hash(
        DirectionSemantics(profile_sha256=profile_pin, decoder_version=DECODER_VERSION).model_dump(
            mode="json"
        )
    )
    seed = calibration["settings"]["trees"]["random_state"]
    training = TrainingEvidence(
        run_id=MODEL_ID,
        dataset_sha256=content_hash(membership),
        split_manifest_sha256=freeze["cohorts_sha256"],
        labels=reference(
            "calibration-labels", content_hash({"labeled_files": membership}), semantics
        ),
        validation_dataset_sha256=content_hash(
            sorted(g.group_sha256 for r in rows["development"] for g in r.groups)
        ),
        validation_references=reference(
            "routing-development",
            content_hash([r.reference_sha256 for r in rows["development"]]),
            semantics,
        ),
        seeds=(seed,),
        selected_seed=seed,
        selection_metric=METRIC,
        validation_segment_macro_f1=scores["development"]["balanced"],
        parent_models=expert_lineage(root, parents, semantics),
    )
    provenance = BundleProvenance(
        model_version_id=MODEL_ID,
        analysis_profile="direction-32/2.2",
        analysis_profile_sha256=profile_pin,
        training=training,
        build_id="routed-calibration-" + PORTABLE_MANIFEST,
        environment_sha256=content_hash(metadata["environment"]),
    )
    with output_directory(destination) as stage:
        manifest = import_portable_bundle(
            portable,
            stage / "bundle",
            portable_manifest_sha256=PORTABLE_MANIFEST,
            provenance=provenance,
        )
        quality = DirectionQualityReport(
            metric=METRIC,
            class_names=DIRECTION_NAMES,
            bundle_sha256=manifest,
            protocol_sha256=report["protocol_sha256"],
            validation_aggregation="equal_reference_weight",
            rows=(*rows["development"], *rows["confirmation"]),
        )
        quality_bytes = json_bytes(quality.model_dump(mode="json"))
        quality.summarize(hashlib.sha256(quality_bytes).hexdigest()).validate_for(
            manifest, training
        )
        write_new_file(stage / "direction-quality.json", quality_bytes)
        write_new_file(
            stage / "provenance.json",
            json_bytes(
                {
                    "portable_manifest_sha256": PORTABLE_MANIFEST,
                    "native_manifest_sha256": manifest,
                    "calibration_receipt_sha256": CALIBRATION_RECEIPT,
                    "router_training": calibration["training_only"],
                    "expert_training": {
                        "groups": parents["expert_groups"],
                        "corpus_sha256": EXPERT_CORPUS,
                        "parents": [p.model_dump(mode="json") for p in training.parent_models],
                    },
                    "router_seed": seed,
                    "selection": protocol["selection"],
                    "previous_experiments": protocol["fitting"],
                    "scoring": (
                        "Pool interval counts within each domain, then give the two domain "
                        "macro-F1 values equal weight."
                    ),
                    "population": audit["split_groups"],
                    "interval_macro_f1": scores,
                    "validation_reference_sets": {
                        r.reference: r.reference_sha256 for r in rows["development"]
                    },
                    "source_receipts": {
                        **pins,
                        "protocol_sha256": report["protocol_sha256"],
                        "cohorts_sha256": report["cohorts_sha256"],
                        "development_sha256": report["development_sha256"],
                    },
                }
            ),
        )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, default=Path("var/verification"))
    parser.add_argument("--output", type=Path, default=Path("release/candidates") / MODEL_ID)
    args = parser.parse_args()
    print(package(args.evidence_root, args.output))
