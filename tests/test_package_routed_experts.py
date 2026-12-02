"""Recompute the archived routed expert scores using the service's interval count contract."""

import gzip
import hashlib
import json
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

from regimex.storage import content_hash


@pytest.fixture
def packaging(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module("package_routed_experts")


def test_digest_check_precedes_parsing(packaging: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("invalid json")
    with pytest.raises(ValueError, match="Evidence digest"):
        packaging.verified_json(path, "0" * 64)


@pytest.mark.parametrize(
    "counts",
    [
        [[1, 1, 1, 1, 1]] * 2,
        [[1, 1, 1, 1]] * 3,
        [[1, 1, 2, 1, 1]] * 3,
        [[1, 1, -1, 0, 0]] * 3,
        [[1, True, 1, 1, 1]] * 3,
        [[3, 2, 1, 2, 1.0]] * 3,
        [[3, 2, 2, 0, 0.9]] * 3,
    ],
)
def test_invalid_interval_counts_are_rejected(
    packaging: ModuleType, counts: list[list[int]]
) -> None:
    with pytest.raises(ValueError, match="counts"):
        packaging.interval_counts(counts)


def test_cohort_counts_reproduce_the_two_separate_domain_scores(
    packaging: ModuleType, tmp_path: Path
) -> None:
    folder = tmp_path / "panels/confirmation"
    folder.mkdir(parents=True)
    groups = []
    measurements = []
    for domain, seed in (("exchange", 123), ("drift", 124)):
        labels = ["sideways", "growth", "decline"] * (4 if domain == "exchange" else 1)
        truth = [
            {
                "start": 32 * i // len(labels),
                "stop": 32 * (i + 1) // len(labels),
                "instrument_id": "EUR/USD",
                "direction": name,
            }
            for i, name in enumerate(labels)
        ]
        observations = {"truth": truth} if domain == "exchange" else [{"truth": truth}]
        data = gzip.compress(json.dumps(observations).encode())
        file = folder / f"{domain}-32-{seed}.json.gz"
        file.write_bytes(data)
        group = {
            "domain": domain,
            "seed": seed,
            "length": 32,
            "steps": 32,
            "split": "confirmation",
            "sequences": 1,
        }
        groups.append(
            {
                **group,
                "observation_identity_sha256": content_hash([domain, seed]),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
        matches = [4, 3, 2, 1, 2.0] if domain == "exchange" else [1, 1, 1, 1, 1.0]
        measurements.append(
            json.dumps({**group, "model": "calibrated-trees", "counts": [matches] * 3})
        )
    records = "\n".join(measurements).encode()
    cohorts = packaging.measured_rows(tmp_path, groups, records, "confirmation")
    assert [r.reference for r in cohorts] == ["simulator", "known_direction"]
    assert [r.split for r in cohorts] == ["independent", "independent"]
    assert cohorts[0].groups[0].counts == ((2, 1, 2),) * 3
    assert cohorts[1].groups[0].counts == ((1, 0, 0),) * 3
    expected = {"exchange": 4 / 7, "drift": 1, "balanced": (4 / 7 + 1) / 2}
    historical = {name: {"f1_50": value} for name, value in expected.items()}
    assert packaging.checked_scores(cohorts, historical, "9" * 64) == expected
    assert packaging.checked_scores(cohorts[::-1], historical, "9" * 64) == expected
    wrong = json.loads(measurements[0])
    wrong["counts"][0][0] += 1
    inconsistent = (json.dumps(wrong) + "\n" + measurements[1]).encode()
    with pytest.raises(ValueError, match="scored support"):
        packaging.measured_rows(tmp_path, groups, inconsistent, "confirmation")
    historical["balanced"]["f1_50"] = 0.99
    with pytest.raises(ValueError, match="balanced interval F1"):
        packaging.checked_scores(cohorts, historical, "9" * 64)
    with pytest.raises(ValueError, match="missing"):
        packaging.measured_rows(tmp_path, groups, measurements[0].encode(), "confirmation")
    with pytest.raises(ValueError, match="differs from the sealed cohort"):
        packaging.measured_rows(tmp_path, groups, records + b"\n" + records, "confirmation")
    wrong_group = {**groups[-1], "steps": 64}
    wrong_record = json.loads(measurements[-1]) | {"steps": 64}
    with pytest.raises(ValueError, match="population differs"):
        packaging.measured_rows(
            tmp_path, [wrong_group], json.dumps(wrong_record).encode(), "confirmation"
        )
    file.write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest differs"):
        packaging.measured_rows(tmp_path, groups, records, "confirmation")


def test_repeated_observations_cannot_cross_the_expert_validation_split(
    packaging: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = [
        [split, "market", ordinal, f"{split}-{ordinal}", f"{split}-{ordinal}", ""]
        for split, size in (("train", 6144), ("validation", 224))
        for ordinal in range(size)
    ]
    data[-1][4] = data[0][4]
    monkeypatch.setattr(packaging, "verified_json", lambda *args: data)
    with pytest.raises(ValueError, match="repeats an experiment or observation"):
        packaging.expert_lineage(tmp_path, {}, "0" * 64)


def test_failed_disjointness_audit_cannot_certify_router_calibration(
    packaging: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fitted = {
        "segment_sha256": "s",
        "tcn_sha256": "t",
        "calibration_sha256": "c",
        "parent_freeze_sha256": "p",
    }
    records = {
        "complete.json": {
            "models": {packaging.CHOICE: {"receipt_sha256": "c"}},
            "sources": {"old_training_cache": "cache"},
            "parent_freeze": "p",
        },
        "freeze.json": {
            "comparisons": {
                "new": {
                    "binding": {"parents_sha256": "p", "cache_sha256": "cache", "audit_sha256": "a"}
                }
            }
        },
        "trees.json": {"sha256": "c"},
        "new-parents.json": {"weights": ["s", "t"]},
        "data-audit.json": {
            "complete": True,
            "exact_disjoint": True,
            "moving_signal_disjoint": False,
        },
    }
    monkeypatch.setattr(packaging, "verified_json", lambda path, pin: records[path.name])
    with pytest.raises(ValueError, match="completed disjointness audit"):
        packaging.calibration_evidence(tmp_path, {"fitted": fitted})
