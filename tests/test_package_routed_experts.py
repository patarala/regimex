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
    truth = [{"start": 0, "stop": 32, "direction": "growth"}]
    groups = []
    measurements = []
    for domain, seed in (("exchange", 123), ("drift", 124)):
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
    historical["balanced"]["f1_50"] = 0.99
    with pytest.raises(ValueError, match="balanced interval F1"):
        packaging.checked_scores(cohorts, historical, "9" * 64)
    with pytest.raises(ValueError, match="missing"):
        packaging.measured_rows(tmp_path, groups, measurements[0].encode(), "confirmation")
    with pytest.raises(ValueError, match="differs from the sealed cohort"):
        packaging.measured_rows(tmp_path, groups, records + b"\n" + records, "confirmation")
    file.write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest differs"):
        packaging.measured_rows(tmp_path, groups, records, "confirmation")
