"""Native mixed datasets retain the oracle, its provenance and partition isolation."""

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import UUID

import pytest
from pydantic import JsonValue, ValidationError

pytest.importorskip("numpy")

from regimex.admin_contracts import (
    DatasetRecord,
    GenerationSpec,
    ReferenceGenerationSpec,
    SplitPolicy,
)
from regimex.application.admin_computation import compute
from regimex.controlled_drift import _simulate, drift_annotations, drift_export
from regimex.data_catalog import (
    DatasetManifest,
    ReferenceSet,
    SnapshotGrid,
    validate_reference_membership,
)
from regimex.directions import (
    DIRECTION_POLICY,
    MIXED_DIRECTION_POLICY,
    MIXED_DIRECTION_POLICY_1_1,
    MIXED_DIRECTION_POLICY_2_1,
    MIXED_DIRECTION_POLICY_2_2,
    MIXED_DIRECTION_POLICY_2_3,
    MIXED_DIRECTION_POLICY_2_4,
    MIXED_DIRECTION_POLICY_2_5,
    PREVIOUS_MIXED_DIRECTION_POLICY,
    AnalysisConfig,
    DirectionAnnotations,
    MixedDirectionPolicy,
)
from regimex.exports import ExportPayloadV2, ExportV2, seal_export
from regimex.market_identity import DRIFT_SOURCE_ID, drift_seed_group, imported_seed_group
from regimex.preparation import PreparationPlan, PreparationRequest
from regimex.segmentation import annotate
from regimex.storage import content_hash, json_bytes


@pytest.mark.parametrize("steps", [64, 95, 96, 257])
def test_controlled_directions_match_latent_signs_on_eligible_rows(steps: int) -> None:
    seen = set()
    masked = False
    config = AnalysisConfig()
    for seed in range(10):
        export, signs = _simulate(seed, steps)
        references = drift_annotations(export, config)
        references.validate_for(SnapshotGrid.from_export(export))
        assert references.policy == MIXED_DIRECTION_POLICY
        for interval in references.intervals:
            if interval.direction is None:
                masked = True
                assert all(
                    row.last_price is None
                    for row in export.observations[interval.start : interval.stop]
                )
                continue
            seen.add(interval.direction.value)
            expected = {"growth": 1, "sideways": 0, "decline": -1}[interval.direction.value]
            assert (signs[interval.start : interval.stop] == expected).all()
    assert seen == {"growth", "decline", "sideways"}
    assert masked


def test_version_one_reproduces_its_saved_export() -> None:
    # Existing catalogs reproduce their oracle from the pinned generator and seed.
    export = drift_export(3, 257)
    assert (
        export.content_sha256 == "e1238b1895497d8fdf339942204ddac5b9c659bf047314122b73ce66e0a3cb21"
    )
    assert [
        (span.start, span.stop, span.direction)
        for span in drift_annotations(export, AnalysisConfig()).intervals
    ] == [(0, 64, "decline"), (64, 96, None), (96, 128, "sideways"), (128, 257, "growth")]


def test_prediction_switch_penalty_preserves_observable_oracle_boundaries() -> None:
    export = drift_export(3, 257)
    config = AnalysisConfig(decoder_switch_penalty=1000)
    references = drift_annotations(export, config)
    references.validate_for(SnapshotGrid.from_export(export))
    assert references.policy_config == config.model_dump(mode="json")
    assert references.intervals == drift_annotations(export, AnalysisConfig()).intervals
    version_2_2 = drift_annotations(export, config, policy=MIXED_DIRECTION_POLICY_2_2)
    assert version_2_2.intervals == references.intervals
    assert content_hash(version_2_2.model_dump(mode="json")) == (
        "b15d165dcee4644816d9592b48bf96cfde0355afe47840661900d9b4b7c39829"
    )
    previous = drift_annotations(export, config, policy=MIXED_DIRECTION_POLICY_2_1)
    assert previous.intervals == references.intervals
    assert content_hash(previous.model_dump(mode="json")) == (
        "2badd85c6ad0be22c333375db494ace332993b385cab529e955e52ef1005df18"
    )
    assert drift_annotations(export, config, policy=MIXED_DIRECTION_POLICY_1_1).intervals == (
        references.intervals
    )
    saved = drift_annotations(export, config, policy=PREVIOUS_MIXED_DIRECTION_POLICY)
    saved.validate_for(SnapshotGrid.from_export(export))
    assert content_hash(saved.model_dump(mode="json")) == (
        "db588b94d41f0ae9988bd3466c650d2e901306afc65de08758374c52fda4a21c"
    )


def test_native_drift_seed_and_oracle_are_reproducible_after_import() -> None:
    export = drift_export(734, 128)
    assert drift_export(734, 128) == export
    assert drift_export(735, 128).source.run_id != export.source.run_id
    assert imported_seed_group(export, None) == drift_seed_group(734)
    with pytest.raises(ValueError, match="seed differs"):
        imported_seed_group(export, drift_seed_group(735))
    payload = ExportPayloadV2.model_validate(export.model_dump(exclude={"content_sha256"}))
    changed = seal_export(
        payload.model_copy(
            update={"producer": export.producer.model_copy(update={"version": "2.0"})}
        )
    )
    with pytest.raises(ValueError, match="differs from its declared"):
        drift_annotations(changed, AnalysisConfig())


def test_mixed_recipe_keeps_snapshots_when_only_the_split_changes(tmp_path: Path) -> None:
    plan = PreparationPlan.create(
        PreparationRequest(
            development=8,
            final=4,
            steps=64,
            population="exchange_and_drift",
        )
    )
    assert plan.mixed_recipe_version == "2.0"
    plan = plan.model_copy(update={"development_seed": 42, "final_seed": 85})
    old = plan.model_dump(mode="json", exclude={"mixed_recipe_version"})
    saved = PreparationPlan.model_validate_json(json_bytes(old))
    assert saved.model_dump(mode="json") == old

    def generate(preparation: PreparationPlan, split_seed: int, name: str) -> DatasetManifest:
        job = preparation.next_job("development", {})
        assert isinstance(job, GenerationSpec)
        spec = job.model_copy(update={"dataset_id": "test", "splits": SplitPolicy(seed=split_seed)})
        path = tmp_path / name
        path.mkdir()
        result = compute({"owner_id": "owner", "spec": spec.model_dump(mode="json")}, path)
        return DatasetManifest.model_validate_json(json_bytes(result["manifest"]))

    # Digest of the unversioned persisted recipe, including exports and partition membership.
    legacy = generate(saved, 3, "legacy")
    assert (
        legacy.content_sha256 == "54789c1459a7eb89127898f550ab14bdde6d5730b30a0752495c1b2b6a6334f4"
    )
    a, b = generate(plan, 3, "first"), generate(plan, 7, "second")
    assert len({m.snapshot_id for m in a.members}) == 8
    assert [m.model_dump(exclude={"partition"}) for m in a.members] == [
        m.model_dump(exclude={"partition"}) for m in b.members
    ]
    assert [m.partition for m in a.members] != [m.partition for m in b.members]
    for manifest in (a, b):
        for partition in ("train", "validation", "test"):
            counts = Counter(m.source_id for m in manifest.members if m.partition == partition)
            assert abs(counts["regimex-exchange"] - counts[DRIFT_SOURCE_ID]) <= 1


@pytest.mark.parametrize(
    "pinned",
    [{}, {"analysis": {"version": "2.3"}}, {"analysis_profile_id": "direction-32/2.3"}],
)
def test_stored_plan_with_no_request_reports_a_validation_error(pinned: dict[str, object]) -> None:
    raw = json_bytes({"development_seed": 11, "final_seed": 43, **pinned})
    with pytest.raises(ValidationError) as error:
        PreparationPlan.model_validate_json(raw)
    assert any(
        item["loc"] == ("request",) and item["type"] == "missing" for item in error.value.errors()
    )


@pytest.mark.parametrize(
    ("mixed", "override"),
    [
        (True, {"drift_generator_version": None}),
        (False, {"drift_generator_version": "1.0"}),
        (False, {"mixed_recipe_version": "2.0"}),
        (True, {"policy": DIRECTION_POLICY}),
        (False, {"policy": MIXED_DIRECTION_POLICY}),
    ],
)
def test_stored_plan_agrees_with_its_sources(mixed: bool, override: dict[str, object]) -> None:
    request = PreparationRequest(
        development=12,
        final=8,
        steps=96,
        population="exchange_and_drift" if mixed else "exchange",
    )
    saved = PreparationPlan.create(request).model_dump(mode="json")
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate_json(json_bytes({**saved, **override}))


def test_stored_plan_rejects_reuse_of_the_development_seed_in_the_final_dataset() -> None:
    request = PreparationRequest(development=12, final=8, steps=96)
    with pytest.raises(ValidationError, match="seeds must differ"):
        PreparationPlan(request=request, development_seed=11, final_seed=11)


@pytest.mark.parametrize("seeds", [None, {"development": 43, "final": 79}])
def test_preparation_requests_cannot_supply_seeds(seeds: object) -> None:
    request = {"development": 12, "final": 8, "steps": 96, "browser_seeds": seeds}
    with pytest.raises(ValidationError, match="extra_forbidden"):
        PreparationRequest.model_validate_json(json_bytes(request))
    assert "browser_seeds" not in PreparationRequest.model_json_schema()["properties"]


def test_preparation_keeps_the_selected_decoder_on_every_partition() -> None:
    fields = {"development": 12, "final": 8, "steps": 96, "analysis_profile_id": "direction-32/2.3"}
    request = PreparationRequest.model_validate(fields)
    plan = PreparationPlan.create(request)
    saved = PreparationPlan.model_validate_json(plan.model_dump_json())
    assert saved.request == request
    for stage in ("train", "validation", "test"):
        job = saved.next_job(stage, {"development": "dev", "final": "final"})
        assert isinstance(job, ReferenceGenerationSpec)
        assert job.analysis_profile_id == "direction-32/2.3"
        assert job.analysis == AnalysisConfig(version="2.3")
        assert job.analysis.decoder_version == "duration-viterbi/1.1"
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate({**plan.model_dump(), "analysis": AnalysisConfig()})
    with pytest.raises(ValidationError):
        PreparationRequest.model_validate({**fields, "analysis_profile_id": "direction-32/2.1"})


@pytest.mark.parametrize("version", ["2.0", "2.1"])
def test_preparation_preserves_the_pinned_profile_on_old_plans_only(version: str) -> None:
    request = PreparationRequest(development=3, final=3, steps=96)
    plan = PreparationPlan.create(request).model_dump(mode="json")
    assert "analysis_profile_id" not in plan["request"]
    plan["analysis"]["version"] = version
    plan["analysis_profile_id"] = f"direction-32/{version}"
    saved = PreparationPlan.model_validate_json(json_bytes(plan))
    assert saved.analysis.version == version
    plan["request"]["analysis_profile_id"] = "direction-32/2.3"
    with pytest.raises(ValidationError, match="differs from its request"):
        PreparationPlan.model_validate_json(json_bytes(plan))


def test_mixed_preparation_seals_balanced_populations_and_reproducible_references(
    tmp_path: Path,
) -> None:
    request = PreparationRequest(
        development=12, final=12, steps=96, population="exchange_and_drift"
    )
    plan = PreparationPlan(
        request=request,
        development_seed=42,
        final_seed=85,
        development_split=SplitPolicy(train_fraction=0.5, validation_fraction=0.25),
    )
    job = plan.next_job("development", {})
    assert isinstance(job, GenerationSpec)
    assert job.plan.population == "exchange_and_drift"
    assert job.drift_generator_version == "1.0"
    assert plan.policy == MIXED_DIRECTION_POLICY == "exchange-and-drift/2.6"
    for policy in (
        PREVIOUS_MIXED_DIRECTION_POLICY,
        MIXED_DIRECTION_POLICY_2_2,
        MIXED_DIRECTION_POLICY_2_3,
        MIXED_DIRECTION_POLICY_2_4,
        MIXED_DIRECTION_POLICY_2_5,
    ):
        old_plan = PreparationPlan.model_validate_json(
            json_bytes({**plan.model_dump(mode="json"), "policy": policy})
        )
        pending = old_plan.next_job("validation", {"development": "development"})
        assert isinstance(pending, ReferenceGenerationSpec)
        assert pending.saved_policy == policy
    final = plan.next_job("test", {"final": "final"})
    assert isinstance(final, ReferenceGenerationSpec) and final.policy == MIXED_DIRECTION_POLICY
    legacy = PreparationRequest(development=12, final=12, steps=96, population="exchange")
    assert legacy.model_dump(mode="json") == {"development": 12, "final": 12, "steps": 96}
    assert "population" not in job.plan.model_copy(update={"population": "exchange"}).model_dump(
        mode="json"
    )

    generated = tmp_path / "generation"
    generated.mkdir()
    result = compute({"owner_id": "owner", "spec": job.model_dump(mode="json")}, generated)
    manifest = DatasetManifest.model_validate_json(json_bytes(result["manifest"]))
    snapshots = result["snapshots"]
    assert isinstance(snapshots, list)
    ids = []
    for item in snapshots:
        assert isinstance(item, dict) and isinstance(item["snapshot_id"], str)
        ids.append(UUID(item["snapshot_id"]))
    dataset = DatasetRecord(
        dataset_id=job.dataset_id,
        owner_id="owner",
        manifest=manifest,
        snapshot_ids=tuple(ids),
        created_at=datetime.now(UTC),
    )
    manifest.require_native_seed_groups()
    assert len({member.split_group.seed for member in manifest.members}) == 12
    populations = Counter(member.source_id for member in manifest.members)
    assert populations == {DRIFT_SOURCE_ID: 6, "regimex-exchange": 6}
    for partition in ("train", "validation", "test"):
        counts = Counter(
            member.source_id for member in manifest.members if member.partition == partition
        )
        assert abs(counts[DRIFT_SOURCE_ID] - counts["regimex-exchange"]) <= 1
    reference = plan.next_job("train", {"development": job.dataset_id})
    assert isinstance(reference, ReferenceGenerationSpec)
    # The input paths point into generation's output. A reference attempt writes its own output/.
    inputs: list[JsonValue] = []
    exports = {}
    for member, item in zip(manifest.members, snapshots, strict=True):
        assert isinstance(item, dict) and isinstance(item["path"], str)
        path = Path("generation") / item["path"]
        export = ExportV2.model_validate_json((tmp_path / path).read_bytes())
        exports[export.source.snapshot_id] = export
        inputs.append({**item, "path": str(path)})
        if member.partition != "train":
            # Unselected exports must never be opened, even if a caller materialized extras.
            (tmp_path / path).write_text("unselected")
    marked = compute(
        {
            "owner_id": "owner",
            "spec": reference.model_dump(mode="json"),
            "inputs": {"dataset": dataset.model_dump(mode="json"), "snapshots": inputs},
        },
        tmp_path,
    )
    references = ReferenceSet.model_validate_json(json_bytes(marked["references"]))
    validate_reference_membership(manifest, references)
    assert references.policy == MIXED_DIRECTION_POLICY
    annotations = marked["annotations"]
    assert isinstance(annotations, list)
    for item in annotations:
        assert (
            isinstance(item, dict)
            and isinstance(item["path"], str)
            and isinstance(item["snapshot_id"], str)
        )
        export = exports[item["snapshot_id"]]
        actual = DirectionAnnotations.model_validate_json((tmp_path / item["path"]).read_bytes())
        expected = (
            drift_annotations(export, reference.analysis)
            if export.source.source_id == DRIFT_SOURCE_ID
            else annotate(
                SnapshotGrid.from_export(export), reference.analysis, policy=DIRECTION_POLICY
            )
        )
        assert actual.intervals == expected.intervals
        assert actual.policy == MIXED_DIRECTION_POLICY


def test_oracle_checks_the_actual_observations_when_export_digest_is_stale() -> None:
    export = drift_export(3, 128)
    changed = export.observations[0].model_copy(update={"last_price": 123.45})
    stale = export.model_copy(update={"observations": (changed, *export.observations[1:])})
    with pytest.raises(ValueError, match="differs from its declared"):
        drift_annotations(stale, AnalysisConfig())


@pytest.mark.parametrize("change", ["trade_count", "time_grid", "observation_type", "digest"])
def test_drift_replay_requires_the_original_numeric_types_and_digest(change: str) -> None:
    export = drift_export(17, 128)
    if change == "trade_count":
        first = export.observations[0]
        assert first.trade_count == 1
        row = first.model_copy(update={"trade_count": True})
        modified = export.model_copy(update={"observations": (row, *export.observations[1:])})
    elif change == "time_grid":
        grid = export.time_grid.model_copy(update={"origin": -0.0})
        modified = export.model_copy(update={"time_grid": grid})
    elif change == "observation_type":
        first = export.observations[0]
        row = first.model_copy(update={"trade_count": 1.0})
        modified = export.model_copy(update={"observations": (row, *export.observations[1:])})
    else:
        modified = export.model_copy(update={"content_sha256": "0" * 64})
    if change != "digest":
        assert modified == export
    with pytest.raises(ValueError, match="differs from its declared"):
        drift_annotations(modified, AnalysisConfig())


def test_each_saved_mixed_reference_replays_its_exchange_rule() -> None:
    from regimex.directions import (
        SAVED_DIRECTION_POLICIES,
        exchange_policy,
        is_mixed_direction_policy,
    )

    expected = {
        "exchange-and-drift/1.0": "retrospective-directions/3.1",
        "exchange-and-drift/1.1": "retrospective-directions/3.1",
        "exchange-and-drift/2.0": "retrospective-directions/4.0",
        "exchange-and-drift/2.1": "retrospective-directions/4.1",
        "exchange-and-drift/2.2": "retrospective-directions/4.2",
        "exchange-and-drift/2.3": "retrospective-directions/4.3",
        "exchange-and-drift/2.4": "retrospective-directions/4.4",
        "exchange-and-drift/2.5": "retrospective-directions/4.5",
        "exchange-and-drift/2.6": "retrospective-directions/4.6",
    }
    assert {p for p in SAVED_DIRECTION_POLICIES if is_mixed_direction_policy(p)} == expected.keys()
    for policy, exchange in expected.items():
        saved = ReferenceGenerationSpec.model_validate(
            {
                "dataset_id": "d",
                "reference_set_id": "r",
                "partition": "validation",
                "policy": policy,
            }
        )
        assert saved.saved_policy == policy
        assert is_mixed_direction_policy(saved.saved_policy)
        assert exchange_policy(saved.saved_policy) == exchange


def test_oracle_cannot_issue_references_with_an_exchange_policy() -> None:
    with pytest.raises(ValueError, match="mixed reference policy"):
        drift_annotations(
            drift_export(7, 64),
            AnalysisConfig(),
            policy=cast(MixedDirectionPolicy, DIRECTION_POLICY),
        )


def test_drift_rejects_seed_that_cannot_round_trip_in_run_identity() -> None:
    from regimex.controlled_drift import drift_export

    with pytest.raises(ValueError, match="32-bit seed"):
        drift_export(True, 64)
