"""Automatic label probes must never change supervised targets or inspect validation data."""

import math
from dataclasses import replace
from decimal import localcontext
from pathlib import Path
from typing import get_args
from unittest.mock import patch

import pytest

np = pytest.importorskip("numpy")


def test_saved_policy_names_and_runtime_rules_cover_the_same_versions() -> None:
    from regimex.directions import (
        DIRECTION_POLICY,
        DIRECTION_RULES,
        MIXED_DIRECTION_POLICY,
        SAVED_DIRECTION_POLICIES,
        AutomaticPolicy,
        MixedDirectionPolicy,
        exchange_policy,
        is_mixed_direction_policy,
    )

    automatic = get_args(AutomaticPolicy.__value__)
    mixed = get_args(MixedDirectionPolicy.__value__)
    assert tuple(DIRECTION_RULES) == automatic
    assert automatic + mixed == SAVED_DIRECTION_POLICIES
    assert exchange_policy(MIXED_DIRECTION_POLICY) == DIRECTION_POLICY
    for policy in mixed:
        assert is_mixed_direction_policy(policy)
        assert exchange_policy(policy) in DIRECTION_RULES


def test_stability_uses_the_full_partition_without_computing_report_statistics() -> None:
    from test_segmentation import experiment

    from regimex.directions import (
        SAVED_DIRECTION_POLICIES,
        AnalysisConfig,
        is_exchange_direction_policy,
        summarize_interval,
    )
    from regimex.segmentation import annotate, annotate_spans

    grid = experiment(
        [100.0 + min(i, 64, 191 - i) for i in range(192)] + [None] * 44 + [100.0] * 44,
        [1] * 236 + [0] * 44,
    )
    profile = AnalysisConfig()
    for policy in SAVED_DIRECTION_POLICIES:
        if not is_exchange_direction_policy(policy):
            continue
        with patch("regimex.segmentation.summarize_interval", wraps=summarize_interval) as stats:
            spans = annotate_spans(grid, profile, policy=policy)
            stats.assert_not_called()
            intervals = annotate(grid, profile, policy=policy).intervals
            assert stats.call_count == len(intervals)
        assert [(s.start, s.stop, s.status, s.direction) for s in spans] == [
            (s.start, s.stop, s.status, s.direction) for s in intervals
        ]
        assert [s.status for s in spans[-2:]] == ["insufficient_data", "no_trades"]


def test_threshold_probes_reuse_the_fit_without_freezing_the_choice_of_offsets() -> None:
    from test_segmentation import experiment

    from regimex.directions import AnalysisConfig
    from regimex.segmentation import annotate_movement_thresholds, annotate_spans
    from regimex.trend_partition import partition_trend

    # Three gently falling plateaus, separated by two upward changes in level.
    # In policy 4.4 the within-level slope clears only the lower threshold.
    grid = experiment([100 * math.exp(0.02 * (i // 20) - 0.00009 * i) for i in range(60)])
    profile = AnalysisConfig()
    thresholds = (0.0045, 0.0055, 0.0045)
    with patch("regimex.segmentation.partition_trend", wraps=partition_trend) as fit:
        variants = annotate_movement_thresholds(
            grid, profile, thresholds, policy="retrospective-directions/4.4"
        )
    fit.assert_called_once()
    assert [spans[0].direction for spans in variants] == ["decline", "growth", "decline"]
    for spans, threshold in zip(variants, thresholds, strict=True):
        config = profile.model_copy(update={"minimum_relative_change": threshold})
        assert spans == annotate_spans(grid, config, policy="retrospective-directions/4.4")
    for invalid in (0.0, 1.0, math.nan):
        with pytest.raises(ValueError, match="Movement thresholds"):
            annotate_movement_thresholds(grid, profile, (invalid,))


def test_coarse_grid_accepts_the_smallest_positive_tick() -> None:
    from test_data_catalog import snapshot

    from regimex.data_catalog import SnapshotGrid
    from regimex.reference_stability import coarsen_prices

    grid = SnapshotGrid.from_export(snapshot(1).export)
    tick = 10 ** -grid.instruments[0].units.price_decimal_places
    tiny = tuple(row.model_copy(update={"last_price": tick}) for row in grid.observations)
    rounded, changed, known = coarsen_prices(replace(grid, observations=tiny))
    assert changed == known == len(tiny)
    assert all(r.last_price == 2 * tick for r in rounded.observations)


def test_coarser_prices_keep_grid_units_missing_and_repeated_values() -> None:
    from test_application_training import source

    from regimex.exports import SnapshotGrid
    from regimex.reference_stability import coarsen_prices

    grid = SnapshotGrid.from_export(source(0).export)
    tick = 10.0 ** -grid.instruments[0].units.price_decimal_places
    values = (tick, tick, 3 * tick, None)
    sample = replace(
        grid,
        observations=tuple(
            row.model_copy(update={"last_price": value})
            for row, value in zip(grid.observations[:4], values, strict=True)
        ),
    )
    rounded, changed, known = coarsen_prices(sample)
    assert (changed, known) == (3, 3)
    assert [row.last_price for row in rounded.observations] == [2 * tick, 2 * tick, 4 * tick, None]
    assert tuple(row.last_price for row in sample.observations) == values
    assert [row.step for row in rounded.observations] == [0, 1, 2, 3]
    assert rounded.instruments == sample.instruments
    expected = coarsen_prices(grid)
    with localcontext(prec=2):
        assert coarsen_prices(grid) == expected


def test_reliability_skips_human_and_controlled_drift_labels() -> None:
    from test_application_training import prepared_data

    from regimex.directions import MIXED_DIRECTION_POLICY
    from regimex.market_identity import DRIFT_SOURCE_ID
    from regimex.reference_stability import stability_weights

    data, _ = prepared_data()
    auto = data.train[0]
    source = auto.export.source.model_copy(update={"source_id": DRIFT_SOURCE_ID})
    drift = auto.model_copy(
        update={
            "export": auto.export.model_copy(update={"source": source}),
            "annotations": auto.annotations.model_copy(update={"policy": MIXED_DIRECTION_POLICY}),
        }
    )
    with (
        patch("regimex.reference_stability.annotate_spans", side_effect=AssertionError),
        patch(
            "regimex.reference_stability.annotate_movement_thresholds", side_effect=AssertionError
        ),
    ):
        np.testing.assert_array_equal(stability_weights((*data.validation, drift)), np.ones(384))


def test_training_only_probes_use_saved_policy_and_match_restored_weights(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from test_application_training import request, training_catalog

    from regimex.application.training import train_candidate
    from regimex.model_registry import (
        ArchitectureRegistry,
        SegmentMoEParameters,
        TrainingPolicy,
        segment_moe_descriptor,
    )
    from regimex.segmentation import annotate_movement_thresholds, annotate_spans

    catalog = training_catalog()
    job = request().model_copy(
        update={
            "architecture_id": "segment-moe",
            "parameters": {"hidden_width": 8, "label_weighting": "stability"},
            "policy": TrainingPolicy(optimizer="adamw", epochs=2, seeds=(11,)),
        }
    )
    with (
        patch("regimex.reference_stability.annotate_spans", wraps=annotate_spans) as coarser,
        patch(
            "regimex.reference_stability.annotate_movement_thresholds",
            wraps=annotate_movement_thresholds,
        ) as probe,
    ):
        train_candidate(
            catalog,
            job,
            tmp_path / "out",
            registry=ArchitectureRegistry((segment_moe_descriptor(),)),
            worker_id="test",
        )
    probe.assert_called_once()
    assert probe.call_args.args[2] == pytest.approx((0.0045, 0.0055))
    for call in probe.call_args_list + coarser.call_args_list:
        assert call.args[0].experiment_id == "fixture-0"
        assert call.kwargs["policy"] == catalog.labels.policy
    assert SegmentMoEParameters().model_dump() == {"hidden_width": 32}


def test_per_step_weights_are_immutable_and_affect_both_target_and_loss() -> None:
    torch = pytest.importorskip("torch")
    from test_tcn_backend import inputs

    from regimex.backends.segment_moe import SegmentTable, TrainingSegments
    from regimex.model_contracts import TrainingInputs

    labels = np.array([0, 1, -1, 2, 0, 2], dtype=np.int64)
    weights = np.array([1.0, 0.5, 1.0, 0.5, 1.0, 1.0])
    observations = inputs("train", (6,))
    data = TrainingInputs(observations, labels, label_weights=weights)
    weights[1] = 1.0
    assert data.label_weights is not None and not data.label_weights.flags.writeable
    table = SegmentTable(
        np.array([[0, 3], [3, 4], [5, 6]], dtype=np.int64),
        torch.zeros((3, 9, 4)),
        torch.zeros((3, 28)),
        6,
    )
    segments = TrainingSegments.from_table(table, data.targets, data.label_weights)
    np.testing.assert_allclose(segments.targets[0].numpy(), [2 / 3, 1 / 3, 0])
    np.testing.assert_allclose(segments.weights.numpy(), [np.sqrt(2) * 0.75, 0.5, 1.0])
    for invalid in [np.ones(5), np.zeros(6), np.full(6, np.nan), np.full(6, 2.0)]:
        with pytest.raises(ValueError, match="Label weights"):
            TrainingInputs(observations, labels, label_weights=invalid)
