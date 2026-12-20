"""A sealed export can still contradict the job or the exchange settlement."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from regimex.admin_contracts import GenerationSpec, RawGenerationPlan
from regimex.application.dataset_generation import generate_dataset
from regimex.application.generation import GeneratedSource, verify_generation_provenance
from regimex.data_catalog import DatasetManifest
from regimex.exports import ExportPayloadV2, ExportV2, parse_export_v2, seal_export
from regimex.market_config import MarketConfig, ParticipantProfile
from regimex.market_export import simulate_export
from regimex.market_settlement import MarketSettlement
from regimex.storage import json_bytes


def generate_pairs(
    root: Path, market: MarketConfig, *, mixed: bool = False
) -> tuple[tuple[GeneratedSource, ExportV2], ...]:
    spec = GenerationSpec(
        dataset_id="native",
        plan=RawGenerationPlan(
            seed=17,
            experiment_count=6 if mixed else 3,
            step_count=64,
            market=market,
            population="exchange_and_drift" if mixed else "exchange",
        ),
        generator_version="4.1",
        drift_generator_version="1.0" if mixed else None,
        mixed_recipe_version="2.0" if mixed else None,
    )
    result = generate_dataset(spec, root, "owner")
    manifest = DatasetManifest.model_validate_json(json_bytes(result["manifest"]))
    sources = verify_generation_provenance(
        (root / str(result["provenance_path"])).read_bytes(),
        spec,
        manifest,
        "owner",
        result["assignment_sha256"],
    )
    exports = [
        parse_export_v2((root / item["path"]).read_bytes())
        for item in json.loads(json_bytes(result["snapshots"]))
    ]
    pairs = tuple(zip(sources, exports, strict=True))
    for source, export in pairs:
        source.check_export(export)
    return pairs


@pytest.fixture(scope="module")
def sellers(tmp_path_factory: pytest.TempPathFactory) -> tuple[GeneratedSource, ExportV2]:
    sell = ParticipantProfile(
        count=1,
        sell_probability=1.0,
        buy_probability=0.0,
        hold_probability=0.0,
        price_offset_bps=(0.0, 0.0),
        volume_lots=(2, 4),
    )
    market = MarketConfig(tick_size=0.25, lot_size=0.25, profiles=(sell,), test_participant=sell)
    return generate_pairs(tmp_path_factory.mktemp("sellers"), market)[0]


@pytest.mark.parametrize(
    "damage",
    [
        "shifted_grid",
        "state_revision",
        "quote_provenance",
        "absent_ask",
        "phantom_bid",
        "fractional_tick",
        "fractional_lot",
        "oversize_order",
        "reserve_mismatch",
        "excess_submissions",
    ],
)
def test_native_market_rejects_resealed_inconsistent_observations(
    sellers: tuple[GeneratedSource, ExportV2], damage: str
) -> None:
    source, export = sellers
    fields = export.model_dump(exclude={"content_sha256"})
    first, second, *_, last = fields["observations"]
    if damage == "shifted_grid":
        fields["time_grid"].update(origin=1.0, completed_horizon=65.0)
    elif damage == "state_revision":
        fields["source"]["state_revision"] = "unrelated"
    elif damage == "quote_provenance":
        fields["capabilities"]["historical_quotes"]["provenance"] = "Other market"
    elif damage == "absent_ask":
        last.update(best_ask=None, ask_state="empty")
    elif damage == "phantom_bid":
        last.update(best_bid=99.0, bid_state="observed")
    elif damage == "fractional_tick":
        first["best_ask"] = 100.01
    elif damage == "fractional_lot":
        first["sell_order_volume"] = 1.01
    elif damage == "oversize_order":
        first["sell_order_volume"] = 2.25
        second["sell_order_volume"] -= 0.25
    elif damage == "reserve_mismatch":
        first["sell_order_volume"] += 0.25 if first["sell_order_volume"] < 2 else -0.25
    elif damage == "excess_submissions":
        # Preserve total order counts and volumes, but schedule three sellers in one bin.
        moved = (int(second["sell_order_volume"] * 4) // 2) * 0.25
        first.update(sell_order_count=3, sell_order_volume=first["sell_order_volume"] + moved)
        second.update(sell_order_count=1, sell_order_volume=second["sell_order_volume"] - moved)
    else:
        raise AssertionError(damage)
    altered = seal_export(ExportPayloadV2.model_validate(fields))
    assert altered.content_sha256 != export.content_sha256
    with pytest.raises(ValueError):
        source.check_export(altered)


def test_native_checks_accept_mixed_populations_and_both_books(tmp_path: Path) -> None:
    market = MarketConfig(initial_prices=(25.0, 50.0), tick_size=0.125, lot_size=0.0025)
    pairs = generate_pairs(tmp_path, market, mixed=True)
    assert {len(export.instruments) for _, export in pairs} == {1, 2}
    drift, prices = next((s, e) for s, e in pairs if len(e.instruments) == 1)
    fields = prices.model_dump(exclude={"content_sha256"})
    fields["observations"][0]["trade_volume"] = 1.0
    with pytest.raises(ValueError, match="paired prices"):
        drift.check_export(seal_export(ExportPayloadV2.model_validate(fields)))


def test_fully_executed_orders_cannot_also_have_cancelled_remainders() -> None:
    sell = ParticipantProfile(
        count=1,
        sell_probability=1.0,
        buy_probability=0.0,
        hold_probability=0.0,
        price_offset_bps=(0.0, 0.0),
        volume_lots=(2, 2),
    )
    buy = sell.model_copy(update={"sell_probability": 0.0, "buy_probability": 1.0})
    market = MarketConfig(profiles=(sell,), test_participant=buy)
    export, audit = simulate_export(
        market, seed=17, steps=64, configuration_id="full-fills", run_id="trade-every-step"
    )
    settlement = MarketSettlement.checked(market, audit, 64)
    assert settlement.trades == 64
    altered = replace(settlement, cancellations=1)
    with pytest.raises(ValueError, match="cancellation"):
        altered.check_export(export)
    fields = export.model_dump(exclude={"content_sha256"})
    fields["observations"][0]["trade_volume"] = 0.01
    changed = seal_export(ExportPayloadV2.model_validate(fields))
    with pytest.raises(ValueError, match="Unfilled volume"):
        settlement.check_export(changed)
    fields["observations"][0]["trade_volume"] = 0.03
    excessive = seal_export(ExportPayloadV2.model_validate(fields))
    with pytest.raises(ValueError, match="Partial executions"):
        settlement.check_export(excessive)


def test_repeated_values_still_obey_their_current_order_limit(
    sellers: tuple[GeneratedSource, ExportV2],
) -> None:
    source, export = sellers
    fields = export.model_dump(exclude={"content_sha256"})
    # 1.5 units are six valid lots for two orders, too many for a single one.
    fields["observations"][0]["sell_order_volume"] = 1.5
    fields["observations"][1].update(sell_order_count=1, sell_order_volume=1.5)
    changed = seal_export(ExportPayloadV2.model_validate(fields))
    with pytest.raises(ValueError, match="lot range"):
        source.check_export(changed)
