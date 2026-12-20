"""The supervisor can check settlement evidence without importing the simulator."""

import pytest
from pydantic import ValidationError

from regimex.market_audit import Balance, MarketAudit
from regimex.market_config import MarketConfig, ParticipantProfile


def example() -> tuple[MarketConfig, MarketAudit]:
    trader = ParticipantProfile(count=1, cash=10, asset_lots=5)
    market = MarketConfig(
        initial_prices=(10.0, 20.0),
        tick_size=1,
        lot_size=1,
        profiles=(trader,),
        test_participant=trader,
    )
    receipt = MarketAudit(
        events=8,
        holds=3,
        accepted_orders=5,
        rejected_orders=0,
        self_trade_cancellations=1,
        trades=1,
        initial_cash_units=20,
        initial_asset_lots=(10, 10),
        final_balances=(
            Balance(
                cash_units=0, reserved_cash_units=0, asset_lots=(6, 5), reserved_asset_lots=(0, 0)
            ),
            Balance(
                cash_units=0, reserved_cash_units=20, asset_lots=(4, 5), reserved_asset_lots=(0, 0)
            ),
        ),
    )
    return market, receipt


def test_audit_counts_reserved_cash_and_assets_per_instrument() -> None:
    market, receipt = example()
    receipt.validate_for(market, 4)
    buyer, seller = receipt.final_balances
    reserved = buyer.model_copy(update={"asset_lots": (6, 3), "reserved_asset_lots": (0, 2)})
    receipt.model_copy(update={"final_balances": (reserved, seller)}).validate_for(market, 4)
    swapped = reserved.model_copy(update={"reserved_asset_lots": (2, 0)})
    with pytest.raises(ValueError, match="asset lots"):
        receipt.model_copy(update={"final_balances": (swapped, seller)}).validate_for(market, 4)


@pytest.mark.parametrize(
    "change",
    [
        {"self_trade_cancellations": 5},
        {"holds": 1},
        {"initial_cash_units": 19},
        {"initial_asset_lots": (10,)},
    ],
)
def test_audit_rejects_impossible_opening_or_event_counts(change: dict[str, object]) -> None:
    market, receipt = example()
    with pytest.raises(ValueError):
        receipt.model_copy(update=change).validate_for(market, 4)


def test_audit_rejects_missing_instruments_and_negative_reservations() -> None:
    market, receipt = example()
    buyer, seller = receipt.final_balances
    short = buyer.model_copy(update={"reserved_asset_lots": (0,)})
    with pytest.raises(ValueError, match="instrument count"):
        receipt.model_copy(update={"final_balances": (short, seller)}).validate_for(market, 4)
    with pytest.raises(ValidationError):
        Balance(cash_units=0, reserved_cash_units=0, asset_lots=(6, 6), reserved_asset_lots=(0, -1))


@pytest.mark.parametrize(
    "change",
    [
        {"accepted_orders": 1, "holds": 7, "self_trade_cancellations": 0},
        {"self_trade_cancellations": 4},
        {"trades": 0},
        {"trades": True},
    ],
)
def test_audit_needs_a_counterparty_and_a_trade_to_transfer_assets(
    change: dict[str, object],
) -> None:
    market, receipt = example()
    with pytest.raises(ValueError):
        receipt.model_copy(update=change).validate_for(market, 4)


def test_an_idle_market_cannot_report_outstanding_orders() -> None:
    market, receipt = example()
    buyer = Balance(
        cash_units=10, reserved_cash_units=0, asset_lots=(5, 5), reserved_asset_lots=(0, 0)
    )
    idle = receipt.model_copy(
        update={
            "holds": 8,
            "trades": 0,
            "self_trade_cancellations": 0,
            "accepted_orders": 0,
            "final_balances": (buyer, buyer),
        }
    )
    idle.validate_for(market, 4)
    reserved = buyer.model_copy(update={"cash_units": 5, "reserved_cash_units": 5})
    with pytest.raises(ValueError):
        idle.model_copy(update={"final_balances": (buyer, reserved)}).validate_for(market, 4)
