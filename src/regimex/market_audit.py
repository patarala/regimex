"""Integer settlement evidence shared by the simulator and publication checks."""

from typing import Annotated

from pydantic import Field

from regimex.contracts import Count, StrictModel
from regimex.market_config import MarketConfig

type LotsByInstrument = tuple[Annotated[int, Field(ge=0)], ...]


class Balance(StrictModel):
    cash_units: int = Field(ge=0)
    reserved_cash_units: int = Field(ge=0)
    asset_lots: LotsByInstrument
    reserved_asset_lots: LotsByInstrument


class MarketAudit(StrictModel):
    events: Count
    holds: Count
    accepted_orders: Count
    rejected_orders: Count
    self_trade_cancellations: Count
    trades: Count
    initial_cash_units: int = Field(ge=0)
    initial_asset_lots: LotsByInstrument
    final_balances: tuple[Balance, ...]

    def validate_for(self, market: MarketConfig, steps: int) -> None:
        """Check the receipt against its recipe without replaying the simulation."""
        groups = (*market.profiles, market.test_participant)
        participants = sum(profile.count for profile in groups)
        if (
            len(self.final_balances) != participants
            or self.events != participants * steps
            or self.holds + self.accepted_orders + self.rejected_orders != self.events
            # Every fill consumes at least one order. A cancelled remainder
            # closes an order that was not fully filled.
            or self.trades + self.self_trade_cancellations > self.accepted_orders
        ):
            raise ValueError("Exchange event counts differ from the market configuration.")

        opening_cash = sum(p.count * market.cash_units(p.cash) for p in groups)
        closing_cash = sum(b.cash_units + b.reserved_cash_units for b in self.final_balances)
        if self.initial_cash_units != opening_cash or closing_cash != opening_cash:
            raise ValueError("Market audit does not conserve the configured cash balance.")

        instruments = len(market.initial_prices)
        opening_lots = sum(p.count * p.asset_lots for p in groups)
        if self.initial_asset_lots != (opening_lots,) * instruments:
            raise ValueError("Market audit differs from the opening asset balances.")
        totals = [0] * instruments
        for wallet in self.final_balances:
            if (
                len(wallet.asset_lots) != instruments
                or len(wallet.reserved_asset_lots) != instruments
            ):
                raise ValueError("Market audit has a different instrument count.")
            for index in range(instruments):
                totals[index] += wallet.asset_lots[index] + wallet.reserved_asset_lots[index]
        if tuple(totals) != self.initial_asset_lots:
            raise ValueError("Market audit does not conserve each instrument's asset lots.")
