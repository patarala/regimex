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
        if type(steps) is not int or steps < 1:
            raise ValueError("Invalid market audit step count.")
        receipt = MarketAudit.checked_copy(self)
        receipt._check_settlement(MarketConfig.checked_copy(market), steps)

    def _check_settlement(self, market: MarketConfig, steps: int) -> None:
        groups = (*market.profiles, market.test_participant)
        participants = sum(profile.count for profile in groups)
        if (
            len(self.final_balances) != participants
            or self.events != participants * steps
            or self.holds + self.accepted_orders + self.rejected_orders != self.events
            # A fill consumes at least one order. A cancellation consumes the
            # incoming remainder. Either action needs two live orders to start.
            or self.trades + self.self_trade_cancellations > max(0, self.accepted_orders - 1)
        ):
            raise ValueError("Exchange event counts differ from the market configuration.")

        funds = {profile.cash: market.cash_units(profile.cash) for profile in groups}
        opening_cash = sum(p.count * funds[p.cash] for p in groups)
        closing_cash = sum(b.cash_units + b.reserved_cash_units for b in self.final_balances)
        if self.initial_cash_units != opening_cash or closing_cash != opening_cash:
            raise ValueError("Market audit does not conserve the configured cash balance.")

        instruments = len(market.initial_prices)
        opening_lots = sum(p.count * p.asset_lots for p in groups)
        if self.initial_asset_lots != (opening_lots,) * instruments:
            raise ValueError("Market audit differs from the opening asset balances.")
        totals = [0] * instruments
        profiles = (profile for profile in groups for _ in range(profile.count))
        for wallet, profile in zip(self.final_balances, profiles, strict=True):
            if (
                len(wallet.asset_lots) != instruments
                or len(wallet.reserved_asset_lots) != instruments
            ):
                raise ValueError("Market audit has a different instrument count.")
            if not self.accepted_orders and (
                wallet.reserved_cash_units or any(wallet.reserved_asset_lots)
            ):
                raise ValueError("A reservation requires an accepted order.")
            if (
                not self.trades
                and wallet.cash_units + wallet.reserved_cash_units != funds[profile.cash]
            ):
                raise ValueError("Cash cannot move between traders without a trade.")
            for index in range(instruments):
                owned = wallet.asset_lots[index] + wallet.reserved_asset_lots[index]
                if not self.trades and owned != profile.asset_lots:
                    raise ValueError("Asset lots cannot move between traders without a trade.")
                totals[index] += owned
        if tuple(totals) != self.initial_asset_lots:
            raise ValueError("Market audit does not conserve each instrument's asset lots.")
