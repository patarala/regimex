"""Freeze balances and fills for the optional event journal."""

from typing import Literal

from pydantic import Field

from regimex.contracts import Count, StrictModel
from regimex.market_audit import Balance
from regimex.order_book import Exchange, OrderTotals, Side, Wallet


class JournalTrade(StrictModel):
    maker: Count
    taker: Count
    maker_order_id: Count
    taker_order_id: Count
    price_ticks: int = Field(gt=0)
    lots: int = Field(gt=0)


class JournalBalance(StrictModel):
    participant: Count
    balance: Balance


class MarketEvent(StrictModel):
    """An ordered event and its effects, in exact integer settlement units."""

    ordinal: Count
    step: Count
    participant: Count
    instrument: Count
    action: Literal["buy", "sell", "hold"]
    status: Literal["held", "accepted", "rejected"]
    order_id: Count | None
    price_ticks: int | None
    lots: int | None
    cancelled_lots: Count = 0
    trades: tuple[JournalTrade, ...] = ()
    balances_after: tuple[JournalBalance, ...]
    last_price_ticks: int = Field(gt=0)
    best_bid_ticks: int | None
    best_ask_ticks: int | None


def snapshot_balance(wallet: Wallet) -> Balance:
    return Balance(
        cash_units=wallet.cash,
        reserved_cash_units=wallet.reserved_cash,
        asset_lots=tuple(wallet.assets),
        reserved_asset_lots=tuple(wallet.reserved_assets),
    )


class EventJournal:
    def __init__(self, exchange: Exchange) -> None:
        self.events: list[MarketEvent] = []
        self._exchange = exchange
        self._latest = [
            JournalBalance(participant=i, balance=snapshot_balance(wallet))
            for i, wallet in enumerate(exchange.wallets)
        ]

    def record(
        self,
        step: int,
        owner: int,
        instrument: int,
        side: Side | None = None,
        price: int | None = None,
        lots: int | None = None,
        totals: OrderTotals | None = None,
    ) -> None:
        exchange = self._exchange
        trades = totals.trades if totals is not None else ()
        affected = sorted({owner, *(t.maker for t in trades)}) if trades else (owner,)
        # Only an accepted order can change balances. Refresh its makers too,
        # since their next event may be a hold or a rejected order.
        if totals is not None and totals.accepted:
            for i in affected:
                self._latest[i] = JournalBalance(
                    participant=i, balance=snapshot_balance(exchange.wallets[i])
                )
        bids, asks = exchange.bids[instrument], exchange.asks[instrument]
        self.events.append(
            MarketEvent(
                ordinal=step * len(exchange.wallets) + owner,
                step=step,
                participant=owner,
                instrument=instrument,
                action=side or "hold",
                status="held" if totals is None else "accepted" if totals.accepted else "rejected",
                order_id=exchange.next_order - 1 if totals is not None else None,
                price_ticks=price,
                lots=lots,
                cancelled_lots=totals.cancelled_lots if totals is not None else 0,
                trades=tuple(
                    JournalTrade(
                        maker=t.maker,
                        taker=t.taker,
                        maker_order_id=t.maker_order_id,
                        taker_order_id=t.taker_order_id,
                        price_ticks=t.price,
                        lots=t.lots,
                    )
                    for t in trades
                )
                if trades
                else (),
                balances_after=tuple(self._latest[i] for i in affected)
                if trades
                else (self._latest[owner],),
                last_price_ticks=exchange.last[instrument],
                best_bid_ticks=bids[0][2].price if bids else None,
                best_ask_ticks=asks[0][2].price if asks else None,
            )
        )
