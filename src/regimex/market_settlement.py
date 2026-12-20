"""Reconcile native exchange observations with the final integer ledger."""

import math
from dataclasses import dataclass
from fractions import Fraction

from regimex.exports import ExportV2
from regimex.market_audit import MarketAudit
from regimex.market_config import MAX_PRICE_TICKS, MarketConfig, observed_units


class _Unit:
    """Decode each distinct value once within a single export."""

    def __init__(self, size: float) -> None:
        self.size = size
        self.ratio = Fraction(str(size))
        self._counts: dict[float, int] = {}

    def count(self, value: float | None) -> int:
        if value is None:
            raise ValueError("Missing native market quantity.")
        if value == 0:
            # Positive and negative zeros are equal as dictionary keys.
            if math.copysign(1, value) < 0:
                raise ValueError("Negative zero is not a native market quantity.")
            return 0
        cached = self._counts.get(value)
        if cached is not None:
            return cached
        scaled = value / self.size
        if not math.isfinite(scaled):
            raise ValueError("Native market quantity exceeds the settlement range.")
        # Rounded division only proposes an integer. Verify the simulator's
        # exact forward conversion before reusing a quantity on this grid.
        count = round(scaled)
        if count <= 0 or observed_units(count, self.ratio) != value:
            raise ValueError("Native market quantity differs from its tick or lot grid.")
        self._counts[value] = count
        return count

    def ticks(self, price: float) -> int:
        count = self.count(price)
        if not 1 <= count <= MAX_PRICE_TICKS:
            raise ValueError("Native market price exceeds the supported tick range.")
        return count


@dataclass(slots=True)
class _Book:
    # Includes cancelled remainders. Only the final receipt counts cancellations.
    unfilled_buys: int = 0
    unfilled_sells: int = 0
    bid_ticks: int = 0
    ask_ticks: int = 0

    def record(self, buys: int, sells: int, filled: int, bid: int, ask: int) -> None:
        if filled > buys + sells:
            raise ValueError("A fill needs a new order in the same step.")
        if not filled and (
            (not buys and self.bid_ticks != bid) or (not sells and self.ask_ticks != ask)
        ):
            raise ValueError("A quote changed without an order or execution.")
        self.unfilled_buys += buys - filled
        self.unfilled_sells += sells - filled
        if self.unfilled_buys < 0 or self.unfilled_sells < 0:
            raise ValueError("Executions exceed the submitted volume on one side.")
        if (bid and not self.unfilled_buys) or (ask and not self.unfilled_sells):
            raise ValueError("A closing quote requires an outstanding order.")
        if bid and ask and bid >= ask:
            raise ValueError("A native exchange cannot close with a marketable order.")
        self.bid_ticks, self.ask_ticks = bid, ask


@dataclass(frozen=True, slots=True)
class MarketSettlement:
    """Keep only the aggregate evidence needed when each snapshot is opened."""

    participants: int
    minimum_lots: int
    maximum_lots: int
    tick_size: float
    lot_size: float
    accepted: int
    trades: int
    cancellations: int
    reserved_cash: int
    reserved_lots: tuple[int, ...]

    @classmethod
    def checked(cls, market: MarketConfig, audit: MarketAudit, steps: int) -> MarketSettlement:
        audit.validate_for(market, steps)
        groups = (*market.profiles, market.test_participant)
        return cls(
            participants=len(audit.final_balances),
            minimum_lots=min(p.volume_lots[0] for p in groups),
            maximum_lots=max(p.volume_lots[1] for p in groups),
            tick_size=market.tick_size,
            lot_size=market.lot_size,
            accepted=audit.accepted_orders,
            trades=audit.trades,
            cancellations=audit.self_trade_cancellations,
            reserved_cash=sum(b.reserved_cash_units for b in audit.final_balances),
            reserved_lots=tuple(
                sum(b.reserved_asset_lots[i] for b in audit.final_balances)
                for i in range(len(market.initial_prices))
            ),
        )

    def _check_orders(self, count: int, lots: int) -> None:
        if not count * self.minimum_lots <= lots <= count * self.maximum_lots:
            raise ValueError("Order volume falls outside the configured lot range.")

    def check_export(self, export: ExportV2) -> None:
        prices, volumes = _Unit(self.tick_size), _Unit(self.lot_size)
        books = {item.instrument_id: _Book() for item in export.instruments}
        submissions = [0] * export.time_grid.step_count
        trades = 0
        for row in export.observations:
            fills, buys, sells = row.trade_count, row.buy_order_count, row.sell_order_count
            if fills is None or buys is None or sells is None:
                raise ValueError("Exchange audit requires complete order and trade counts.")
            submissions[row.step] += buys + sells
            if submissions[row.step] > self.participants:
                raise ValueError("Each participant can submit only one order per step.")
            trades += fills
            bought = volumes.count(row.buy_order_volume)
            sold = volumes.count(row.sell_order_volume)
            filled = volumes.count(row.trade_volume)
            self._check_orders(buys, bought)
            self._check_orders(sells, sold)
            if not fills <= filled <= fills * self.maximum_lots:
                raise ValueError("Partial executions disagree with the traded volume.")
            if row.last_price is None:
                raise ValueError("Native exchange observations require a closing price.")
            prices.ticks(row.last_price)
            bid = prices.ticks(row.best_bid) if row.best_bid is not None else 0
            ask = prices.ticks(row.best_ask) if row.best_ask is not None else 0
            books[row.instrument_id].record(bought, sold, filled, bid, ask)
        if trades != self.trades or sum(submissions) != self.accepted:
            raise ValueError("Generated observations differ from the recorded market audit.")
        self._check_closing_books(tuple(books.values()))

    def _check_closing_books(self, books: tuple[_Book, ...]) -> None:
        cancelled = possible_cancellations = 0
        minimum_cash = maximum_cash = 0
        for book, held in zip(books, self.reserved_lots, strict=True):
            if bool(held) != bool(book.ask_ticks) or held > book.unfilled_sells:
                raise ValueError("Resting asks disagree with the reserved asset lots.")
            cancelled += book.unfilled_sells - held
            if book.bid_ticks:
                # The best bid must have at least one lot left after cancellations.
                possible_cancellations += book.unfilled_buys - 1
            else:
                cancelled += book.unfilled_buys
            # Cash is shared across books. Each nonempty bid side must hold
            # at least one lot at its best price and no lot can cost more.
            minimum_cash += book.bid_ticks
            maximum_cash += book.bid_ticks * book.unfilled_buys
        if cancelled > self.cancellations * self.maximum_lots:
            raise ValueError("Unfilled volume exceeds reservations and cancelled remainders.")
        if cancelled + possible_cancellations < self.cancellations:
            raise ValueError("Each cancellation must release at least one unfilled lot.")
        if not minimum_cash <= self.reserved_cash <= maximum_cash:
            raise ValueError("Resting bids disagree with the reserved cash.")
