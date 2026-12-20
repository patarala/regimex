"""Integer settlement and price/time priority for limit orders."""

import heapq
import operator
from dataclasses import dataclass, field
from numbers import Integral
from typing import Literal, NamedTuple

Side = Literal["buy", "sell"]


@dataclass
class Wallet:
    cash: int
    assets: list[int]
    reserved_cash: int = 0
    reserved_assets: list[int] = field(default_factory=list)


@dataclass(slots=True)
class Order:
    identifier: int
    owner: int
    instrument: int
    side: Side
    price: int
    remaining: int


type _Book = list[tuple[int, int, Order]]


class _OneSidedOrders:
    """Keep the best quote and reserved balances when no order can ever match."""

    def __init__(self, side: Side, wallets: list[Wallet]) -> None:
        self.side = side
        self.cash = [0] * len(wallets)
        self.assets = [[0] * len(wallet.assets) for wallet in wallets]

    def record(
        self, book: _Book, order_id: int, owner: int, instrument: int, price: int, lots: int
    ) -> None:
        if self.side == "buy":
            self.cash[owner] += price * lots
            priority = -price
        else:
            self.assets[owner][instrument] += lots
            priority = price
        # Ties retain the earlier order. No later event can remove the best quote.
        if not book or priority < book[0][0]:
            order = Order(order_id, owner, instrument, self.side, price, lots)
            book[:] = [(priority, order_id, order)]


@dataclass(frozen=True, slots=True)
class Trade:
    maker: int
    taker: int
    instrument: int
    price: int
    lots: int
    maker_order_id: int
    taker_order_id: int


@dataclass(frozen=True)
class Submission:
    accepted: bool
    trades: tuple[Trade, ...] = ()
    cancelled_lots: int = 0


class OrderTotals(NamedTuple):
    accepted: bool
    trade_count: int = 0
    traded_lots: int = 0
    cancelled_lots: int = 0
    trades: tuple[Trade, ...] = ()


_REJECTED = OrderTotals(False)
_RESTING = OrderTotals(True)


def _integer_unit(value: object) -> int:
    if type(value) is int:
        return value
    if not isinstance(value, bool) and isinstance(value, Integral):
        try:
            return operator.index(value)
        except TypeError as exc:
            # NumPy registers timedeltas as integral, but they have no unitless index.
            raise ValueError("Exchange quantities and indices must use integer units") from exc
    raise ValueError("Exchange quantities and indices must use integer units")


class Exchange:
    """Settle trades in integer tick-lot units.

    A market limited to one side keeps only the best quote per instrument.
    An order on the other side is invalid for the lifetime of that exchange.
    """

    def __init__(
        self,
        initial_prices: tuple[int, ...],
        wallets: list[Wallet],
        *,
        only_side: Side | None = None,
    ) -> None:
        if only_side not in (None, "buy", "sell"):
            raise ValueError("invalid market side")
        initial_prices = tuple(_integer_unit(price) for price in initial_prices)
        if not initial_prices or any(price <= 0 for price in initial_prices):
            raise ValueError("initial prices must be positive")
        if len({id(w) for w in wallets}) != len(wallets) or len(
            {id(w.assets) for w in wallets}
        ) != len(wallets):
            raise ValueError("Each participant requires independent wallet balances")
        self.wallets = wallets.copy()
        self.last = list(initial_prices)
        self.history: list[list[int]] = [[] for _ in initial_prices]
        self.bids: list[_Book] = [[] for _ in initial_prices]
        self.asks: list[_Book] = [[] for _ in initial_prices]
        self.next_order = 0
        balances = []
        for wallet in wallets:
            cash = _integer_unit(wallet.cash)
            assets = [_integer_unit(asset) for asset in wallet.assets]
            if (
                cash < 0
                or len(assets) != len(initial_prices)
                or any(value < 0 for value in assets)
                or wallet.reserved_cash
                or any(wallet.reserved_assets)
            ):
                raise ValueError("initial wallets must contain nonnegative unreserved balances")
            balances.append((cash, assets))
        for wallet, (cash, assets) in zip(wallets, balances, strict=True):
            wallet.cash = cash
            wallet.assets = assets
            wallet.reserved_cash = 0
            wallet.reserved_assets = [0] * len(initial_prices)
        self._one_sided = _OneSidedOrders(only_side, self.wallets) if only_side else None
        self.initial_cash = sum(wallet.cash for wallet in wallets)
        self.initial_assets = [
            sum(w.assets[i] for w in wallets) for i in range(len(initial_prices))
        ]

    def submit(self, owner: int, instrument: int, side: Side, price: int, lots: int) -> Submission:
        result = self.execute(owner, instrument, side, price, lots, record_trades=True)
        return Submission(result.accepted, result.trades, result.cancelled_lots)

    def execute(
        self,
        owner: int,
        instrument: int,
        side: Side,
        price: int,
        lots: int,
        *,
        record_trades: bool = False,
    ) -> OrderTotals:
        """Settle a limit order, optionally retaining each fill for the event journal."""
        if type(owner) is not int:
            owner = _integer_unit(owner)
        if type(instrument) is not int:
            instrument = _integer_unit(instrument)
        if type(price) is not int:
            price = _integer_unit(price)
        if type(lots) is not int:
            lots = _integer_unit(lots)
        if (
            not 0 <= owner < len(self.wallets)
            or not 0 <= instrument < len(self.last)
            or side not in ("buy", "sell")
            or (self._one_sided is not None and self._one_sided.side != side)
            or price <= 0
            or lots <= 0
        ):
            raise ValueError("invalid order")
        order_id = self.next_order
        self.next_order += 1
        wallet = self.wallets[owner]
        buy = side == "buy"
        # Require funds for the full order, even when it could immediately
        # execute at a better price. Only a resting remainder needs a reservation.
        if buy:
            if wallet.cash < price * lots:
                return _REJECTED
            opposite = self.asks[instrument]
        else:
            if wallet.assets[instrument] < lots:
                return _REJECTED
            opposite = self.bids[instrument]

        remaining = lots
        trade_count = 0
        trades: list[Trade] | None = [] if record_trades else None
        while opposite and remaining:
            maker = opposite[0][2]
            if (buy and price < maker.price) or (not buy and price > maker.price):
                break
            if maker.owner == owner:
                # Earlier fills stand. The incoming remainder cannot cross our own order.
                return OrderTotals(
                    True, trade_count, lots - remaining, remaining, tuple(trades) if trades else ()
                )
            quantity = min(remaining, maker.remaining)
            payment = maker.price * quantity
            counterparty = self.wallets[maker.owner]
            if buy:
                wallet.cash -= payment
                wallet.assets[instrument] += quantity
                counterparty.reserved_assets[instrument] -= quantity
                counterparty.cash += payment
            else:
                wallet.assets[instrument] -= quantity
                wallet.cash += payment
                counterparty.reserved_cash -= payment
                counterparty.assets[instrument] += quantity
            maker.remaining -= quantity
            remaining -= quantity
            self.last[instrument] = maker.price
            self.history[instrument].append(maker.price)
            trade_count += 1
            if trades is not None:
                trades.append(
                    Trade(
                        maker.owner,
                        owner,
                        instrument,
                        maker.price,
                        quantity,
                        maker.identifier,
                        order_id,
                    )
                )
            if maker.remaining == 0:
                heapq.heappop(opposite)

        if remaining:
            if buy:
                reserve = price * remaining
                wallet.cash -= reserve
                wallet.reserved_cash += reserve
                book = self.bids[instrument]
            else:
                wallet.assets[instrument] -= remaining
                wallet.reserved_assets[instrument] += remaining
                book = self.asks[instrument]
            if self._one_sided is not None:
                self._one_sided.record(book, order_id, owner, instrument, price, remaining)
            else:
                order = Order(order_id, owner, instrument, side, price, remaining)
                heapq.heappush(book, (-price if buy else price, order_id, order))
        if not trade_count:
            return _RESTING
        return OrderTotals(
            True, trade_count, lots - remaining, trades=tuple(trades) if trades else ()
        )

    def _reservations(self) -> tuple[list[int], list[list[int]]]:
        if self._one_sided is not None:
            return self._one_sided.cash, self._one_sided.assets
        reserved_cash = [0] * len(self.wallets)
        reserved_assets = [[0] * len(self.last) for _ in self.wallets]
        for instrument, (bids, asks) in enumerate(zip(self.bids, self.asks, strict=True)):
            if bids and asks and bids[0][2].price >= asks[0][2].price:
                raise ValueError("resting order book is crossed")
            for _, _, order in bids:
                if order.remaining <= 0:
                    raise ValueError("completed order remains in the book")
                reserved_cash[order.owner] += order.price * order.remaining
            for _, _, order in asks:
                if order.remaining <= 0:
                    raise ValueError("completed order remains in the book")
                reserved_assets[order.owner][instrument] += order.remaining
        return reserved_cash, reserved_assets

    def check_invariants(self) -> None:
        reserved_cash, reserved_assets = self._reservations()
        for owner, wallet in enumerate(self.wallets):
            if (
                min(wallet.cash, wallet.reserved_cash, *wallet.assets, *wallet.reserved_assets) < 0
                or wallet.reserved_cash != reserved_cash[owner]
                or wallet.reserved_assets != reserved_assets[owner]
            ):
                raise ValueError("balances disagree with active order reservations")
        if sum(w.cash + w.reserved_cash for w in self.wallets) != self.initial_cash:
            raise ValueError("exchange did not conserve quote assets")
        for instrument, initial in enumerate(self.initial_assets):
            if (
                sum(w.assets[instrument] + w.reserved_assets[instrument] for w in self.wallets)
                != initial
            ):
                raise ValueError("exchange did not conserve base assets")
