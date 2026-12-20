"""Deterministic participant events and a price/time priority limit-order exchange."""

import heapq
import math
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from typing import Literal, NamedTuple

import numpy as np
from pydantic import Field

from regimex.contracts import Count, Instrument, Observation, StrictModel
from regimex.market_audit import Balance as Balance
from regimex.market_audit import MarketAudit as MarketAudit
from regimex.market_config import (
    GENERATOR_VERSION,
    MAX_PRICE_TICKS,
    GeneratorVersion,
    MarketConfig,
    ParticipantProfile,
)
from regimex.market_identity import VIRTUAL_BASE_ASSETS as VIRTUAL_BASE_ASSETS
from regimex.market_identity import seeded_instruments
from regimex.market_sampling import ParticipantStream, SimulationSeed, simulation_seed

Side = Literal["buy", "sell"]


def market_instruments(config: MarketConfig, seed: SimulationSeed) -> tuple[Instrument, ...]:
    """Name virtual assets without consuming participant random streams.

    Names identify synthetic assets; their prices and participant behavior are
    not calibrated to the real currencies. A seed keeps its names when labels,
    observation duration, or the number of instruments change.
    """
    return seeded_instruments(config, simulation_seed(seed))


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


type Book = list[tuple[int, int, Order]]


class _OneSidedOrders:
    """Keep the best quote and reserved balances when no order can ever match."""

    def __init__(self, side: Side, wallets: list[Wallet]) -> None:
        self.side = side
        self.cash = [0] * len(wallets)
        self.assets = [[0] * len(wallet.assets) for wallet in wallets]

    def exhausted(
        self,
        profile: ParticipantProfile,
        wallet: Wallet,
        prices: list[int],
        order_price: Callable[[int, float], int],
    ) -> bool:
        # A rejected order still checks the tick limit. The largest permitted
        # offset doubles the opening price, which stays fixed without executions.
        if max(prices) > MAX_PRICE_TICKS // 2:
            return False
        smallest = profile.volume_lots[0]
        if self.side == "sell":
            return profile.sell_probability == 1 and max(wallet.assets) < smallest
        if profile.buy_probability != 1:
            return False
        cheapest = order_price(min(prices), profile.price_offset_bps[0])
        return wallet.cash < cheapest * smallest

    def record(
        self, book: Book, order_id: int, owner: int, instrument: int, price: int, lots: int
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


class _OrderTotals(NamedTuple):
    accepted: bool
    trade_count: int = 0
    traded_lots: int = 0
    cancelled_lots: int = 0


_REJECTED = _OrderTotals(False)
_RESTING = _OrderTotals(True)


def _observed_units(count: int, unit: Fraction) -> float:
    try:
        return (count * unit.numerator) / unit.denominator
    except OverflowError as exc:
        raise ValueError("Simulated observation exceeds the supported numeric range") from exc


def _integer_unit(value: int) -> int:
    if type(value) is int:
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    raise ValueError("Exchange quantities and indices must use integer units")


class Exchange:
    """All balances use integer tick-lot units; prices and sizes use ticks and lots."""

    def __init__(self, initial_prices: tuple[int, ...], wallets: list[Wallet]) -> None:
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
        self.bids: list[Book] = [[] for _ in initial_prices]
        self.asks: list[Book] = [[] for _ in initial_prices]
        self._one_sided: _OneSidedOrders | None = None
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
            wallet.assets[:] = assets
            wallet.reserved_cash = 0
            wallet.reserved_assets = [0] * len(initial_prices)
        self.initial_cash = sum(wallet.cash for wallet in wallets)
        self.initial_assets = [
            sum(w.assets[i] for w in wallets) for i in range(len(initial_prices))
        ]

    def _release(self, order: Order) -> None:
        wallet = self.wallets[order.owner]
        if order.side == "buy":
            amount = order.price * order.remaining
            wallet.reserved_cash -= amount
            wallet.cash += amount
        else:
            wallet.reserved_assets[order.instrument] -= order.remaining
            wallet.assets[order.instrument] += order.remaining
        order.remaining = 0

    def submit(self, owner: int, instrument: int, side: Side, price: int, lots: int) -> Submission:
        trades: list[Trade] = []
        totals = self._submit_in_units(
            _integer_unit(owner),
            _integer_unit(instrument),
            side,
            _integer_unit(price),
            _integer_unit(lots),
            trades,
        )
        return Submission(totals.accepted, tuple(trades), totals.cancelled_lots)

    def _submit_in_units(
        self,
        owner: int,
        instrument: int,
        side: Side,
        price: int,
        lots: int,
        trades: list[Trade] | None,
    ) -> _OrderTotals:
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
        if side == "buy":
            cost = price * lots
            if wallet.cash < cost:
                return _REJECTED
            wallet.cash -= cost
            wallet.reserved_cash += cost
        else:
            if wallet.assets[instrument] < lots:
                return _REJECTED
            wallet.assets[instrument] -= lots
            wallet.reserved_assets[instrument] += lots
        if self._one_sided is not None:
            book = self.bids[instrument] if side == "buy" else self.asks[instrument]
            self._one_sided.record(book, order_id, owner, instrument, price, lots)
            return _RESTING
        order = Order(order_id, owner, instrument, side, price, lots)
        opposite = self.asks[instrument] if side == "buy" else self.bids[instrument]
        trade_count = 0
        while opposite and order.remaining:
            maker = opposite[0][2]
            if (side == "buy" and price < maker.price) or (side == "sell" and price > maker.price):
                break
            if maker.owner == owner:
                # Cancel the incoming remainder: no self-trade or crossed resting book.
                cancelled = order.remaining
                self._release(order)
                return _OrderTotals(True, trade_count, lots - cancelled, cancelled)
            quantity = min(order.remaining, maker.remaining)
            buyer, seller = (order, maker) if side == "buy" else (maker, order)
            buyer_wallet, seller_wallet = self.wallets[buyer.owner], self.wallets[seller.owner]
            buyer_wallet.reserved_cash -= buyer.price * quantity
            buyer_wallet.cash += (buyer.price - maker.price) * quantity
            buyer_wallet.assets[instrument] += quantity
            seller_wallet.reserved_assets[instrument] -= quantity
            seller_wallet.cash += maker.price * quantity
            maker.remaining -= quantity
            order.remaining -= quantity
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
                        order.identifier,
                    )
                )
            if maker.remaining == 0:
                heapq.heappop(opposite)
        if order.remaining:
            book = self.bids[instrument] if side == "buy" else self.asks[instrument]
            heapq.heappush(book, (-price if side == "buy" else price, order.identifier, order))
        if not trade_count:
            return _RESTING
        return _OrderTotals(True, trade_count, lots - order.remaining)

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


@lru_cache
def _trend_threshold(threshold: float) -> Fraction:
    # All participants in a profile reuse its exact decimal threshold for every order.
    return Fraction(str(threshold))


def trend_action(history: list[int], window: int, threshold: float) -> Side | None:
    if len(history) <= window:
        return None
    reference = history[-1 - window]
    if history[-1] == reference and 0 < threshold <= 1 and reference > 0:
        return None
    threshold_ratio = _trend_threshold(threshold)
    change = (history[-1] - reference) * threshold_ratio.denominator
    boundary = threshold_ratio.numerator * reference
    if change >= boundary:
        return "buy"
    if change <= -boundary:
        return "sell"
    return None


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


@dataclass(frozen=True)
class MarketRun:
    instruments: tuple[Instrument, ...]
    observations: tuple[Observation, ...]
    audit: MarketAudit
    journal: tuple[MarketEvent, ...] | None = None


def _balance(wallet: Wallet) -> Balance:
    return Balance(
        cash_units=wallet.cash,
        reserved_cash_units=wallet.reserved_cash,
        asset_lots=tuple(wallet.assets),
        reserved_asset_lots=tuple(wallet.reserved_assets),
    )


def _record_event(
    exchange: Exchange,
    step: int,
    owner: int,
    instrument: int,
    side: Side | None,
    order_id: int | None = None,
    price: int | None = None,
    lots: int | None = None,
    totals: _OrderTotals | None = None,
    trades: Sequence[Trade] = (),
) -> MarketEvent:
    affected = sorted({owner, *(trade.maker for trade in trades)}) if trades else (owner,)
    return MarketEvent(
        ordinal=step * len(exchange.wallets) + owner,
        step=step,
        participant=owner,
        instrument=instrument,
        action=side or "hold",
        status="held" if totals is None else "accepted" if totals.accepted else "rejected",
        order_id=order_id,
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
        ),
        balances_after=tuple(
            JournalBalance(participant=i, balance=_balance(exchange.wallets[i])) for i in affected
        ),
        last_price_ticks=exchange.last[instrument],
        best_bid_ticks=exchange.bids[instrument][0][2].price if exchange.bids[instrument] else None,
        best_ask_ticks=exchange.asks[instrument][0][2].price if exchange.asks[instrument] else None,
    )


@lru_cache
def _decimal_price_factor(offset_bps: float) -> Fraction:
    return 1 + Fraction(str(offset_bps)) / 10_000


def _order_price(last_ticks: int, offset_bps: float) -> int:
    approximate = last_ticks * (1 + offset_bps / 10_000)
    nearest = round(approximate)
    # Offsets are bounded to [-9500, 10000] bps. Allow one ULP of last_ticks
    # for each rounded conversion, division, addition and multiplication.
    if abs(approximate - nearest) < 0.5 - 4 * math.ulp(last_ticks):
        return max(1, nearest)
    # Resolve the side of the midpoint and exact ties from the decimal offset.
    factor = _decimal_price_factor(offset_bps)
    whole, remainder = divmod(last_ticks * factor.numerator, factor.denominator)
    doubled = 2 * remainder
    round_up = doubled > factor.denominator or (doubled == factor.denominator and whole % 2 == 1)
    return max(1, whole + round_up)


def _order_price_v4_0(last_ticks: int, offset_bps: float) -> int:
    return max(1, round(last_ticks * (1 + offset_bps / 10_000)))


def _trading_profiles(profiles: tuple[ParticipantProfile, ...]) -> set[ParticipantProfile]:
    active = {
        p for p in profiles if p.strategy == "random" and (p.buy_probability or p.sell_probability)
    }
    # A trend trader needs a change in execution price. Until then only random
    # traders can establish both sides of the book and move the initial price.
    if (
        any(p.buy_probability and p.cash for p in active)
        and any(p.sell_probability and p.asset_lots for p in active)
        and any(p.price_offset_bps != (0.0, 0.0) for p in active)
    ):
        active.update(p for p in profiles if p.strategy == "trend")
    return active


def simulate(
    config: MarketConfig,
    seed: SimulationSeed,
    steps: int,
    *,
    record_events: bool = False,
    generator_version: GeneratorVersion = GENERATOR_VERSION,
) -> MarketRun:
    if generator_version not in ("4.0", GENERATOR_VERSION):
        raise ValueError("Unsupported market generator version")
    config = MarketConfig.checked_copy(config)
    order_price = _order_price_v4_0 if generator_version == "4.0" else _order_price
    groups = (*config.profiles, config.test_participant)
    profiles = [profile for profile in groups for _ in range(profile.count)]
    if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("Simulation steps must be a positive integer")
    steps = operator.index(steps)
    if record_events and steps * len(profiles) > 100_000:
        raise ValueError("event journaling supports at most 100000 events per experiment")
    seed = simulation_seed(seed)
    instruments = seeded_instruments(config, seed)
    opening_cash = {profile.cash: config.cash_units(profile.cash) for profile in groups}
    exchange = Exchange(
        tuple(config.price_ticks(price) for price in config.initial_prices),
        [
            Wallet(
                opening_cash[profile.cash],
                [profile.asset_lots] * len(instruments),
            )
            for profile in profiles
        ],
    )
    history_depth = max(
        (p.trend_window_trades + 1 for p in profiles if p.strategy == "trend"), default=0
    )
    active = None if record_events else _trading_profiles(groups)
    if active and all(profile.strategy == "random" for profile in active):
        if all(profile.sell_probability == 0 for profile in active):
            exchange._one_sided = _OneSidedOrders("buy", exchange.wallets)
        elif all(profile.buy_probability == 0 for profile in active):
            exchange._one_sided = _OneSidedOrders("sell", exchange.wallets)
    participants = [
        (i, profile, ParticipantStream(seed, i, profile))
        for i, profile in enumerate(profiles)
        if active is None or profile in active
    ]
    observations: list[Observation] = []
    journal: list[MarketEvent] | None = [] if record_events else None
    price_unit = Fraction(str(config.tick_size))
    volume_unit = Fraction(str(config.lot_size))
    holds = (len(profiles) - len(participants)) * steps
    accepted = rejected = cancellations = trades = 0
    instrument_count = len(instruments)
    initially_idle = not participants
    exhausted: set[int] = set()
    for step in range(1 if initially_idle else steps):
        counts = [[0, 0, 0] for _ in instruments]
        volumes = [[0, 0, 0] for _ in instruments]
        # All events have interval one; ties use participant ordinal (event insertion order).
        for owner, profile, rng in participants:
            # A bounded draw with one possible outcome consumes no random bits.
            instrument = 0 if instrument_count == 1 else rng.choose_book()
            side = _action(profile, exchange.history[instrument], rng)
            if side is None:
                holds += 1
                if journal is not None:
                    journal.append(_record_event(exchange, step, owner, instrument, side))
                continue
            low, high = profile.price_offset_bps
            if low == high:
                # Even a fixed offset consumes a draw before the order volume.
                rng.random()
                price = exchange.last[instrument]
                if low:
                    price = order_price(price, low)
            else:
                # NumPy may fuse the multiply and add. Separate operations can
                # move an offset across a half-tick and change which orders fill.
                price = order_price(exchange.last[instrument], rng.uniform(low, high))
            if price > MAX_PRICE_TICKS:
                raise ValueError("simulated price exceeds supported tick range")
            lots = rng.lots()
            order_id = exchange.next_order
            # Training exports need the execution totals but never the per-fill journal.
            fills: list[Trade] | None = [] if journal is not None else None
            result = exchange._submit_in_units(owner, instrument, side, price, lots, fills)
            if journal is not None and fills is not None:
                journal.append(
                    _record_event(
                        exchange,
                        step,
                        owner,
                        instrument,
                        side,
                        order_id,
                        price,
                        lots,
                        result,
                        fills,
                    )
                )
            if not result.accepted:
                rejected += 1
                if exchange._one_sided is not None and exchange._one_sided.exhausted(
                    profile, exchange.wallets[owner], exchange.last, order_price
                ):
                    # Every future event from this participant is a rejection.
                    # Removing its stream leaves every other owner's draws intact.
                    exhausted.add(owner)
                    rejected += steps - step - 1
                continue
            accepted += 1
            column = 1 if side == "buy" else 2
            counts[instrument][column] += 1
            volumes[instrument][column] += lots
            cancellations += result.cancelled_lots > 0
            if result.trade_count:
                trades += result.trade_count
                counts[instrument][0] += result.trade_count
                volumes[instrument][0] += result.traded_lots
        if exhausted:
            participants = [p for p in participants if p[0] not in exhausted]
            exhausted.clear()
        for i, instrument_info in enumerate(instruments):
            # Strategies only read the latest trade and their own lag. Trim in batches
            # to keep long simulations bounded without moving the buffer after each fill.
            history = exchange.history[i]
            if len(history) > 2 * history_depth:
                del history[: len(history) - history_depth]
            observations.append(
                Observation(
                    instrument_id=instrument_info.instrument_id,
                    step=step,
                    last_price=_observed_units(exchange.last[i], price_unit),
                    trade_count=counts[i][0],
                    trade_volume=_observed_units(volumes[i][0], volume_unit),
                    buy_order_count=counts[i][1],
                    buy_order_volume=_observed_units(volumes[i][1], volume_unit),
                    sell_order_count=counts[i][2],
                    sell_order_volume=_observed_units(volumes[i][2], volume_unit),
                    best_bid=_observed_units(exchange.bids[i][0][2].price, price_unit)
                    if exchange.bids[i]
                    else None,
                    best_ask=_observed_units(exchange.asks[i][0][2].price, price_unit)
                    if exchange.asks[i]
                    else None,
                )
            )
    if initially_idle and steps > 1:
        # With no events the validated opening rows repeat on every step.
        opening = tuple(observations)
        observations.extend(
            row.model_copy(update={"step": t}) for t in range(1, steps) for row in opening
        )
    exchange.check_invariants()
    audit = MarketAudit(
        events=steps * len(profiles),
        holds=holds,
        accepted_orders=accepted,
        rejected_orders=rejected,
        self_trade_cancellations=cancellations,
        trades=trades,
        initial_cash_units=exchange.initial_cash,
        initial_asset_lots=tuple(exchange.initial_assets),
        final_balances=tuple(_balance(w) for w in exchange.wallets),
    )
    return MarketRun(
        instruments, tuple(observations), audit, tuple(journal) if journal is not None else None
    )


def _action(profile: ParticipantProfile, history: list[int], rng: ParticipantStream) -> Side | None:
    if profile.strategy == "trend":
        return trend_action(history, profile.trend_window_trades, profile.trend_threshold)
    draw = rng.random()
    if draw < profile.buy_probability:
        return "buy"
    if draw < profile.buy_probability + profile.sell_probability:
        return "sell"
    return None
