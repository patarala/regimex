"""Deterministic participant events and a price/time priority limit-order exchange."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Literal

from pydantic import Field

from regimex.contracts import Count, Instrument, Observation, StrictModel
from regimex.market_audit import Balance, MarketAudit
from regimex.market_config import (
    GENERATOR_VERSION,
    MAX_PRICE_TICKS,
    GeneratorVersion,
    MarketConfig,
    ParticipantProfile,
)
from regimex.market_identity import VIRTUAL_BASE_ASSETS, seeded_instruments
from regimex.market_sampling import (
    ParticipantStream,
    SimulationSeed,
    simulation_seed,
    simulation_steps,
)
from regimex.order_book import Exchange, Order, OrderTotals, Side, Submission, Trade, Wallet

__all__ = [
    "VIRTUAL_BASE_ASSETS",
    "Balance",
    "Exchange",
    "JournalBalance",
    "JournalTrade",
    "MarketAudit",
    "MarketConfig",
    "MarketEvent",
    "MarketRun",
    "Order",
    "ParticipantProfile",
    "Side",
    "Submission",
    "Trade",
    "Wallet",
    "market_instruments",
    "simulate",
    "trend_action",
]


def market_instruments(config: MarketConfig, seed: SimulationSeed) -> tuple[Instrument, ...]:
    """Name virtual assets without consuming participant random streams.

    Names identify synthetic assets; their prices and participant behavior are
    not calibrated to the real currencies. A seed keeps its names when labels,
    observation duration, or the number of instruments change.
    """
    return seeded_instruments(config, simulation_seed(seed))


def _observed_units(count: int, unit: Fraction) -> float:
    try:
        return (count * unit.numerator) / unit.denominator
    except OverflowError as exc:
        raise ValueError("Simulated observation exceeds the supported numeric range") from exc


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
    totals: OrderTotals | None = None,
) -> MarketEvent:
    trades = totals.trades if totals else ()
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


def _only_side(active: set[ParticipantProfile] | None) -> Side | None:
    if not active or any(profile.strategy != "random" for profile in active):
        return None
    if all(profile.sell_probability == 0 for profile in active):
        return "buy"
    if all(profile.buy_probability == 0 for profile in active):
        return "sell"
    return None


def _exhausted(
    side: Side,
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
    if side == "sell":
        return profile.sell_probability == 1 and max(wallet.assets) < smallest
    if profile.buy_probability != 1:
        return False
    cheapest = order_price(min(prices), profile.price_offset_bps[0])
    return wallet.cash < cheapest * smallest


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
    steps = simulation_steps(steps)
    if record_events and steps * len(profiles) > 100_000:
        raise ValueError("event journaling supports at most 100000 events per experiment")
    seed = simulation_seed(seed)
    instruments = seeded_instruments(config, seed)
    opening_cash = {profile.cash: config.cash_units(profile.cash) for profile in groups}
    active = None if record_events else _trading_profiles(groups)
    only_side = _only_side(active)
    exchange = Exchange(
        tuple(config.price_ticks(price) for price in config.initial_prices),
        [
            Wallet(
                opening_cash[profile.cash],
                [profile.asset_lots] * len(instruments),
            )
            for profile in profiles
        ],
        only_side=only_side,
    )
    history_depth = max(
        (p.trend_window_trades + 1 for p in profiles if p.strategy == "trend"), default=0
    )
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
            result = exchange.execute(
                owner, instrument, side, price, lots, record_trades=journal is not None
            )
            if journal is not None:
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
                    )
                )
            if not result.accepted:
                rejected += 1
                if only_side is not None and _exhausted(
                    only_side, profile, exchange.wallets[owner], exchange.last, order_price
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
