"""Exchange accounting, execution priority, participant behavior and label independence."""

import math
from enum import Enum

import pytest
from pydantic import ValidationError

pytest.importorskip("numpy")

import numpy as np

from regimex.market import (
    VIRTUAL_BASE_ASSETS,
    Exchange,
    Wallet,
    market_instruments,
    simulate,
    trend_action,
)
from regimex.market_config import GeneratorVersion, MarketConfig, ParticipantProfile
from regimex.market_identity import market_seed_group
from regimex.market_sampling import ParticipantStream, sample_market


def test_price_then_time_priority_partial_fills_and_price_improvement() -> None:
    exchange = Exchange((100,), [Wallet(1000, [10]) for _ in range(4)])
    exchange.submit(0, 0, "sell", 102, 3)
    exchange.submit(1, 0, "sell", 101, 2)
    exchange.submit(2, 0, "sell", 101, 4)
    result = exchange.submit(3, 0, "buy", 105, 4)
    assert [(t.maker, t.price, t.lots) for t in result.trades] == [(1, 101, 2), (2, 101, 2)]
    assert exchange.wallets[3].cash == 596
    assert exchange.wallets[3].reserved_cash == 0
    assert exchange.wallets[3].assets == [14]
    assert exchange.asks[0][0][2].owner == 2
    assert exchange.asks[0][0][2].remaining == 2
    assert exchange.last == [101]
    exchange.check_invariants()


def test_resting_buy_executes_at_its_price_and_releases_only_filled_reservation() -> None:
    exchange = Exchange((100,), [Wallet(1000, [10]), Wallet(1000, [10])])
    exchange.submit(0, 0, "buy", 105, 4)
    result = exchange.submit(1, 0, "sell", 99, 1)
    assert [(t.price, t.lots) for t in result.trades] == [(105, 1)]
    assert exchange.wallets[0].cash == 580
    assert exchange.wallets[0].reserved_cash == 315
    assert exchange.wallets[1].cash == 1105
    exchange.check_invariants()


def test_shared_cash_reservations_prevent_overspending_across_books() -> None:
    exchange = Exchange((100, 100), [Wallet(1000, [2, 2]), Wallet(1000, [2, 2])])
    assert exchange.submit(0, 0, "buy", 100, 8).accepted
    assert not exchange.submit(0, 1, "buy", 100, 3).accepted
    assert exchange.submit(1, 1, "sell", 90, 2).accepted
    assert exchange.history == [[], []]
    assert not exchange.submit(1, 1, "sell", 90, 1).accepted
    assert exchange.last == [100, 100]
    exchange.check_invariants()


def test_self_trade_cancels_incoming_remainder_without_changing_price_or_balances() -> None:
    exchange = Exchange((100,), [Wallet(1000, [10])])
    exchange.submit(0, 0, "sell", 99, 3)
    result = exchange.submit(0, 0, "buy", 101, 5)
    assert result.accepted and result.cancelled_lots == 5 and not result.trades
    assert exchange.wallets[0].cash == 1000
    assert exchange.wallets[0].reserved_cash == 0
    assert exchange.last == [100]
    exchange.check_invariants()


def test_trend_uses_executed_trade_history_and_waits_for_a_full_window() -> None:
    assert trend_action([100, 101], 2, 0.01) is None
    assert trend_action([100, 101, 102], 2, 0.01) == "buy"
    assert trend_action([100, 99, 98], 2, 0.01) == "sell"
    assert trend_action([100, 100, 100], 2, 0.01) is None
    # 203 / 200 - 1 rounds below 0.015 in binary floating point.
    assert trend_action([200, 203], 1, 0.015) == "buy"
    assert trend_action([200, 197], 1, 0.015) == "sell"
    profile = ParticipantProfile(strategy="trend")
    run = simulate(
        MarketConfig(profiles=(profile,), test_participant=profile.model_copy(update={"count": 1})),
        17,
        128,
    )
    assert run.audit.holds == run.audit.events
    assert run.audit.trades == 0
    assert all(row.last_price == 100.0 for row in run.observations)


@pytest.mark.parametrize("side", ["hold", "buy", "sell"])
def test_nontrading_participants_produce_flat_prices_without_artificial_regimes(side: str) -> None:
    profile = ParticipantProfile(
        count=8,
        buy_probability=float(side == "buy"),
        sell_probability=float(side == "sell"),
        hold_probability=float(side == "hold"),
        price_offset_bps=(0.0, 0.0),
        volume_lots=(1, 1),
    )
    market = MarketConfig(
        initial_prices=(100.0, 200.0),
        profiles=(profile,),
        test_participant=profile.model_copy(update={"count": 1}),
    )
    run = simulate(market, 0, 64)
    assert all(row.trade_count == 0 for row in run.observations)
    assert {row.last_price for row in run.observations} == {100.0, 200.0}
    assert all(row.best_ask is None for row in run.observations) if side != "sell" else True
    assert all(row.best_bid is None for row in run.observations) if side != "buy" else True


@pytest.mark.parametrize("journal", [False, True])
def test_simulation_rechecks_copied_profile_limits_before_drawing(journal: bool) -> None:
    config = MarketConfig()
    copied = config.test_participant.model_copy(update={"count": True})
    changed = config.model_copy(update={"test_participant": copied})
    with pytest.raises(ValidationError, match=r"test_participant\.count"):
        simulate(changed, seed=2, steps=4, record_events=journal)


def test_invalid_strategy_and_market_settings_are_rejected() -> None:
    with pytest.raises(ValidationError, match="sum to one"):
        ParticipantProfile(buy_probability=0.8)
    with pytest.raises(ValidationError, match="volume lots"):
        ParticipantProfile(volume_lots=(10, 1))
    with pytest.raises(ValidationError, match="multiples"):
        MarketConfig(initial_prices=(100.001,))


@pytest.mark.parametrize(("price", "tick", "lot"), [(1.0, 1.0, 1e-19), (1e-19, 1e-19, 1.0)])
def test_generator_rejects_unexportable_precision(price: float, tick: float, lot: float) -> None:
    profile = ParticipantProfile(count=1, cash=0)
    with pytest.raises(ValidationError, match="18 decimal places"):
        MarketConfig(
            initial_prices=(price,),
            tick_size=tick,
            lot_size=lot,
            profiles=(profile,),
            test_participant=profile,
        )


def test_initial_price_rejects_fractional_ticks_even_when_close_to_a_tick() -> None:
    with pytest.raises(ValidationError, match="multiples"):
        MarketConfig(initial_prices=(0.010000001,), tick_size=0.01)


def test_cash_limit_uses_the_settlement_units_booked_to_the_wallet() -> None:
    at_limit = ParticipantProfile(count=1, cash=300_000_000_000_000.0)
    market = MarketConfig(tick_size=0.01, lot_size=0.03, profiles=(at_limit,))
    assert market.cash_units(at_limit.cash) == 10**18

    over_limit = ParticipantProfile(count=1, cash=700_000_000_000_000.1)
    with pytest.raises(ValidationError, match="cash exceeds"):
        MarketConfig(tick_size=0.01, lot_size=0.07, test_participant=over_limit)


@pytest.mark.parametrize(
    ("offset", "ticks"),
    [(149.9999999999999, 101), (150.0, 102), (150.0000000000001, 102), (-150.0, 98)],
)
def test_decimal_order_offsets_round_once_to_the_nearest_even_tick(
    offset: float, ticks: int
) -> None:
    buyer = ParticipantProfile(
        count=1,
        buy_probability=1.0,
        sell_probability=0.0,
        hold_probability=0.0,
        volume_lots=(1, 1),
        price_offset_bps=(offset, offset),
    )
    seller = buyer.model_copy(update={"buy_probability": 0.0, "sell_probability": 1.0})
    market = MarketConfig(initial_prices=(1.0,), profiles=(seller,), test_participant=buyer)
    run = simulate(market, 123, 1, record_events=True)
    assert run.journal and [event.price_ticks for event in run.journal] == [ticks, ticks]
    assert run.audit.trades == 1 and run.observations[0].last_price == ticks / 100


@pytest.mark.parametrize("version", ["4.0", "4.1"])
def test_uniform_rounding_at_half_a_tick_can_determine_whether_orders_cross(
    version: GeneratorVersion, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = np.random.Generator

    class FusedGenerator:
        def __init__(self, bit_generator: np.random.PCG64) -> None:
            self.rng = generator(bit_generator)

        def random(self) -> float:
            return self.rng.random()

        def uniform(self, low: float, high: float) -> float:
            return math.fma(high - low, self.random(), low)

    # The second draw gives exactly 50 bps with separate multiply and add,
    # but slightly more than 50 bps if NumPy fuses them. Only the latter crosses.
    monkeypatch.setattr(np.random, "Generator", FusedGenerator)
    buyer = ParticipantProfile(
        count=1,
        buy_probability=1.0,
        sell_probability=0.0,
        hold_probability=0.0,
        volume_lots=(1, 1),
        price_offset_bps=(-2000.0, 5598.595095362087),
    )
    seller = buyer.model_copy(
        update={"buy_probability": 0.0, "sell_probability": 1.0, "price_offset_bps": (100.0, 100.0)}
    )
    config = MarketConfig(initial_prices=(1.0,), profiles=(buyer,), test_participant=seller)
    run = simulate(config, seed=0, steps=1, record_events=True, generator_version=version)
    assert run.journal and [event.price_ticks for event in run.journal] == [101, 101]
    assert run.audit.trades == 1


@pytest.mark.parametrize("offset", [0.0, 150.0])
def test_fixed_offsets_preserve_the_draw_before_each_order_volume(offset: float) -> None:
    buyer = ParticipantProfile(
        count=1,
        buy_probability=1.0,
        sell_probability=0.0,
        hold_probability=0.0,
        price_offset_bps=(offset, offset),
    )
    config = MarketConfig(profiles=(buyer,), test_participant=buyer)
    run = simulate(config, seed=9, steps=8, record_events=True)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([9, 0])))
    expected = []
    for _ in range(8):
        rng.random()  # action
        rng.uniform(offset, offset)
        expected.append(int(rng.integers(1, 101)))
    assert run.journal and [event.lots for event in run.journal[::2]] == expected


@pytest.mark.parametrize("price,tick", [(0.3, 0.1), (1234567890.12, 0.01)])
def test_exact_decimal_initial_price_is_preserved_without_trades(price: float, tick: float) -> None:
    hold = ParticipantProfile(
        count=1, buy_probability=0.0, sell_probability=0.0, hold_probability=1.0
    )
    market = MarketConfig(
        initial_prices=(price,), tick_size=tick, profiles=(hold,), test_participant=hold
    )
    run = simulate(market, 0, 2)
    assert run.instruments[0].initial_price == price
    assert run.audit.trades == 0
    assert all(row.last_price == price and row.trade_count == 0 for row in run.observations)


def test_partial_fill_before_self_match_preserves_executions_and_releases_remainder() -> None:
    exchange = Exchange((100,), [Wallet(1000, [10]), Wallet(1000, [10])])
    exchange.submit(1, 0, "sell", 98, 2)
    exchange.submit(0, 0, "sell", 99, 3)
    result = exchange.submit(0, 0, "buy", 101, 5)
    assert [(trade.price, trade.lots) for trade in result.trades] == [(98, 2)]
    assert result.cancelled_lots == 3
    assert exchange.wallets[0].cash == 804
    assert exchange.wallets[0].reserved_cash == 0
    assert exchange.wallets[0].assets == [9]
    assert exchange.wallets[0].reserved_assets == [3]
    exchange.check_invariants()


def test_executions_can_leave_prices_unchanged_at_the_tick_resolution() -> None:
    profile = ParticipantProfile(count=8, price_offset_bps=(-0.1, 0.1))
    market = MarketConfig(
        profiles=(profile,), test_participant=profile.model_copy(update={"count": 1})
    )
    run = simulate(market, 0, 64)
    assert all(row.last_price == 100.0 for row in run.observations)
    assert run.audit.trades > 0


def test_sampled_markets_cover_independent_strategies_and_heterogeneous_profiles() -> None:
    markets = [sample_market(seed, 1 + seed % 2) for seed in range(256)]
    assert {m.test_participant.strategy for m in markets} == {"random", "trend"}
    assert {len(m.profiles) for m in markets} == {1, 2, 3, 4, 5}
    assert {m.profiles[0].strategy for m in markets} == {"random", "trend"}
    assert {len(m.initial_prices) for m in markets} == {1, 2}
    assert len({m.test_participant.volume_lots for m in markets}) > 32
    assert len({m.test_participant.trend_window_trades for m in markets}) > 32
    for seed, market in enumerate(markets):
        assert sample_market(seed, len(market.initial_prices)) == market
        assert all(
            market.test_participant != profile.model_copy(update={"count": 1})
            for profile in market.profiles
        )
        assert sum(p.count for p in market.profiles) <= 160
    with pytest.raises(ValueError, match="one or two"):
        sample_market(0, 3)


def test_journaling_preserves_random_streams_and_records_exact_event_effects() -> None:
    from regimex.market import Balance

    random = ParticipantProfile(count=4, price_offset_bps=(0.0, 0.0), volume_lots=(1, 4))
    trend = ParticipantProfile(count=1, strategy="trend", trend_window_trades=2)
    config = MarketConfig(initial_prices=(100.0, 200.0), profiles=(random,), test_participant=trend)
    ordinary = simulate(config, 41, 32)
    recorded = simulate(config, 41, 32, record_events=True)
    assert ordinary.journal is None
    assert recorded == simulate(config, 41, 32, record_events=True)
    assert ordinary.observations == recorded.observations
    assert ordinary.audit == recorded.audit
    assert recorded.journal is not None
    assert len(recorded.journal) == 160
    assert [event.ordinal for event in recorded.journal] == list(range(160))
    assert {event.status for event in recorded.journal} == {"held", "accepted"}
    profiles = [random] * random.count + [trend]
    exchange = Exchange(
        (10000, 20000),
        [Wallet(config.cash_units(p.cash), [p.asset_lots, p.asset_lots]) for p in profiles],
    )
    traded = 0
    for event in recorded.journal:
        assert event.step == event.ordinal // len(profiles)
        assert event.participant == event.ordinal % len(profiles)
        if event.action != "hold":
            assert event.order_id == exchange.next_order
            assert event.price_ticks is not None and event.lots is not None
            result = exchange.submit(
                event.participant, event.instrument, event.action, event.price_ticks, event.lots
            )
            assert result.accepted == (event.status == "accepted")
            assert result.cancelled_lots == event.cancelled_lots
            assert [
                (t.maker_order_id, t.taker_order_id, t.price, t.lots) for t in result.trades
            ] == [(t.maker_order_id, t.taker_order_id, t.price_ticks, t.lots) for t in event.trades]
        for affected in event.balances_after:
            wallet = exchange.wallets[affected.participant]
            assert affected.balance == Balance(
                cash_units=wallet.cash,
                reserved_cash_units=wallet.reserved_cash,
                asset_lots=tuple(wallet.assets),
                reserved_asset_lots=tuple(wallet.reserved_assets),
            )
        assert exchange.last[event.instrument] == event.last_price_ticks
        traded += len(event.trades)
        exchange.check_invariants()
    assert traded == recorded.audit.trades > 0


def test_journal_distinguishes_rejections_holds_and_empty_books() -> None:
    poor_buyer = ParticipantProfile(
        count=1, buy_probability=1.0, sell_probability=0.0, hold_probability=0.0, cash=0.0
    )
    hold = ParticipantProfile(
        count=1, buy_probability=0.0, sell_probability=0.0, hold_probability=1.0
    )
    config = MarketConfig(profiles=(poor_buyer,), test_participant=hold)
    run = simulate(config, 0, 2, record_events=True)
    assert run.journal is not None
    assert [event.status for event in run.journal] == ["rejected", "held", "rejected", "held"]
    assert [event.order_id for event in run.journal] == [0, None, 1, None]
    assert all(
        event.best_bid_ticks is None and event.best_ask_ticks is None for event in run.journal
    )
    with pytest.raises(ValueError, match="100000 events"):
        simulate(config, 0, 50001, record_events=True)


@pytest.mark.parametrize("seed", [0, 13, 21])
def test_nonjournaled_fixed_one_sided_and_idle_markets_match_every_event(seed: int) -> None:
    config = sample_market(seed, 2)
    ordinary = simulate(config, seed, 32)
    recorded = simulate(config, seed, 32, record_events=True)
    assert recorded.journal
    assert ordinary.audit.holds == sum(event.status == "held" for event in recorded.journal)
    assert ordinary.observations == recorded.observations
    assert ordinary.audit == recorded.audit


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("funded", [True, False])
def test_one_sided_market_keeps_only_best_quotes_and_all_reservations(
    side: str, funded: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = ParticipantProfile(
        count=9,
        buy_probability=0.85 if side == "buy" else 0,
        sell_probability=0.85 if side == "sell" else 0,
        hold_probability=0.15,
        volume_lots=(1, 5),
        cash=1e6 if funded else 12.0,
        asset_lots=100_000 if funded else 20,
    )
    config = MarketConfig(
        initial_prices=(30.0, 70.0),
        profiles=(profile,),
        test_participant=ParticipantProfile(count=1, strategy="trend"),
    )
    full = simulate(config, seed=145, steps=96, record_events=True)
    assert full.audit.accepted_orders > 2
    assert (full.audit.rejected_orders == 0) is funded
    assert full.audit.trades == 0
    seen = []
    check = Exchange.check_invariants

    def bounded_books(exchange: Exchange) -> None:
        seen.append(1)
        assert all(len(book) <= 1 for book in (*exchange.bids, *exchange.asks))
        check(exchange)

    monkeypatch.setattr(Exchange, "check_invariants", bounded_books)
    aggregate = simulate(config, seed=145, steps=96)
    assert seen
    assert aggregate.observations == full.observations
    assert aggregate.audit == full.audit


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("remaining_trader", [False, True])
def test_exhausted_traders_preserve_every_rejection_and_other_owners_draws(
    side: str, remaining_trader: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = ParticipantProfile(
        count=8,
        buy_probability=float(side == "buy"),
        sell_probability=float(side == "sell"),
        hold_probability=0,
        volume_lots=(1, 1),
        cash=1.5,
        asset_lots=1,
    )
    last = profile.model_copy(update={"count": 1})
    if remaining_trader:
        last = last.model_copy(update={"cash": 10_000.0, "asset_lots": 1000})
    config = MarketConfig(
        initial_prices=(1.0, 2.0), lot_size=1, profiles=(profile,), test_participant=last
    )
    expected = simulate(config, seed=3, steps=256, record_events=True)
    draws = 0
    choose_lots = ParticipantStream.lots

    def count(stream: ParticipantStream) -> int:
        nonlocal draws
        draws += 1
        return choose_lots(stream)

    monkeypatch.setattr(ParticipantStream, "lots", count)
    actual = simulate(config, seed=3, steps=256)
    assert actual.observations == expected.observations
    assert actual.audit == expected.audit
    assert actual.audit.accepted_orders == (8 if remaining_trader else 9) * (
        1 if side == "buy" else 2
    ) + (256 if remaining_trader else 0)
    assert draws < 512


def test_insufficient_cash_cannot_hide_a_later_price_overflow() -> None:
    buyer = ParticipantProfile(
        count=1,
        buy_probability=1.0,
        sell_probability=0,
        hold_probability=0,
        price_offset_bps=(10_000, 10_000),
        volume_lots=(1, 1),
        cash=0,
    )
    idle = ParticipantProfile(count=1, strategy="trend")
    config = MarketConfig(
        initial_prices=(1, 10**12), tick_size=1, profiles=(buyer,), test_participant=idle
    )
    assert simulate(config, seed=1, steps=1).audit.rejected_orders == 1
    with pytest.raises(ValueError, match="tick range"):
        simulate(config, seed=1, steps=2)


@pytest.mark.parametrize("lots", [(7, 7), (15, 16), (1, 100), (391, 902), (1, 1_000_000)])
def test_participant_draws_match_numpy_through_holds_and_mixed_choices(
    lots: tuple[int, int],
) -> None:
    profile = ParticipantProfile(volume_lots=lots)
    for seed, owner in ((0, 0), (1, 11), (2**32 - 1, 256)):
        expected = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, owner])))
        stream = ParticipantStream(seed, owner, profile)
        for step in range(256):
            if step % 3:
                assert stream.choose_book() == expected.integers(2)
            assert stream.random() == expected.random()
            if step % 5 == 0:
                continue
            assert stream.uniform(-100.5, 200.0) == expected.uniform(-100.5, 200.0)
            assert stream.lots() == expected.integers(lots[0], lots[1] + 1)


def test_rejected_volume_draw_consumes_the_next_half_before_another_pair() -> None:
    # The first word maps to a rejected remainder for one million possible lots.
    expected = np.random.Generator(np.random.PCG64(np.random.SeedSequence([2739, 0])))
    stream = ParticipantStream(2739, 0, ParticipantProfile(volume_lots=(1, 1_000_000)))
    assert stream.lots() == expected.integers(1, 1_000_001) == 162_116
    assert stream.random() == expected.random()
    assert stream.choose_book() == expected.integers(2)
    assert stream.lots() == expected.integers(1, 1_000_001)


def test_singleton_draws_and_inactive_owners_preserve_published_random_streams() -> None:
    from regimex.market_export import simulate_export

    idle = ParticipantProfile(count=2, buy_probability=0, sell_probability=0, hold_probability=1)
    fixed_lots = ParticipantProfile(count=3, volume_lots=(3, 3))
    export, _ = simulate_export(
        MarketConfig(profiles=(idle, fixed_lots)),
        seed=1234,
        steps=32,
        configuration_id="singleton",
        run_id="deterministic",
        generator_version="4.1",
    )
    assert (
        export.content_sha256 == "51ad9d278b9ac5a0dfcc5a380b1c06254296db273166648eeec77fe1d69c728c"
    )


@pytest.mark.parametrize(
    "version,digest",
    [
        ("4.0", "d215626f92cc3093baa2f1e6f477feb08cd6ad4b9c182f33c2d01eade953e2ba"),
        ("4.1", "bdd55d3ac70f122c56ed474a9c13918f8148fb3d2c7c7443dd9fc94e38bf229f"),
    ],
)
def test_two_books_keep_their_sampled_order_streams(version: GeneratorVersion, digest: str) -> None:
    from regimex.market_export import sample_snapshot

    snapshot = sample_snapshot(seed=314159, steps=96, instruments=2, generator_version=version)
    assert snapshot.content_sha256 == digest


def test_aggregate_simulation_does_not_materialize_fill_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from regimex import market

    config = sample_market(314159, 2)
    recorded = simulate(config, seed=314159, steps=24, record_events=True)
    assert recorded.journal
    assert any(len(event.trades) > 1 for event in recorded.journal)
    assert any(event.cancelled_lots for event in recorded.journal)

    def unexpected_fill(*args: object) -> None:
        pytest.fail("An aggregate-only run constructed an individual fill")

    monkeypatch.setattr(market, "Trade", unexpected_fill)
    aggregate = simulate(config, seed=314159, steps=24)
    assert aggregate.observations == recorded.observations
    assert aggregate.audit == recorded.audit
    assert aggregate.audit.trades == sum(len(event.trades) for event in recorded.journal)
    for row in aggregate.observations:
        fills = [
            trade
            for event in recorded.journal
            if event.step == row.step
            and recorded.instruments[event.instrument].instrument_id == row.instrument_id
            for trade in event.trades
        ]
        assert row.trade_count == len(fills)
        assert row.trade_volume == pytest.approx(sum(t.lots for t in fills) * config.lot_size)


def test_virtual_asset_names_are_distinct_stable_and_used_in_observations() -> None:
    single = MarketConfig(initial_prices=(100.0,))
    paired = MarketConfig(initial_prices=(100.0, 200.0))
    seen = set()
    for seed in range(64):
        instruments = market_instruments(paired, seed)
        assert instruments == market_instruments(paired, seed)
        assert market_instruments(single, seed) == instruments[:1]
        assert len({instrument.instrument_id for instrument in instruments}) == 2
        for instrument in instruments:
            assert instrument.base_asset in VIRTUAL_BASE_ASSETS
            assert instrument.quote_asset == "USD"
            assert instrument.instrument_id == f"{instrument.base_asset}/USD"
            seen.add(instrument.base_asset)
        run = simulate(paired, seed, 2)
        assert run.instruments == instruments
        assert {row.instrument_id for row in run.observations} == {
            instrument.instrument_id for instrument in instruments
        }
    assert seen == set(VIRTUAL_BASE_ASSETS)


def test_instrument_names_are_independent_of_prices_and_simulation_duration() -> None:
    first = simulate(MarketConfig(initial_prices=(100.0, 200.0)), 41, 2)
    longer = simulate(MarketConfig(initial_prices=(100.0, 200.0)), 41, 4)
    changed = simulate(MarketConfig(initial_prices=(300.0, 400.0)), 41, 2)
    assert first.instruments == longer.instruments
    assert first.observations == longer.observations[: len(first.observations)]
    assert tuple(item.instrument_id for item in first.instruments) == tuple(
        item.instrument_id for item in changed.instruments
    )


@pytest.mark.parametrize("seed", [0, 41, 20261014])
@pytest.mark.parametrize("instrument_count", [1, 2])
def test_sampled_execution_prices_and_balances_remain_consistent(
    seed: int, instrument_count: int
) -> None:
    market = sample_market(seed, instrument_count)
    run = simulate(market, seed, 64)
    assert simulate(market, seed, 64) == run
    assert len(run.observations) == 64 * instrument_count
    previous_prices = {item.instrument_id: item.initial_price for item in run.instruments}
    for observation in run.observations:
        assert observation.last_price is not None
        assert observation.trade_count is not None
        if observation.trade_count == 0:
            assert observation.last_price == previous_prices[observation.instrument_id]
        previous_prices[observation.instrument_id] = observation.last_price
    assert (
        sum(
            balance.cash_units + balance.reserved_cash_units for balance in run.audit.final_balances
        )
        == run.audit.initial_cash_units
    )
    for index, initial_lots in enumerate(run.audit.initial_asset_lots):
        assert (
            sum(
                balance.asset_lots[index] + balance.reserved_asset_lots[index]
                for balance in run.audit.final_balances
            )
            == initial_lots
        )


def test_exchange_rejects_fractional_orders_before_reserving_cash() -> None:
    exchange = Exchange((100,), [Wallet(1000, [10])])
    with pytest.raises(ValueError, match="integer units"):
        exchange.submit(0, 0, "buy", 100, 0.5)  # type: ignore[arg-type]
    assert exchange.next_order == 0 and exchange.wallets[0].reserved_cash == 0


def test_exchange_cannot_treat_shared_balances_as_separate_participants() -> None:
    wallet = Wallet(1000, [10])
    for wallets in ([wallet, wallet], [wallet, Wallet(1000, wallet.assets)]):
        with pytest.raises(ValueError, match="independent wallet"):
            Exchange((100,), wallets)


def test_numpy_integer_order_cannot_overflow_the_wallet_reservation() -> None:
    exchange = Exchange((100,), [Wallet(1000, [10])])
    price = np.int64(2**62)
    lot_count = np.int64(4)
    assert not exchange.submit(0, 0, "buy", price, lot_count).accepted  # type: ignore[arg-type]
    assert exchange.wallets[0].cash == 1000 and exchange.wallets[0].reserved_cash == 0


def test_exchange_order_ownership_survives_reordering_the_callers_wallet_list() -> None:
    wallets = [Wallet(1000, [10]), Wallet(1000, [10])]
    seller, buyer = wallets
    exchange = Exchange((100,), wallets)
    exchange.submit(0, 0, "sell", 99, 2)
    wallets.reverse()
    exchange.submit(1, 0, "buy", 100, 2)
    assert (seller.assets, seller.cash) == ([8], 1198)
    assert (buyer.assets, buyer.cash) == ([12], 802)
    exchange.check_invariants()


def test_rejected_exchange_initialization_does_not_change_supplied_balances() -> None:
    first = Wallet(42, [2])
    with pytest.raises(ValueError, match="nonnegative"):
        Exchange((5,), [first, Wallet(-1, [2])])
    assert first == Wallet(42, [2])


def test_market_simulation_discards_trades_older_than_every_strategy_lookback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from regimex import market

    seller = ParticipantProfile(
        count=1,
        buy_probability=0,
        sell_probability=1,
        hold_probability=0,
        volume_lots=(1, 1),
        # A nonzero offset keeps the trend trader eligible; it rounds to the same tick.
        price_offset_bps=(0.001, 0.001),
    )
    buyer = seller.model_copy(update={"buy_probability": 1.0, "sell_probability": 0.0})
    trend = ParticipantProfile(count=1, strategy="trend", trend_window_trades=2)
    original = market.trend_action
    sizes = []

    def action(history: list[int], window: int, threshold: float) -> market.Side | None:
        sizes.append(len(history))
        return original(history, window, threshold)

    monkeypatch.setattr(market, "trend_action", action)
    run = simulate(MarketConfig(profiles=(seller, buyer), test_participant=trend), 567, 64)
    assert run.audit.trades == 64
    assert max(sizes) < 10
    assert all(row.last_price == 100 for row in run.observations)


@pytest.mark.parametrize(
    "seed",
    [True, False, np.bool_(True), np.bool_(False), 2**32, -1, np.uint64(2**32), np.int32(-1)],
)
def test_native_sample_seed_must_be_representable_in_its_split_group(seed: int) -> None:
    from regimex.market_export import sample_snapshot

    with pytest.raises(ValueError):
        sample_snapshot(seed=seed, steps=3, instruments=1)
    with pytest.raises(ValueError):
        sample_market(seed, 1)
    with pytest.raises(ValueError):
        simulate(MarketConfig(), seed, 3)
    with pytest.raises(ValueError):
        market_instruments(MarketConfig(), seed)
    with pytest.raises(ValueError):
        market_seed_group(seed)


@pytest.mark.parametrize("seed", [np.int32(0), np.int64(13), np.uint32(7), np.uint64(2**32 - 1)])
def test_numpy_integer_seeds_keep_their_streams_in_the_simulator_only(seed: int) -> None:
    from regimex.market_export import sample_snapshot

    config = sample_market(seed, 2)
    assert config == sample_market(int(seed), 2)
    assert market_instruments(config, seed) == market_instruments(config, int(seed))
    assert simulate(config, seed, 3) == simulate(config, int(seed), 3)
    with pytest.raises(ValueError):
        sample_snapshot(seed=seed, steps=3, instruments=2)
    with pytest.raises(ValueError):
        market_seed_group(seed)


def test_seed_group_and_instrument_names_use_the_numeric_value_of_integer_subclasses() -> None:
    class Seed(int, Enum):
        SAMPLE = 1

    assert market_seed_group(Seed.SAMPLE) == market_seed_group(1)
    assert market_instruments(MarketConfig(), Seed.SAMPLE) == market_instruments(MarketConfig(), 1)


@pytest.mark.parametrize("metadata", [{"steps": 4097}, {"configuration_id": ""}])
def test_bad_export_metadata_is_rejected_before_market_simulation(
    monkeypatch: pytest.MonkeyPatch, metadata: dict[str, object]
) -> None:
    from importlib import import_module

    mod = import_module("regimex.market_export")
    monkeypatch.setattr(
        mod, "simulate", lambda *a, **k: pytest.fail("Simulated an unexportable configuration")
    )
    arguments = {"steps": 2, "seed": 24, "configuration_id": "config", "run_id": "run"} | metadata
    with pytest.raises(ValueError):
        mod.simulate_export(MarketConfig(), **arguments)


def test_unknown_generator_version_cannot_be_recorded_as_a_native_run() -> None:
    from importlib import import_module

    mod = import_module("regimex.market_export")
    with pytest.raises(ValueError, match="generator version"):
        mod.simulate_export(
            MarketConfig(),
            seed=17,
            steps=2,
            configuration_id="A",
            run_id="B",
            generator_version="999",
        )


def test_sampled_instrument_count_cannot_be_a_boolean_recipe() -> None:
    from regimex.market_export import sample_snapshot

    with pytest.raises(ValueError, match="instruments"):
        sample_snapshot(seed=11, steps=32, instruments=True)


def test_accepted_orders_cannot_emit_unrepresentable_base_asset_volume() -> None:
    seller = ParticipantProfile(
        count=1,
        buy_probability=0,
        hold_probability=0,
        sell_probability=1,
        volume_lots=(2, 2),
        cash=0,
    )
    config = MarketConfig(lot_size=1e308, profiles=(seller,), test_participant=seller)
    with pytest.raises(ValueError, match="observation exceeds"):
        simulate(config, seed=10, steps=1)


def test_display_units_match_exact_rational_conversion() -> None:
    from fractions import Fraction

    from regimex.market import _observed_units

    for unit in (Fraction(3, 10**12), Fraction(1, 100), Fraction(10**300)):
        for lots in (0, 1, 17, 1000001):
            assert _observed_units(lots, unit) == float(lots * unit)


@pytest.mark.parametrize("cash,lots", [(0, 7), (15.0, 0), (0, 0), (15.0, 7)])
def test_funded_trend_profiles_require_a_first_random_execution(cash: float, lots: int) -> None:
    random = ParticipantProfile(count=2, cash=cash, asset_lots=lots, volume_lots=(1, 1))
    trend = ParticipantProfile(count=3, strategy="trend", trend_window_trades=1)
    config = MarketConfig(
        initial_prices=(1.0, 2.0),
        profiles=(random, trend),
        test_participant=random.model_copy(update={"count": 1}),
    )
    recorded = simulate(config, seed=2311, steps=48, record_events=True)
    projected = simulate(config, seed=2311, steps=48)
    assert projected.audit == recorded.audit
    assert projected.observations == recorded.observations
    if not cash or not lots:
        assert projected.audit.trades == 0


def test_repeated_idle_rows_match_the_journal_grid_and_still_validate_seed() -> None:
    idle = ParticipantProfile(count=2, buy_probability=0, sell_probability=0, hold_probability=1)
    config = MarketConfig(
        initial_prices=(1.5, 2.0),
        profiles=(idle,),
        test_participant=idle.model_copy(update={"count": 1}),
    )
    recorded = simulate(config, seed=15, steps=19, record_events=True)
    idle_run = simulate(config, seed=15, steps=19)
    assert idle_run.audit == recorded.audit
    assert idle_run.observations == recorded.observations
    with pytest.raises(ValueError):
        simulate(config, seed=-1, steps=1)
