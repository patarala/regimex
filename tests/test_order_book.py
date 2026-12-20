"""Compare matching against a ledger that derives free funds from all open orders."""

import random
from dataclasses import dataclass

import pytest

from regimex.order_book import Exchange, Side, Submission, Trade, Wallet


@dataclass
class Limit:
    number: int
    owner: int
    instrument: int
    side: Side
    price: int
    lots: int

    def priority(self) -> tuple[int, int]:
        return (self.price if self.side == "sell" else -self.price, self.number)


class Ledger:
    """Track total holdings. Only executions transfer assets between accounts."""

    def __init__(self, wallets: list[Wallet]) -> None:
        self.cash = [wallet.cash for wallet in wallets]
        self.assets = [wallet.assets.copy() for wallet in wallets]
        self.open: list[Limit] = []
        self.history: list[list[int]] = [[] for _ in wallets[0].assets]

    def available(self) -> list[Wallet]:
        free = [
            Wallet(cash, assets.copy(), reserved_assets=[0] * len(assets))
            for cash, assets in zip(self.cash, self.assets, strict=True)
        ]
        for order in self.open:
            wallet = free[order.owner]
            if order.side == "buy":
                wallet.cash -= order.price * order.lots
                wallet.reserved_cash += order.price * order.lots
            else:
                wallet.assets[order.instrument] -= order.lots
                wallet.reserved_assets[order.instrument] += order.lots
        return free

    def submit(self, order: Limit) -> Submission:
        wallet = self.available()[order.owner]
        instrument = order.instrument
        if order.side == "buy":
            if wallet.cash < order.price * order.lots:
                return Submission(False)
        elif wallet.assets[instrument] < order.lots:
            return Submission(False)

        eligible = [
            other
            for other in self.open
            if other.instrument == instrument
            and other.side != order.side
            and (other.price <= order.price if order.side == "buy" else other.price >= order.price)
        ]
        fills: list[Trade] = []
        for maker in sorted(eligible, key=Limit.priority):
            if maker.owner == order.owner:
                return Submission(True, tuple(fills), order.lots)
            quantity = min(maker.lots, order.lots)
            buyer, seller = (order, maker) if order.side == "buy" else (maker, order)
            self.cash[buyer.owner] -= maker.price * quantity
            self.cash[seller.owner] += maker.price * quantity
            self.assets[buyer.owner][instrument] += quantity
            self.assets[seller.owner][instrument] -= quantity
            self.history[instrument].append(maker.price)
            fills.append(
                Trade(
                    maker.owner,
                    order.owner,
                    instrument,
                    maker.price,
                    quantity,
                    maker.number,
                    order.number,
                )
            )
            maker.lots -= quantity
            order.lots -= quantity
            if not maker.lots:
                self.open.remove(maker)
            if not order.lots:
                break
        if order.lots:
            self.open.append(order)
        return Submission(True, tuple(fills))


def test_order_priority_reserves_and_partial_fills_match_an_independent_ledger() -> None:
    rng = random.Random(142857)
    wallets = [Wallet(150, [8, 8]) for _ in range(7)]
    expected = Ledger(wallets)
    actual = Exchange((8, 10), wallets)
    for number in range(1000):
        order = Limit(
            number,
            rng.randrange(len(wallets)),
            rng.randrange(2),
            "buy" if rng.randrange(2) else "sell",
            rng.randint(4, 13),
            rng.randint(1, 6),
        )
        receipt = actual.submit(order.owner, order.instrument, order.side, order.price, order.lots)
        assert receipt == expected.submit(order), number
        assert actual.wallets == expected.available(), number
        assert actual.history == expected.history, number
        assert actual.next_order == number + 1
        actual.check_invariants()


def test_wallet_does_not_keep_an_external_alias_to_the_opening_inventory() -> None:
    inventory = [3]
    exchange = Exchange((100,), [Wallet(1000, inventory)])
    inventory[0] = 100
    assert not exchange.submit(0, 0, "sell", 100, 4).accepted
    exchange.check_invariants()


def test_integer_subclasses_cannot_change_the_order_price_during_conversion() -> None:
    class Price(int):
        def __int__(self) -> int:
            return 1

    exchange = Exchange((100,), [Wallet(10, [2])])
    assert not exchange.submit(0, 0, "buy", Price(100), 1).accepted
    exchange.check_invariants()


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


def test_immediate_price_improvement_cannot_fund_an_oversized_order() -> None:
    exchange = Exchange((100,), [Wallet(199, [0]), Wallet(0, [2])])
    exchange.submit(1, 0, "sell", 90, 2)
    assert not exchange.submit(0, 0, "buy", 100, 2).accepted
    assert exchange.history == [[]]
    assert exchange.wallets[0].cash == 199
    assert exchange.asks[0][0][2].remaining == 2
    exchange.check_invariants()


def test_mixed_prices_leave_only_the_unfilled_lots_reserved() -> None:
    exchange = Exchange((100,), [Wallet(500, [0]), Wallet(0, [3])])
    exchange.submit(1, 0, "sell", 98, 2)
    exchange.submit(1, 0, "sell", 95, 1)
    totals = exchange.execute(0, 0, "buy", 100, 5)
    assert (totals.trade_count, totals.traded_lots, totals.trades) == (2, 3, ())
    assert exchange.wallets[0] == Wallet(9, [3], reserved_cash=200, reserved_assets=[0])
    assert exchange.wallets[1] == Wallet(291, [0], reserved_assets=[0])
    assert exchange.history == [[95, 98]]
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


def test_opposite_order_cannot_change_a_one_sided_market() -> None:
    wallets = [Wallet(1000, [10]), Wallet(1000, [10])]
    exchange = Exchange((100,), wallets, only_side="sell")
    exchange.submit(0, 0, "sell", 98, 3)
    with pytest.raises(ValueError, match="invalid order"):
        exchange.submit(1, 0, "buy", 105, 4)
    assert exchange.next_order == 1
    assert exchange.wallets[1] == Wallet(1000, [10], reserved_assets=[0])
    assert exchange.history == [[]]
    exchange.check_invariants()
