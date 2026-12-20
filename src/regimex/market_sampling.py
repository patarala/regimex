"""Reproducible market configurations and independent participant streams."""

import operator
from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from regimex.market_config import GENERATOR_VERSION as GENERATOR_VERSION
from regimex.market_config import MarketConfig, ParticipantProfile, market_seed

SamplingFamily = Literal["inactive", "one_sided", "fixed_price", "heterogeneous"]
type SimulationSeed = int | np.integer[Any]

# Participant streams use indices 0 through 256. This fixed index keeps the
# sampled configuration independent of their events and reproducible across runs.
_CONFIGURATION_STREAM = 0xC0FFEE
_WORD_RANGE = 1 << 32
_WORD_MASK = _WORD_RANGE - 1


class ParticipantStream:
    """Interleave order choices and NumPy floating-point draws on one PCG64 stream."""

    def __init__(self, seed: int, owner: int, profile: ParticipantProfile) -> None:
        bits = np.random.PCG64(np.random.SeedSequence([seed, owner]))
        floats = np.random.Generator(bits)
        self.random: Callable[[], float] = floats.random
        self.uniform: Callable[[float, float], float] = floats.uniform
        self._next_pair: Callable[[], int] = bits.random_raw
        self._upper: int | None = None
        self._minimum, maximum = profile.volume_lots
        self._span = maximum - self._minimum + 1
        self._threshold = _WORD_RANGE % self._span

    def _word(self) -> int:
        # PCG64 supplies the low half first. A floating-point draw consumes a
        # fresh pair without discarding the high half held for the next integer.
        upper = self._upper
        if upper is None:
            pair = self._next_pair()
            self._upper = pair >> 32
            return pair & _WORD_MASK
        self._upper = None
        return upper

    def choose_book(self) -> int:
        """NumPy's bounded draw for two instruments uses the top bit."""
        return self._word() >> 31

    def lots(self) -> int:
        if self._span == 1:
            return self._minimum
        # Lemire's bounded integer mapping, as used by Generator.integers.
        # Reject the uneven tail so every permitted quantity is equally likely.
        while True:
            product = self._word() * self._span
            if (product & _WORD_MASK) >= self._threshold:
                return self._minimum + (product >> 32)


def _integer(value: object, message: str) -> int:
    # NumPy also registers durations as integers. Only signed and unsigned
    # integer draws are valid counts in a simulation.
    if isinstance(value, np.integer) and value.dtype.kind in "iu":
        return operator.index(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return operator.index(value)
    raise ValueError(message)


def simulation_seed(seed: SimulationSeed) -> int:
    """Accept NumPy integer draws locally while keeping exported seed contracts strict."""
    return market_seed(_integer(seed, "Simulation seed must be an integer"))


def simulation_steps(steps: int) -> int:
    message = "Simulation steps must be a positive integer"
    count = _integer(steps, message)
    if count < 1:
        raise ValueError(message)
    return count


def _sample_profile(
    rng: np.random.Generator, count: int, strategy: Literal["random", "trend"]
) -> ParticipantProfile:
    width = float(np.exp(rng.uniform(np.log(2), np.log(400))))
    center = float(rng.uniform(-0.5, 0.5) * width)
    buy, sell, hold = (float(x) for x in rng.dirichlet([2, 2, 1]))
    maximum_lots = int(np.exp(rng.uniform(0, np.log(501))))
    minimum_lots = int(rng.integers(1, maximum_lots + 1))
    return ParticipantProfile(
        count=count,
        strategy=strategy,
        buy_probability=buy,
        sell_probability=sell,
        hold_probability=hold,
        price_offset_bps=(center - width, center + width),
        volume_lots=(minimum_lots, maximum_lots),
        cash=float(10 ** rng.uniform(2, 7)),
        asset_lots=int(10 ** rng.uniform(1, 6)),
        trend_window_trades=int(rng.integers(2, 65)),
        trend_threshold=float(10 ** rng.uniform(-4, -1.5)),
    )


def sample_market(seed: SimulationSeed, instrument_count: int) -> MarketConfig:
    """Draw participant profiles and initial prices from a seed."""
    if type(instrument_count) is not int or instrument_count not in (1, 2):
        raise ValueError("one or two instruments are required")
    seed_sequence = np.random.SeedSequence([simulation_seed(seed), _CONFIGURATION_STREAM])
    rng = np.random.Generator(np.random.PCG64(seed_sequence))
    prices = tuple(float(rng.integers(2000, 20001)) / 100 for _ in range(instrument_count))
    choice = rng.random()
    family: SamplingFamily
    if choice < 0.05:
        family = "inactive"
    elif choice < 0.10:
        family = "one_sided"
    elif choice < 0.20:
        family = "fixed_price"
    else:
        family = "heterogeneous"
    profile_count = int(rng.integers(1, 6))
    profiles = [
        _sample_profile(
            rng,
            int(rng.integers(1, 33)),
            "random" if i == 0 or rng.random() < 0.5 else "trend",
        )
        for i in range(profile_count)
    ]
    test_participant = _sample_profile(rng, 1, "random" if rng.random() < 0.5 else "trend")
    configured = [*profiles, test_participant]
    if family == "inactive":
        configured = [
            profile.model_copy(
                update={"buy_probability": 0.0, "sell_probability": 0.0, "hold_probability": 1.0}
            )
            for profile in configured
        ]
    elif family == "one_sided":
        buy = float(rng.integers(2))
        configured = [
            profile.model_copy(
                update={
                    "buy_probability": buy,
                    "sell_probability": 1 - buy,
                    "hold_probability": 0.0,
                }
            )
            for profile in configured
        ]
    elif family == "fixed_price":
        configured = [
            profile.model_copy(update={"price_offset_bps": (0.0, 0.0)}) for profile in configured
        ]
    profiles = configured[:-1]
    profiles = [profiles[int(i)] for i in rng.permutation(len(profiles))]
    return MarketConfig(
        initial_prices=prices, profiles=tuple(profiles), test_participant=configured[-1]
    )
