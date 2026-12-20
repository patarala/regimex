"""Check the exact integer moments against the independent standard library path."""

import math
import random
import sys
from statistics import pstdev

import pytest

from regimex.finite_statistics import population_std


def test_deviation_rounds_halfway_values_to_even() -> None:
    # For two entries the population deviation is half their absolute difference.
    odd = math.nextafter(1.0, 2.0)
    even = math.nextafter(odd, 2.0)
    assert population_std([1.0, -odd]) == 1.0
    assert population_std([odd, -even]) == even
    tiny = math.ulp(0.0)
    assert population_std([0.0, tiny]).hex() == (0.0).hex()
    assert population_std([0.0, 3 * tiny]) == 2 * tiny


@pytest.mark.parametrize(
    "values",
    [
        [-0.0],
        [0.0] * 4096,
        [1.0] * 32,
        [1.0, math.nextafter(1.0, 2.0)] * 1024,
        [-sys.float_info.max, sys.float_info.max],
        [sys.float_info.max, math.ulp(0.0), -1.0],
        [0.0, sys.float_info.min, math.nextafter(sys.float_info.min, 0.0)],
        [1.0, -1.0] + [0.0] * 4094,
    ],
)
def test_finite_extremes_and_zeros_match_pstdev(values: list[float]) -> None:
    assert population_std(values).hex() == pstdev(values).hex()


def test_integer_moments_are_independent_of_the_order_and_common_scale() -> None:
    rng = random.Random(5904)
    for _ in range(128):
        length = rng.randrange(2, 64)
        values = [math.ldexp(rng.uniform(-1, 1), rng.randint(-1074, 1023)) for _ in range(length)]
        expected = pstdev(values).hex()
        assert population_std(values).hex() == expected
        assert population_std(values[::-1]).hex() == expected


def test_empty_measurements_have_no_population_deviation() -> None:
    with pytest.raises(ValueError):
        population_std([])
