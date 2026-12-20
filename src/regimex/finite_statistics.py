"""Population standard deviation for finite binary64 measurements."""

import math
import sys
from collections.abc import Sequence

_FRACTION_BITS = sys.float_info.mant_dig - 1
_SUBNORMAL_EXPONENT = sys.float_info.min_exp - sys.float_info.mant_dig


def _rounded_deviation(numerator: int, count: int, scale: int) -> float:
    """Round sqrt(numerator) / (count * 2**scale) once, including midpoint ties."""
    if numerator == 0:
        return 0.0
    # Bit lengths locate sqrt(numerator) / count within one power of two.
    # Compare squares to pick the spacing of the adjacent floats exactly.
    power = (numerator.bit_length() - 1) // 2 - (count.bit_length() - 1)
    if power >= 0:
        below = numerator < (count << power) ** 2
    else:
        below = (numerator << (-2 * power)) < count * count
    if below:
        power -= 1
    spacing_exponent = max(power - scale - _FRACTION_BITS, _SUBNORMAL_EXPONENT)

    # In units of that spacing the candidates are consecutive integers.
    # Keeping both sides squared avoids rounding an intermediate variance.
    shift = spacing_exponent + scale
    if shift < 0:
        numerator <<= -2 * shift
    else:
        count <<= shift
    lower = math.isqrt(numerator) // count
    midpoint = ((2 * lower + 1) * count) ** 2
    if 4 * numerator > midpoint or (4 * numerator == midpoint and lower % 2):
        lower += 1
    return math.ldexp(lower, spacing_exponent)


def population_std(values: Sequence[float]) -> float:
    """Accumulate the two moments as integers with one shared binary scale."""
    count = len(values)
    if count == 0:
        raise ValueError("A standard deviation requires at least one observation.")
    total = squares = scale = 0
    for value in values:
        if value == 0.0:
            continue
        numerator, denominator = value.as_integer_ratio()
        bits = denominator.bit_length() - 1
        if bits > scale:
            total <<= bits - scale
            squares <<= 2 * (bits - scale)
            scale = bits
        else:
            numerator <<= scale - bits
        total += numerator
        squares += numerator * numerator
    # Zeros contribute to the population size even when both moments skipped them.
    return _rounded_deviation(count * squares - total * total, count, scale)
