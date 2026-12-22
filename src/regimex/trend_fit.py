"""Estimate sustained log-price movement on the original execution grid."""

import math
from dataclasses import dataclass
from itertools import pairwise
from sys import float_info
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from regimex.contracts import Observation
from regimex.directions import (
    DIRECTION_POLICY,
    DIRECTION_POLICY_4_2,
    DIRECTION_POLICY_4_3,
    DIRECTION_POLICY_4_4,
    DIRECTION_POLICY_4_5,
    PREVIOUS_DIRECTION_POLICY,
    AnalysisConfig,
    AutomaticPolicy,
    log_price_return,
)
from regimex.price_fits import center_level, supports_level_shift

type Floats = NDArray[np.float64]
type Steps = NDArray[np.intp]


@dataclass(frozen=True, slots=True)
class TrendFit:
    slope: float
    explained: float
    support_span: int
    slope_roundoff: float = 0.0
    fit_roundoff: float = 0.0

    def sign(self, minimum_fit: float, policy: AutomaticPolicy) -> int:
        if uses_local_returns(policy):
            allowance = max(1024 * float_info.epsilon, self.fit_roundoff)
            minimum_fit -= min(allowance, minimum_fit * 1e-10)
        return int(np.sign(self.slope)) if self.explained >= minimum_fit else 0


def _rounded_minimum(value: float, roundoff: float = 0.0) -> float:
    # Round-off in log prices can land just below an inclusive threshold.
    # Bound the allowance relative to the threshold, even for tiny settings.
    allowance = max(16 * float_info.epsilon, roundoff)
    return value - min(allowance, value * 1e-10)


def movement_threshold(config: AnalysisConfig, roundoff: float) -> float:
    threshold = math.log1p(config.minimum_relative_change)
    if config.version in ("2.0", "2.1"):
        return threshold
    return _rounded_minimum(threshold, roundoff)


def uses_local_returns(policy: AutomaticPolicy) -> bool:
    return policy in (
        DIRECTION_POLICY_4_3,
        DIRECTION_POLICY_4_4,
        DIRECTION_POLICY_4_5,
        DIRECTION_POLICY,
    )


class _Moments(NamedTuple):
    xx: float
    yy: float
    xy: float
    span: int

    def residual(self) -> float:
        return max(0.0, self.yy - self.xy * self.xy / self.xx)


def _center_level(
    values: Floats,
    steps: Steps,
    rows: tuple[Observation, ...] | None,
) -> None:
    """Rebase one level before centering, so a constant price gives exact zeros."""
    if rows is None:
        center_level(values)
        return
    # Two logs relative to a distant opening quote can round to the same value.
    origin = rows[steps[0]].last_price
    assert origin is not None
    for i, step in enumerate(steps):
        price = rows[step].last_price
        assert price is not None
        values[i] = log_price_return(origin, price)
    values -= values.mean()


def _refit(
    x: Floats,
    prices: Floats,
    steps: Steps,
    rows: tuple[Observation, ...] | None,
    cuts: tuple[int, ...],
) -> _Moments:
    """Remove one independent intercept per level before estimating a common slope."""
    # A large change of level can bury the much smaller within-level variance
    # in the prefix-sum differences. Recenter only the chosen candidates.
    x = x.copy()
    y = prices[steps]
    first, last = len(steps), 0
    for start, stop in pairwise((0, *cuts, len(steps))):
        if stop == start + 1:
            # One price fixes its own intercept but gives no evidence about time or slope.
            x[start] = y[start] = 0.0
            continue
        first = min(first, start)
        last = stop - 1
        x[start:stop] -= x[start:stop].mean()
        _center_level(y[start:stop], steps[start:stop], rows)
    return _Moments(float(x @ x), float(y @ y), float(x @ y), int(steps[last] - steps[first]))


def _extra_cuts(steps: Steps, y: Floats, noise_floor: float) -> tuple[int, ...]:
    """Propose one edge offset or two abrupt offsets on the same local trend."""
    if len(steps) < 5:
        return ()
    changes = np.diff(y)
    large = np.abs(changes) > 6 * noise_floor
    if not large.any():
        return ()
    # Compare executions at their actual spacing. Estimate typical movement per
    # step, then allow noise variance to grow with the time between trades.
    elapsed = np.diff(steps)
    rate = np.median(changes / elapsed)
    deviations = np.abs(changes - rate * elapsed) / np.sqrt(elapsed)
    noise = max(noise_floor, 1.4826 * float(np.median(deviations)))
    cuts = np.flatnonzero(large & (deviations > 6 * noise)) + 1
    if len(cuts) == 1 and cuts[0] in (1, len(y) - 1):
        return (int(cuts[0]),)
    # Require at least four prices beyond the two offsets.
    if len(cuts) == 2 and len(y) >= 6:
        return int(cuts[0]), int(cuts[1])
    return ()


def _single_offset(
    x: Floats, y: Floats, straight: _Moments, tolerance: float, *, penalize: bool
) -> tuple[_Moments, int]:
    """Compare a straight line and all cuts with at least two prices per side."""
    prefix = np.vstack(
        (np.zeros((1, 5)), np.column_stack((x, y, x * x, y * y, x * y)).cumsum(axis=0))
    )
    counts = np.arange(2, len(y) - 1, dtype=np.float64)
    left = prefix[2:-2]
    right = prefix[-1] - left
    centered = []
    for sums, count in ((left, counts), (right, len(y) - counts)):
        sx, sy, sxx, syy, sxy = sums.T
        centered.append(
            np.column_stack((sxx - sx * sx / count, syy - sy * sy / count, sxy - sx * sy / count))
        )
    moments = centered[0] + centered[1]
    xx = np.maximum(moments[:, 0], np.finfo(np.float64).tiny)
    yy = np.maximum(moments[:, 1], 0.0)
    xy = moments[:, 2]
    errors = np.maximum(0.0, yy - xy * xy / xx)
    minimum = errors.min() + tolerance
    if straight.residual() <= minimum:
        return straight, 0
    best = int(np.flatnonzero(errors <= minimum)[0])
    if penalize and not supports_level_shift(straight.residual(), errors[best], len(y)):
        return straight, 0
    moments_at_cut = _Moments(float(xx[best]), float(yy[best]), float(xy[best]), straight.span)
    return moments_at_cut, best + 2


def _describe(best: _Moments, count: int, variance_floor: float, precise: bool) -> TrendFit:
    slope = best.xy / best.xx
    if best.yy <= variance_floor:
        return TrendFit(slope, 0.0, best.span)
    explained = min(1.0, max(0.0, slope**2 * best.xx / best.yy))
    if not precise:
        return TrendFit(slope, explained, best.span)
    # Price rounding perturbs the centered log vector by about sqrt(n) half-ulps.
    # The slope projection and the squared correlation use the within-level norms.
    rounding = math.sqrt(count) * (float_info.epsilon / 2)
    return TrendFit(
        slope, explained, best.span, rounding / math.sqrt(best.xx), rounding / math.sqrt(best.yy)
    )


@dataclass(frozen=True, slots=True)
class TrendEvidence:
    """Candidate fits before applying a minimum movement threshold."""

    primary: TrendFit
    two_offsets: TrendFit | None = None
    opposing_levels: bool = False

    def select(self, config: AnalysisConfig) -> TrendFit:
        # Two changes in the same direction may just be a coarse price grid.
        # A consistent opposing drift can rule out a staircase even if the
        # final direction is sideways.
        fit = self.two_offsets
        if fit is not None and fit.sign(config.minimum_directional_fit, DIRECTION_POLICY):
            threshold = movement_threshold(config, fit.slope_roundoff * fit.support_span)
            if self.opposing_levels or abs(fit.slope) * fit.support_span >= threshold:
                return fit
        return self.primary


def fit_trend(
    values: Floats,
    policy: AutomaticPolicy,
    *,
    config: AnalysisConfig,
    original_rows: tuple[Observation, ...] | None = None,
) -> TrendFit:
    """Fit a trend within one piece. Reference policies pin all candidate rules."""
    return trend_evidence(
        values, policy, noise_floor=config.noise_floor, original_rows=original_rows
    ).select(config)


def _opposing_levels(
    prices: Floats, left: int, right: int, slope: float, noise_floor: float
) -> bool:
    """Require independent movement against both offsets in all three levels."""
    sign = 1 if prices[left] > prices[left - 1] else -1
    if sign * slope >= 0:
        return False
    moves = (
        float(prices[left - 1] - prices[0]),
        float(prices[right - 1] - prices[left]),
        float(prices[-1] - prices[right]),
    )
    return all(sign * move < 0 for move in moves) and abs(math.fsum(moves)) >= _rounded_minimum(
        noise_floor
    )


def trend_evidence(
    values: Floats,
    policy: AutomaticPolicy,
    *,
    noise_floor: float,
    original_rows: tuple[Observation, ...] | None = None,
) -> TrendEvidence:
    steps = np.flatnonzero(np.isfinite(values))
    if len(steps) < 2:
        return TrendEvidence(TrendFit(0.0, 0.0, 0))
    x = steps.astype(np.float64)
    x -= np.mean(x)
    y = values[steps]
    y -= np.mean(y)
    straight = _Moments(float(x @ x), float(y @ y), float(x @ y), int(steps[-1] - steps[0]))
    legacy = policy == PREVIOUS_DIRECTION_POLICY
    tolerance = 64 * float_info.epsilon * (max(straight.yy, 1e-18) if legacy else straight.yy)
    variance_floor = 1e-18 if legacy else tolerance
    precise = uses_local_returns(policy)
    if len(y) < 4 or straight.residual() <= tolerance:
        return TrendEvidence(_describe(straight, len(y), variance_floor, precise))

    best, cut = _single_offset(
        x, y, straight, tolerance, penalize=precise or policy == DIRECTION_POLICY_4_2
    )
    if cut and precise:
        best = _refit(x, values, steps, original_rows, (cut,))
        # A resolved slope can have tiny variance relative to the offset.
        variance_floor = 0.0
    primary = _describe(best, len(y), variance_floor, precise)
    if (
        policy not in (DIRECTION_POLICY_4_4, DIRECTION_POLICY_4_5, DIRECTION_POLICY)
        or best.residual() <= tolerance
    ):
        return TrendEvidence(primary)

    cuts = _extra_cuts(steps, y, noise_floor)
    if cuts:
        candidate = _refit(x, values, steps, original_rows, cuts)
        # Replacing a single cut with an edge price still searches a new position.
        additional = 1 if cut else len(cuts)
        if supports_level_shift(
            best.residual(), candidate.residual(), len(y), offsets=additional, tolerance=tolerance
        ):
            fit = _describe(candidate, len(y), 0.0, precise=True)
            if len(cuts) == 2:
                left, right = cuts
                if (y[left] > y[left - 1]) == (y[right] > y[right - 1]):
                    # A stricter movement threshold may turn a trend into
                    # sideways. It must not put both opposing offsets back
                    # and reverse a slope confirmed on every price level.
                    opposing = policy in (
                        DIRECTION_POLICY_4_5,
                        DIRECTION_POLICY,
                    ) and _opposing_levels(y, left, right, fit.slope, noise_floor)
                    return TrendEvidence(primary, fit, opposing)
            return TrendEvidence(fit)
    return TrendEvidence(primary)
