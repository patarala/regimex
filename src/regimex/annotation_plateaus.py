"""Price evidence for short horizontal stretches around a change of direction."""

import math

import numpy as np
from numpy.typing import NDArray

from regimex.directions import AnalysisConfig


def turning_plateau(
    executions: NDArray[np.float64],
    boundary: int,
    config: AnalysisConfig,
    *,
    search_flat_centers: bool = True,
) -> tuple[int, int] | None:
    """Compare a sharp peak with a flat top between two independently fitted slopes.

    The caller reflects valleys and passes one common price window in original
    step units. Every candidate uses the same executions, including both flanks.
    """
    scale = config.min_duration
    size = len(executions)
    x = np.flatnonzero(np.isfinite(executions))
    if size < 3 * scale or len(x) < 3 * config.minimum_observations:
        return None
    y = executions[x]
    y = y - np.mean(y)
    stride = max(1, scale // 8)
    # A two-line turn is the zero-width candidate. Search around the initial
    # split because a first-pass fit can place it near either end of a plateau.
    starts = np.union1d(
        np.arange(
            max(scale, boundary - 5 * scale // 2),
            min(size - scale, boundary + scale // 2) + 1,
            stride,
        ),
        [boundary],
    )
    widths = np.r_[0, np.arange(scale, 2 * scale + 1, stride)]
    left, right = np.broadcast_arrays(starts[:, None], starts[:, None] + widths[None, :])
    feasible = (left >= scale) & (right <= size - scale) & (right >= boundary - scale // 2)
    left, right = left[feasible], right[feasible]
    left_count = np.searchsorted(x, left)
    right_count = len(x) - np.searchsorted(x, right)
    center_count = len(x) - left_count - right_count
    enough = (
        (left_count >= config.minimum_observations)
        & (right_count >= config.minimum_observations)
        & ((left == right) | (center_count >= config.minimum_observations))
    )
    left, right = left[enough], right[enough]
    if not np.any(left == right) or not np.any(left < right):
        return None

    # Centering the two hinge columns removes the common intercept. Compare
    # residual errors for one shared set of prices, independently of tick size.
    errors = np.empty(len(left), dtype=np.float64)
    flanks = np.empty_like(errors)
    energy = float(y @ y)
    batch_size = max(1, 32_768 // len(x))
    for offset in range(0, len(left), batch_size):
        a = left[offset : offset + batch_size]
        b = right[offset : offset + batch_size]
        flat = a < b
        # Pairs sharing an endpoint also share its centered hinge and two
        # inner products. Only the product between the two hinges is pair-specific.
        left_edges, left_index = np.unique(a, return_inverse=True)
        right_edges, right_index = np.unique(b - flat, return_inverse=True)
        rising = np.minimum(x - left_edges[:, None], 0).astype(np.float64)
        falling = np.maximum(x - right_edges[:, None], 0).astype(np.float64)
        rising -= rising.mean(axis=1, keepdims=True)
        falling -= falling.mean(axis=1, keepdims=True)
        ll = np.einsum("ij,ij->i", rising, rising)[left_index]
        rr = np.einsum("ij,ij->i", falling, falling)[right_index]
        lr = np.einsum("ij,ij->i", rising[left_index], falling[right_index])
        ly = np.einsum("ij,j->i", rising, y)[left_index]
        ry = np.einsum("ij,j->i", falling, y)[right_index]
        determinant = ll * rr - lr**2
        # Both flanks have at least two distinct execution timestamps.
        rise = (rr * ly - lr * ry) / determinant
        fall = (ll * ry - lr * ly) / determinant
        errors[offset : offset + len(a)] = np.where(
            (rise > 0) & (fall < 0), np.maximum(0, energy - rise * ly - fall * ry), np.inf
        )
        flanks[offset : offset + len(a)] = np.minimum(rise, -fall)

    best_turn = float(np.min(errors[left == right]))
    if not math.isfinite(best_turn):
        return None
    # A small shift can yield a flatter center at almost the same residual.
    # The required gain increases with error, so the first failed gain ends the search.
    errors[left == right] = np.inf
    penalty = 2 * math.log(len(x))
    for i in np.argsort(errors, kind="stable"):
        error = float(errors[i])
        variance = max(config.noise_floor * config.noise_floor, error / len(x))
        if best_turn - error <= penalty * variance:
            break
        start, stop = int(left[i]), int(right[i])
        center = (x >= start) & (x < stop)
        t = x[center] - x[center].mean()
        slope = float(t @ y[center]) / float(t @ t)
        if abs(slope) < flanks[i] / 4:
            return start, stop
        if not search_flat_centers:
            # Saved policies through 4.5 only considered the smallest residual.
            break
    return None
