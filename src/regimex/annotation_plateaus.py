"""Price evidence for short horizontal stretches around a change of direction."""

import math

import numpy as np
from numpy.typing import NDArray

from regimex.directions import AnalysisConfig


def turning_plateau(
    executions: NDArray[np.float64],
    boundary: int,
    config: AnalysisConfig,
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
    best_turn = math.inf
    best_plateau = math.inf
    bounds: tuple[int, int] | None = None
    weaker_flank = 0.0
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
        error = np.where(
            (rise > 0) & (fall < 0), np.maximum(0, energy - rise * ly - fall * ry), np.inf
        )
        best_turn = min(best_turn, float(np.min(error[~flat], initial=np.inf)))
        if np.any(flat):
            i = int(np.argmin(np.where(flat, error, np.inf)))
            if flat[i] and error[i] < best_plateau:
                best_plateau = float(error[i])
                bounds = int(a[i]), int(b[i])
                weaker_flank = min(float(rise[i]), -float(fall[i]))
    if bounds is None or not math.isfinite(best_turn):
        return None
    variance = max(config.noise_floor * config.noise_floor, best_plateau / len(x))
    if best_turn - best_plateau <= 2 * math.log(len(x)) * variance:
        return None
    start, stop = bounds
    center = (x >= start) & (x < stop)
    t = x[center] - x[center].mean()
    slope = float(t @ y[center]) / float(t @ t)
    return bounds if abs(slope) < weaker_flank / 4 else None
