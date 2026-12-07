"""Temporal overlap for ordered, disjoint intervals on one instrument's grid."""

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from operator import attrgetter

from regimex.directions import DirectionSpan


def interval_iou(expected: DirectionSpan, actual: DirectionSpan) -> float:
    overlap = min(expected.stop, actual.stop) - max(expected.start, actual.start)
    if overlap <= 0:
        return 0.0
    return overlap / (expected.stop - expected.start + actual.stop - actual.start - overlap)


def matched_iou_sum(
    reference: Sequence[DirectionSpan], predicted: Sequence[DirectionSpan]
) -> float:
    """Maximum sum of IoUs in a one-to-one matching for a single direction.

    Sweep both sorted lists by end time. Positive-overlap pairs cannot cross,
    so a pair can extend only a matching from before *both* current intervals.
    The two saved prefix optima let us find that score in constant space.
    """
    if not reference or not predicted:
        return 0.0
    if len(reference) == len(predicted) == 1:
        return interval_iou(reference[0], predicted[0])
    if reference[-1].stop <= predicted[0].start or predicted[-1].stop <= reference[0].start:
        return 0.0
    if len(reference) == 1 or len(predicted) == 1:
        span, others = (
            (reference[0], predicted) if len(reference) == 1 else (predicted[0], reference)
        )
        # A singleton can have one partner. Only intervals touching its interior
        # can contribute; both endpoints of the disjoint list are ordered.
        start = bisect_right(others, span.start, key=attrgetter("stop"))
        stop = bisect_left(others, span.stop, lo=start, key=attrgetter("start"))
        return max((interval_iou(span, others[i]) for i in range(start, stop)), default=0.0)
    left = right = 0
    best = before_reference = before_prediction = 0.0
    while left < len(reference) and right < len(predicted):
        expected, actual = reference[left], predicted[right]
        compatible = min(before_reference, before_prediction)
        best = max(best, compatible + interval_iou(expected, actual))
        if expected.stop <= actual.stop:
            left += 1
            before_reference = best
        if actual.stop <= expected.stop:
            right += 1
            before_prediction = best
    return best
