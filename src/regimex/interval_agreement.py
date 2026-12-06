"""Temporal overlap for ordered, disjoint intervals on one instrument's grid."""

from collections.abc import Sequence

from regimex.directions import DirectionSpan


def interval_iou(expected: DirectionSpan, actual: DirectionSpan) -> float:
    overlap = max(0, min(expected.stop, actual.stop) - max(expected.start, actual.start))
    union = expected.stop - expected.start + actual.stop - actual.start - overlap
    return overlap / union


def matched_iou_sum(
    reference: Sequence[DirectionSpan], predicted: Sequence[DirectionSpan]
) -> float:
    """Maximum sum of IoUs in a one-to-one matching for a single direction.

    Sweep both sorted lists by end time. Positive-overlap pairs cannot cross,
    so a pair can extend only a matching from before *both* current intervals.
    The two saved prefix optima let us find that score in constant space.
    """
    if len(reference) == len(predicted) == 1:
        return interval_iou(reference[0], predicted[0])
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
