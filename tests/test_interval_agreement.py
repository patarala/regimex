"""One-to-one overlap credit on the original time grid."""

from collections.abc import Sequence
from itertools import combinations, pairwise, permutations, product

import pytest

from regimex.directions import Direction, DirectionSpan
from regimex.interval_agreement import interval_iou, matched_iou_sum


def span(start: int, stop: int) -> DirectionSpan:
    return DirectionSpan(
        instrument_id="A/Q", start=start, stop=stop, direction=Direction.GROWTH, status="observed"
    )


def test_best_matching_can_skip_the_largest_overlap() -> None:
    reference = [span(0, 10), span(11, 15)]
    predicted = [span(0, 3), span(4, 15)]
    # Taking the largest edge (6/15) leaves both other intervals unmatched.
    assert matched_iou_sum(reference, predicted) == pytest.approx(3 / 10 + 4 / 11)


def test_shifts_earn_partial_credit_even_when_the_threshold_result_is_tied() -> None:
    reference = [span(0, 40)]
    offsets = (0, 1, 4, 10, 15, 39, 40)
    observed = [matched_iou_sum(reference, [span(d, 40 + d)]) for d in offsets]
    assert observed == pytest.approx([(40 - d) / (40 + d) for d in offsets])
    assert all(earlier > later for earlier, later in pairwise(observed))


def test_fragmentation_and_merging_cannot_claim_the_same_interval_twice() -> None:
    whole = [span(0, 10)]
    fragments = [span(0, 1), span(2, 10)]
    assert matched_iou_sum(whole, fragments) == pytest.approx(0.8)
    assert matched_iou_sum(fragments, whole) == pytest.approx(0.8)


def runs(mask: tuple[bool, ...]) -> list[DirectionSpan]:
    result = []
    start = None
    for step, present in enumerate((*mask, False)):
        if present and start is None:
            start = step
        if not present and start is not None:
            result.append(span(start, step))
            start = None
    return result


def exhaustive_iou_sum(
    reference: Sequence[DirectionSpan], predicted: Sequence[DirectionSpan]
) -> float:
    # Zero-IoU pairs can extend any partial matching to a full assignment
    # of the smaller set without decreasing the best score.
    count = min(len(reference), len(predicted))
    return max(
        sum(interval_iou(a, b) for a, b in zip(left, right, strict=True))
        for left in combinations(reference, count)
        for right in permutations(predicted, count)
    )


def test_matches_exhaustive_assignments_on_every_pair_of_six_step_masks() -> None:
    partitions = [runs(mask) for mask in product((False, True), repeat=6)]
    for reference, predicted in product(partitions, repeat=2):
        assert matched_iou_sum(reference, predicted) == pytest.approx(
            exhaustive_iou_sum(reference, predicted)
        )
