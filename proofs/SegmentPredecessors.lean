import Lean

/- _best_predecessors in multiscale_segments.py intersects two upper bounds
   over ordered candidate starts. Counts are prefix sums of zero/one flags.
   The signed inequalities also cover endpoints with too few observations. -/
namespace Regimex.SegmentPredecessors

-- A complete span of length n contains n prices. The integer requirement
-- combines a minimum sample count with a fractional threshold at most one.
theorem fullCoverage (n minimum required : Nat)
    (lower : minimum ≤ required) (upper : required ≤ max n minimum) :
    required ≤ n ↔ minimum ≤ n := by omega

-- Once a start fails either criterion, all later starts fail that criterion.
theorem earlierEligible (stop countStop width minimum a b countA countB : Int)
    (ordered : a ≤ b) (monotoneCounts : countA ≤ countB)
    (duration : width ≤ stop - b) (coverage : minimum ≤ countStop - countB) :
    width ≤ stop - a ∧ minimum ≤ countStop - countA := by omega

-- searchsorted(side="right") returns the first index above its key. Equality
-- at the minimum duration or price count therefore retains the candidate.
theorem intersection (index timeLimit countLimit : Nat)
    (start stop countStart countStop width minimum : Int)
    (timeSearch : index < timeLimit ↔ start ≤ stop - width)
    (countSearch : index < countLimit ↔ countStart ≤ countStop - minimum) :
    index < min timeLimit countLimit ↔
      width ≤ stop - start ∧ minimum ≤ countStop - countStart := by omega

-- _covered_grid tests the entire prefix and suffix at a proposed cut.
-- On the finite set of attainable price fractions, take p/q to be the
-- smallest accepted fraction. Joining two accepted neighbors cannot turn
-- either coverage or the minimum observation count into a rejection.
theorem joinCovered (p q minimum left right leftCount rightCount : Nat)
    (leftMinimum : minimum ≤ leftCount)
    (leftCovered : left * p ≤ leftCount * q)
    (rightCovered : right * p ≤ rightCount * q) :
    minimum ≤ leftCount + rightCount ∧
      (left + right) * p ≤ (leftCount + rightCount) * q := by
  constructor
  · exact Nat.le_trans leftMinimum (Nat.le_add_right _ _)
  · rw [Nat.add_mul, Nat.add_mul]
    exact Nat.add_le_add leftCovered rightCovered

end Regimex.SegmentPredecessors
