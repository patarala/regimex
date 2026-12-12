import Lean

/- In duration_decoder.decode_block, can_split checks whether a block can contain
two adjacent intervals of the minimum duration and observation count. known t
is the number of observed prices in [0, t). -/
namespace Regimex.DecoderSplit

/-- Every admissible switch meets the decoder's whole-block lower bounds. -/
theorem switchRequiresTwoIntervals (known : Nat → Nat)
    (monotone : ∀ a b, a ≤ b → known a ≤ known b)
    (minimum observations size left split right : Nat)
    (leftInBlock : left ≤ split) (rightInBlock : split ≤ right) (endInBlock : right ≤ size)
    (leftDuration : minimum ≤ split - left) (rightDuration : minimum ≤ right - split)
    (leftCount : observations ≤ known split - known left)
    (rightCount : observations ≤ known right - known split) :
    2 * minimum ≤ size ∧ 2 * observations ≤ known size := by
  have hl := monotone left split leftInBlock
  have hr := monotone split right rightInBlock
  have he := monotone right size endInBlock
  omega

-- At most one observation arrives per step. Increasing the batch width to the
-- larger requirement excludes no predecessor of any endpoint in the batch.
theorem batchIndependence (duration observations first stop start count : Nat)
    (inside : stop < first + max duration observations)
    (durationMet : duration ≤ stop - start)
    (countMet : observations ≤ count) (rate : count ≤ stop - start)
    (positive : 0 < duration) : start < first := by omega

-- A permanently eligible competitor on the original timeline is still
-- eligible at every later retained endpoint after compressing the grid.
theorem compressedCompetitor (grid deadline : Nat → Nat) (eligible : Nat → Nat → Prop)
    (ordered : ∀ i j, i ≤ j → grid i ≤ grid j)
    (permanent : ∀ start stop, deadline start ≤ stop → eligible start stop)
    (candidate first later : Nat) (ready : deadline (grid candidate) ≤ grid first)
    (future : first ≤ later) : eligible (grid candidate) (grid later) := by
  exact permanent _ _ (Nat.le_trans ready (ordered first later future))

end Regimex.DecoderSplit
