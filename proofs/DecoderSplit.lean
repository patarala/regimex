import Lean

/- In segmentation._decode_block, can_split checks whether a block can contain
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

end Regimex.DecoderSplit
