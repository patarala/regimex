import Lean

/- _refine_cuts in multiscale_segments.py fixes both outer endpoints. Each
   layer adds one segment between neighboring cut offsets. Costs are ordered
   ranks of nonnegative losses (including infinity for forbidden segments).
   Only monotonicity of adding a fixed edge is required, not associativity. -/
namespace Regimex.JointRefinement

variable {Offset : Type}

def score (edge : Nat → Offset → Offset → Nat → Nat) (path : Nat → Offset) : Nat → Nat
  | 0 => 0
  | i + 1 => edge i (path i) (path (i + 1)) (score edge path i)

/-- A minimum predecessor at each offset is sufficient, including when
    moving a cut alone would violate the duration or coverage constraint. -/
theorem optimal (edge : Nat → Offset → Offset → Nat → Nat)
    (best : Nat → Offset → Nat) (chosen other : Nat → Offset) (n : Nat)
    (sameStart : chosen 0 = other 0) (sameEnd : chosen n = other n)
    (initial : best 0 (chosen 0) = 0)
    (monotone : ∀ i a b x y, x ≤ y → edge i a b x ≤ edge i a b y)
    (minimum : ∀ i < n, ∀ a b, best (i+1) b ≤ edge i a b (best i a))
    (trace : ∀ i < n, best (i+1) (chosen (i+1)) =
        edge i (chosen i) (chosen (i+1)) (best i (chosen i))) :
    score edge chosen n ≤ score edge other n := by
  have bound : ∀ i ≤ n, best i (other i) ≤ score edge other i := by
    intro i
    induction i with
    | zero => intro _; simp [← sameStart, initial, score]
    | succ i ih =>
      intro hi
      exact Nat.le_trans (minimum i hi (other i) (other (i+1)))
        (monotone i _ _ _ _ (ih (Nat.le_of_succ_le hi)))
  have exactPath : ∀ i ≤ n, best i (chosen i) = score edge chosen i := by
    intro i
    induction i with
    | zero => intro _; exact initial
    | succ i ih =>
      intro hi
      rw [trace i hi, ih (Nat.le_of_succ_le hi), score]
  rw [← exactPath n (Nat.le_refl n), sameEnd]
  exact bound n (Nat.le_refl n)

end Regimex.JointRefinement
