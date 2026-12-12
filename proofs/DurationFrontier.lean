import Lean

/- duration_decoder.minimum_cost_path adds binary64 log losses expressed in
   a common integer unit. These statements concern the integer recurrence,
   after conversion. They make no assumption about how log is rounded. -/
namespace Regimex.DurationFrontier

-- coverage_balance uses one fraction for every positive length on a finite
-- grid. Acceptance need only be monotone in the ratio. This includes a
-- comparison after rounding the ratio, provided need gives the first
-- accepted count at each length and argmin selects a least fraction.
theorem tightestFraction {L : Type} (length need : L → Nat)
    (accepts : L → Nat → Prop)
    (first : ∀ i count, accepts i count ↔ need i ≤ count)
    (monotone : ∀ i j x y, accepts i x → x * length j ≤ y * length i → accepts j y)
    (q : L) (least : ∀ i, need q * length i ≤ need i * length q)
    (i : L) (count : Nat) :
    accepts i count ↔ need q * length i ≤ count * length q := by
  constructor
  · intro accepted
    exact Nat.le_trans (least i) (Nat.mul_le_mul_right _ ((first i count).mp accepted))
  · exact monotone q i (need q) count ((first q (need q)).mpr (Nat.le_refl _))

-- Coverage balance is observed count times the denominator of the least
-- acceptable fraction minus elapsed time times its numerator. A difference
-- of balances compares the corresponding span against the same fraction.
theorem balanceTest (seenStart seenStop needStart needStop : Int) :
    needStop - needStart ≤ seenStop - seenStart ↔
      seenStart - needStart ≤ seenStop - needStop := by omega

-- Each adjacent covered interval has nondecreasing balance. Thus a possible
-- cut belongs to the range from the first to the last balance, even if the
-- intermediate balances (at steps inside intervals) dip below zero.
def Covered (balance : Nat → Int) (first : Nat) : List Nat → Prop
  | [] => True
  | t :: ts => balance first ≤ balance t ∧ Covered balance t ts

theorem coveredCuts (balance : Nat → Int) (first last : Nat) (cuts : List Nat)
    (covered : Covered balance first (cuts ++ [last])) :
    balance first ≤ balance last ∧
      ∀ t ∈ cuts, balance first ≤ balance t ∧ balance t ≤ balance last := by
  induction cuts generalizing first with
  | nil => simpa [Covered] using covered
  | cons head tail ih =>
    simp only [List.cons_append, Covered] at covered
    obtain ⟨step, rest⟩ := covered
    obtain ⟨terminal, inside⟩ := ih head rest
    refine ⟨by omega, ?_⟩
    intro t ht
    rcases List.mem_cons.mp ht with eq | later
    · subst t
      exact ⟨step, terminal⟩
    · have h := inside t later
      omega

-- The first two fields of a candidate are its cost and switch count.
-- The remaining tie keys (start and previous class) never depend on the end.
def prefers (costA costB : Int) (switchesA switchesB : Nat) (tie : Prop) : Prop :=
  costA < costB ∨ (costA = costB ∧
    (switchesA < switchesB ∨ (switchesA = switchesB ∧ tie)))

-- A prefix minimum in offset order is a minimum in final score order at
-- every eligible endpoint. CostA and costB already include any switch fee.
theorem offsetOrder (costA costB prefixA prefixB finish : Int)
    (switchesA switchesB : Nat) (tie : Prop) :
    prefers (costA - prefixA) (costB - prefixB) switchesA switchesB tie ↔
      prefers (costA + (finish - prefixA)) (costB + (finish - prefixB))
        switchesA switchesB tie := by
  unfold prefers
  have lt : costA - prefixA < costB - prefixB ↔
      costA + (finish - prefixA) < costB + (finish - prefixB) := by omega
  have eq : costA - prefixA = costB - prefixB ↔
      costA + (finish - prefixA) = costB + (finish - prefixB) := by omega
  rw [lt, eq]

-- A genuine switch can start from the best prefix whenever it ends in a
-- different class. Otherwise extending the best prefix wins, even if the
-- alternative prefix was tied in cost and the switch fee is zero. The two
-- covered spans also form one covered span.
theorem keepBestPrefix (best other extension fee left mid right : Int)
    (bestCount otherCount : Nat) (feeNonnegative : 0 ≤ fee)
    (optimal : prefers best other bestCount otherCount True)
    (first : left ≤ mid) (second : mid ≤ right) :
    left ≤ right ∧ prefers (best + extension) (other + fee + extension)
      bestCount (otherCount + 1) False := by
  unfold prefers at *
  simp at *
  omega

-- A single rank suffices if each end covers the largest balance among
-- starts that meet the duration constraint.
theorem singleRank (balance : Nat → Int) (prefixMax : Nat → Int)
    (dominates : ∀ a b, a ≤ b → balance a ≤ prefixMax b)
    (first last width : Nat) (duration : first + width ≤ last)
    (check : prefixMax (last - width) ≤ balance last) :
    balance first ≤ balance last := by
  exact Int.le_trans (dominates first (last - width) (by omega)) check

-- The switch screen rounds each step loss and each fee down to a coarser
-- unit. All numbers here are costs in common fine units. An exact optimum
-- is within the reference path's rounding allowance, so even tied optima
-- survive the screen. Subtracting the same row minima preserves the bound.
theorem keepCoarseTie (sampleLoss fees coarseLoss coarseFees optimal coarseOptimal
    floor lowerBound common allowance : Int)
    (lossError : sampleLoss - coarseLoss ≤ allowance)
    (feeError : fees - coarseFees ≤ allowance)
    (roundedDown : coarseOptimal ≤ optimal)
    (best : optimal ≤ sampleLoss + fees)
    (lower : lowerBound ≤ coarseOptimal - common)
    (upper : coarseLoss + coarseFees - common ≤ floor) :
    lowerBound ≤ floor + 2 * allowance := by omega

end Regimex.DurationFrontier
