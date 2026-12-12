import Lean

/- duration_decoder.minimum_cost_path adds binary64 log losses expressed in
   a common integer unit. These statements concern the integer recurrence,
   after conversion. They make no assumption about how log is rounded. -/
namespace Regimex.DurationFrontier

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

end Regimex.DurationFrontier
