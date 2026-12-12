import Lean

/- _last_change_left sees the ordered, eligible prints strictly before a
   window's exclusive stop. Encode its sentinel -1 as 0 and index i as i+1.
   Only equality of finite prices is used. Gaps can have arbitrary lengths. -/
namespace Regimex.ResidualWindows

variable {α : Type} [DecidableEq α]

def ordered : List (Nat × α) → Prop
  | a :: b :: xs => a.1 ≤ b.1 ∧ ordered (b :: xs)
  | _ => True

def latest : List (Nat × α) → Nat
  | a :: b :: xs => max (if a.2 = b.2 then 0 else a.1 + 1) (latest (b :: xs))
  | _ => 0

/-- A prefix maximum answers every window query without rescanning its prices. -/
theorem flat_iff [Inhabited α] (start : Nat) (xs : List (Nat × α)) (h : ordered xs) :
    latest xs ≤ start ↔ ∃ v, ∀ p ∈ xs, start ≤ p.1 → p.2 = v := by
  induction xs with
  | nil => exact ⟨fun _ => ⟨default, by simp⟩, fun _ => Nat.zero_le _⟩
  | cons a xs ih =>
    cases xs with
    | nil => exact ⟨fun _ => ⟨a.2, by simp⟩, fun _ => Nat.zero_le _⟩
    | cons b tail =>
      rw [ordered] at h
      rw [latest, Nat.max_le, ih h.2]
      constructor
      · rintro ⟨bound, v, equal⟩
        refine ⟨v, ?_⟩
        intro p member inside
        rcases List.mem_cons.mp member with rfl | rest
        · split at bound
          · rename_i same
            exact same.trans (equal b (by simp) (Nat.le_trans inside h.1))
          · omega
        · exact equal p rest inside
      · rintro ⟨v, equal⟩
        constructor
        · by_cases inside : start ≤ a.1
          · have av := equal a (by simp) inside
            have bv := equal b (by simp) (Nat.le_trans inside h.1)
            simp [av, bv]
          · split <;> omega
        · exact ⟨v, fun p hp => equal p (List.mem_cons.mpr (.inr hp))⟩

-- _centered_moments reuses a fit while the included execution prices
-- remain identical. Scale centered prices to integers by a common denominator.
def totalPrice : List (Int × Int) → Int
  | [] => 0
  | p :: prints => p.2 + totalPrice prints

def crossMoment (shift : Int) : List (Int × Int) → Int
  | [] => 0
  | p :: prints => (p.1 + shift) * p.2 + crossMoment shift prints

theorem shiftedCrossMoment (shift : Int) (prints : List (Int × Int)) :
    crossMoment shift prints = crossMoment 0 prints + shift * totalPrice prints := by
  induction prints with
  | nil => simp [crossMoment, totalPrice]
  | cons p prints ih =>
    simp only [crossMoment, totalPrice, ih, Int.add_zero, Int.add_mul, Int.mul_add]
    omega

theorem centeredShift (a b : Int) (prints : List (Int × Int))
    (centered : totalPrice prints = 0) :
    crossMoment a prints = crossMoment b prints := by
  rw [shiftedCrossMoment a, shiftedCrossMoment b, centered]
  simp

end Regimex.ResidualWindows
