import Lean

namespace Regimex.OperationalReductions

-- For a JSON field whose ASCII action is neither escaped nor wide-encoded,
-- the raw document contains the full field value as a contiguous sequence.
-- The decoder still checks every candidate record and all other encodings.
def contains (needle data : List UInt8) : Prop :=
  ∃ front back, data = front ++ needle ++ back

theorem tokenBytes (needle : List UInt8) (tokens : List (List UInt8)) (member : needle ∈ tokens) :
    contains needle tokens.join := by
  induction tokens with
  | nil => simp at member
  | cons head tail ih =>
    rcases List.mem_cons.mp member with rfl | rest
    · exact ⟨[], tail.join, rfl⟩
    · obtain ⟨front, back, eq⟩ := ih rest
      exact ⟨head ++ front, back, by simp [List.join, eq, List.append_assoc]⟩

theorem plainActionFilter (needle : List UInt8) (tokens : List (List UInt8))
    (absent : ¬contains needle tokens.join) : needle ∉ tokens := fun h => absent (tokenBytes _ _ h)

-- For a phase with one predictor mode, its complete rows in submission order
-- coincide with that mode's rows, so any metric summary can be reused.
theorem oneMode (summarize : List α → β) (mode : α → Bool) (xs : List α)
    (all : ∀ x ∈ xs, mode x = true) : summarize (xs.filter mode) = summarize xs := by
  apply congrArg summarize
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [List.filter, all x (by simp), ih (fun y hy => all y (by simp [hy]))]

-- Object identifiers reject C0 and DEL. Values above ASCII keep their previous
-- meaning. This models the compiled character class independently of Unicode categories.
def rejectedCode (n : Nat) : Bool := decide (n < 32 ∨ n = 127)
def inClass (n : Nat) : Bool := decide ((0 ≤ n ∧ n ≤ 31) ∨ (127 ≤ n ∧ n ≤ 127))

theorem sameKeyScan (codes : List Nat) : codes.any rejectedCode = codes.any inClass := by
  have same (n : Nat) : rejectedCode n = inClass n := by
    unfold rejectedCode inClass
    apply decide_eq_decide.mpr
    omega
  induction codes with
  | nil => rfl
  | cons n xs ih => simp [List.any, same n, ih]

end Regimex.OperationalReductions
