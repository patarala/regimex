import Lean

/- The worker compares the ordered stream of field references. Each decoded
   row has the same positive number of fields. A retained reference to an
   immutable JSON scalar keeps its value, including its type and sign. -/
namespace Regimex.PredictionGuard

def fixedWidth (width : Nat) (rows : List (List α)) : Prop :=
  ∀ row ∈ rows, row.length = width

-- Flattening cannot conceal a dropped, reordered or re-partitioned row.
theorem rowsOfStream {width : Nat} (positive : 0 < width)
    {before after : List (List α)}
    (left : fixedWidth width before) (right : fixedWidth width after)
    (same : before.join = after.join) : before = after := by
  induction before generalizing after with
  | nil =>
    cases after with
    | nil => rfl
    | cons row rest =>
      have size := right row (by simp)
      have empty := congrArg List.length same
      simp only [List.join_cons, List.join_nil, List.length_append, List.length_nil] at empty
      omega
  | cons row rest ih =>
    have size := left row (by simp)
    cases after with
    | nil =>
      have empty := congrArg List.length same
      simp only [List.join_cons, List.join_nil, List.length_append, List.length_nil] at empty
      omega
    | cons next tail =>
      have nextSize := right next (by simp)
      rw [List.join_cons, List.join_cons] at same
      obtain ⟨first, remaining⟩ := List.append_inj same (size.trans nextSize.symm)
      have later := ih (fun r h => left r (List.mem_cons_of_mem _ h))
        (fun r h => right r (List.mem_cons_of_mem _ h)) remaining
      rw [first, later]

-- The original digest was checked by the supervisor. The input to any
-- deterministic encoder is unchanged when both the header and the ordered
-- field references agree. No assumption about digest uniqueness is needed.
theorem verifiedContent {width : Nat} (positive : 0 < width)
    {before after : List (List Ref)} (left : fixedWidth width before)
    (right : fixedWidth width after) (same : before.join = after.join)
    (value : Ref → Scalar) (encode : Header → List (List Scalar) → Output)
    {h₁ h₂ : Header} (header : h₁ = h₂) {expected : Output}
    (checked : encode h₁ (before.map (List.map value)) = expected) :
    encode h₂ (after.map (List.map value)) = expected := by
  rw [← header, ← rowsOfStream positive left right same]
  exact checked

end Regimex.PredictionGuard
