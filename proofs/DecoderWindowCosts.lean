import Lean

/- duration_decoder._possible_switches lower-bounds the cost of a candidate switch
by charging the two forced flanks and the disjoint windows outside them. Costs
are nonnegative dyadics, representable as naturals in common units. The Python
decoder separately allows for rounding of prefix differences and additions. -/
namespace Regimex.DecoderWindowCosts

abbrev Step (Label : Type) := Label × (Label → Nat)

def constantCost (k : Label) : List (Step Label) → Nat
  | [] => 0
  | (_, loss) :: rest => loss k + constantCost k rest

def switchFee [DecidableEq Label] (penalty : Nat) (previous : Option Label) (k : Label) : Nat :=
  match previous with
  | none => 0
  | some j => if j = k then 0 else penalty

def cost [DecidableEq Label] (p : Nat) : Option Label → List (Step Label) → Nat
  | _, [] => 0
  | previous, (k, loss) :: rest => switchFee p previous k + loss k + cost p (some k) rest

private theorem constantOrSwitch [DecidableEq Label] (p : Nat) (rows : List (Step Label)) :
    ∀ k, cost p (some k) rows = constantCost k rows ∨ p ≤ cost p (some k) rows := by
  induction rows with
  | nil => simp [cost, constantCost]
  | cons head tail ih =>
    rcases head with ⟨j, loss⟩
    intro k
    by_cases same : k = j
    · subst k
      rcases ih j with h | h <;> simp [cost, switchFee, constantCost, h] <;> omega
    · right
      simp [cost, switchFee, same]
      omega

-- The first label is free. Even the cheapest possible initial state must pay
-- the window floor. An arbitrary carried-in label can only increase its cost.
theorem windowFloor [DecidableEq Label] [Nonempty Label] (p cheapest : Nat)
    (previous : Option Label) (rows : List (Step Label))
    (lower : ∀ k, cheapest ≤ constantCost k rows) :
    min cheapest p ≤ cost p previous rows := by
  cases rows with
  | nil =>
    have h := lower (Classical.choice (inferInstance : Nonempty Label))
    simp [constantCost] at h
    simp [cost, h]
  | cons head tail =>
    rcases head with ⟨k, loss⟩
    have le := lower k
    rcases constantOrSwitch p tail k with h | h <;> simp [cost, constantCost] at * <;> omega

private def ending (previous : Option Label) : List (Step Label) → Option Label
  | [] => previous
  | (k, _) :: rest => ending (some k) rest

private theorem appendCost [DecidableEq Label] (p : Nat) (xs ys : List (Step Label)) :
    ∀ previous, cost p previous (xs ++ ys) =
      cost p previous xs + cost p (ending previous xs) ys := by
  induction xs with
  | nil => simp [ending, cost]
  | cons head tail ih =>
    rcases head with ⟨k, loss⟩
    simp [ending, cost, ih, Nat.add_assoc]

/-- Summing the window floors outside the forced flanks never double-charges a
switch. The previous label includes any crossing between consecutive windows. -/
theorem disjointWindows [DecidableEq Label] [Nonempty Label] (p : Nat)
    (cheapest : List (Step Label) → Nat) (lower : ∀ w k, cheapest w ≤ constantCost k w)
    (windows : List (List (Step Label))) :
    ∀ previous, windows.foldr (fun w total => min (cheapest w) p + total) 0 ≤
      cost p previous windows.join := by
  induction windows with
  | nil => simp [cost]
  | cons w tail ih =>
    intro previous
    have head := windowFloor p (cheapest w) previous w (lower w)
    have rest := ih (ending previous w)
    simp only [List.join, List.foldr, appendCost]
    omega

private def flank (k : Label) (rows : List (Label → Nat)) : List (Step Label) :=
  rows.map (fun loss => (k, loss))

private theorem flankEnd (k : Label) (rows : List (Label → Nat)) :
    ending (some k) (rows.map (fun loss => (k, loss))) = some k := by
  induction rows with
  | nil => rfl
  | cons _ _ ih => exact ih

private theorem flankCost [DecidableEq Label] (p : Nat) (k : Label) (rows : List (Label → Nat)) :
    cost p (some k) (rows.map (fun loss => (k, loss))) =
      rows.foldr (fun loss total => loss k + total) 0 := by
  induction rows with
  | nil => rfl
  | cons loss rest ih =>
    change switchFee p (some k) k + loss k + cost p (some k) (rest.map (fun f => (k, f))) = _
    simp [switchFee, ih, List.foldr]

private theorem discardGaps
    {before after left right firstLeft firstRight p leftGap entry rightGap u v : Nat}
    (hb : before ≤ u) (ha : after ≤ v) :
    before + (firstLeft + left) + p + (firstRight + right) + after ≤
      u + (leftGap + (entry + firstLeft + left + (p + firstRight + right + (rightGap + v)))) :=
  by omega

/-- Every path switching from x to y pays the fixed-class regrets on both flanks,
the middle switch, and the window floors outside the two unchecked gaps. -/
theorem switchLowerBound [DecidableEq Label] [Nonempty Label] (p : Nat)
    (cheapest : List (Step Label) → Nat) (lower : ∀ w k, cheapest w ≤ constantCost k w)
    (before after : List (List (Step Label))) (leftGap rightGap : List (Step Label))
    (previous : Option Label) (x y : Label) (different : x ≠ y)
    (l r : Label → Nat) (ls rs : List (Label → Nat)) :
    before.foldr (fun w total => min (cheapest w) p + total) 0 +
      (l x + ls.foldr (fun loss total => loss x + total) 0) + p +
      (r y + rs.foldr (fun loss total => loss y + total) 0) +
      after.foldr (fun w total => min (cheapest w) p + total) 0 ≤
      cost p previous (before.join ++ (leftGap ++ (flank x (l :: ls) ++
        (flank y (r :: rs) ++ (rightGap ++ after.join))))) := by
  have hb := disjointWindows p cheapest lower before previous
  have ha := disjointWindows p cheapest lower after (ending (some y) rightGap)
  simp only [appendCost]
  simp only [flank, List.map, cost, ending, flankEnd, flankCost]
  have middle : switchFee p (some x) y = p := by simp [switchFee, different]
  rw [middle]
  exact discardGaps hb ha

end Regimex.DecoderWindowCosts
