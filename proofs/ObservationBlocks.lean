import Lean

/- In residual_features, profiles 2.1+ decode the bytes collected by
   observation_availability; 2.0 evaluates the evidence rule on the sliced
   rows. This proves their mask operations equivalent for the same block.
   Block boundaries and floating-point feature calculations are outside the model. -/
namespace Regimex.ExecutionFlags

-- Each optional Boolean says whether a reported total is zero. Observation
-- rejects a positive count with zero volume, and ExportObservation rejects
-- carried or no-execution states when either total is positive.
theorem firstKnownTotal (count volume : Option Bool) (paused : Bool)
    (agree : count = some false → volume ≠ some true)
    (countState : count = some false → paused = false)
    (volumeState : volume = some false → paused = false) :
    count.getD (volume.getD paused) =
      (count == some true || volume == some true || paused) := by
  cases count with
  | none =>
    cases volume with
    | none => rfl
    | some zero => cases zero <;> simp_all
  | some zero =>
    cases zero
    · cases volume with
      | none => simp_all
      | some v => cases v <;> simp_all
    · rfl

private theorem dropMap (f : α → β) (n : Nat) (xs : List α) :
    (xs.map f).drop n = (xs.drop n).map f := by
  induction n generalizing xs with
  | zero => rfl
  | succ n ih =>
    cases xs with
    | nil => rfl
    | cons x xs => exact ih xs

private theorem takeMap (f : α → β) (n : Nat) (xs : List α) :
    (xs.map f).take n = (xs.take n).map f := by
  induction n generalizing xs with
  | zero => rfl
  | succ n ih =>
    cases xs with
    | nil => rfl
    | cons x xs => exact congrArg (List.cons (f x)) (ih xs)

def block (start width : Nat) (xs : List α) : List α :=
  (xs.drop start).take width

def encodeFlag (noExecutions : Bool) : UInt8 := if noExecutions then 1 else 0
def canExecute (flag : UInt8) : Bool := flag == 0

/-- All input lengths, arbitrary evidence predicates, arbitrary block offsets/widths.
    There is no assumption that a price is present or an execution is proven. -/
theorem slicedMask (noExecutions : α → Bool) (start width : Nat) (rows : List α) :
    (block start width (rows.map (encodeFlag ∘ noExecutions))).map canExecute =
      (block start width rows).map (fun row => !(noExecutions row)) := by
  unfold block
  rw [dropMap, takeMap, List.map_map]
  apply congrArg (fun f => ((rows.drop start).take width).map f)
  funext row
  cases h : noExecutions row <;> simp [Function.comp, canExecute, encodeFlag, h]

end Regimex.ExecutionFlags
