import Lean

namespace Regimex.PauseCandidates

-- If even the latest candidate starts before the earliest end plus the flank,
-- no pair from the sorted candidate list can be selected together.
theorem singlePause (latest earliest gap start stop : Nat) (hs : start ≤ latest)
    (he : earliest ≤ stop) (conflict : latest < earliest + gap) :
    ¬ stop + gap ≤ start := by omega

-- Failure of the gain requirement is conclusive under either drift policy.
theorem gainGate (gainOK driftOK absolute : Bool) :
    (gainOK && (!absolute || driftOK)) =
      (if gainOK then (!absolute || driftOK) else false) := by
  cases gainOK <;> rfl

-- A directional scan can stop at the first present price, just as filtering
-- the whole window and then projecting its first price would. The same lemma
-- applied to the reversed index sequence gives the last price.
def firstKnown : List (Option α) → Option α
  | [] => none
  | none :: xs => firstKnown xs
  | some x :: _ => some x

theorem endpoints (xs : List (Option α)) : firstKnown xs = (xs.filterMap id).head? := by
  induction xs with
  | nil => rfl
  | cons a xs ih => cases a <;> simp [firstKnown, ih, List.filterMap]

-- An empty candidate sequence leaves the same empty vector for all settings,
-- without selecting parents or evaluating a price fit.
theorem emptyConfirmation (fits : α → β → Bool) (settings : List β) :
    settings.map (fun s => ([] : List α).filter (fun a => fits a s)) =
      settings.map (fun _ => ([] : List α)) := rfl

-- With zero coefficient the fitted hinge is already the input column.
-- In Python the integration is centered and finite, so signed zero does not
-- affect the quadratic regression score. Nonzero coefficients reuse the same
-- pointwise product without reassociating either addition.
theorem zeroMiddle (left middle right : Int) :
    (left + 0 * middle, right + 0 * middle) = (left,right) := by simp

-- A hinge's self-product and its projection onto the observations are functions
-- of its own endpoint. Only the cross-product depends on both endpoints.
theorem hingeReuse {Edge Row Score : Type} (hinge : Edge → Row)
    (square project : Row → Score) (cross : Row → Row → Score)
    (a b : Edge) (left right : Row) (sameL : left = hinge a) (sameR : right = hinge b) :
    (square left, square right, project left, project right, cross left right) =
    (square (hinge a), square (hinge b), project (hinge a), project (hinge b),
      cross (hinge a) (hinge b)) := by rw [sameL, sameR]

-- turning_plateau orders candidates by increasing residual. At fixed sample
-- count a later gain can only decrease and its noise penalty can only rise.
-- Assume their comparison has this prefix property. Flatness need not be
-- monotone, so a failed slope test cannot terminate the search.
def gainPrefix (gain : α → Bool) : List α → Prop
  | [] => True
  | x :: xs => (gain x = false → ∀ y ∈ xs, gain y = false) ∧ gainPrefix gain xs

def firstPlateau (gain flat : α → Bool) : List α → Option α
  | [] => none
  | x :: xs =>
    if gain x then (if flat x then some x else firstPlateau gain flat xs) else none

theorem firstPlateau_eq_exhaustive (gain flat : α → Bool) (xs : List α)
    (sorted : gainPrefix gain xs) :
    firstPlateau gain flat xs = (xs.filter fun x => gain x && flat x).head? := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨suffix, rest⟩ := (show _ ∧ _ from sorted)
    cases hg : gain x with
    | false =>
      have empty : (xs.filter fun y => gain y && flat y) = [] :=
        List.filter_eq_nil.mpr fun y hy => by simp [suffix hg y hy]
      simp [firstPlateau, hg, List.filter_cons, empty]
    | true =>
      cases hf : flat x <;> simp [firstPlateau, hg, hf, List.filter_cons, ih rest]

end Regimex.PauseCandidates
