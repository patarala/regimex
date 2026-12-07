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

end Regimex.PauseCandidates
