import Lean

/- In trend_pauses._candidates, flank statistics at each position use the
   original prefix differences and coordinate origin. Only the valid range
   and the pairing of the left and right flank arrays change. -/
namespace Regimex.PauseScan

/-- `i` is the start of the left flank. `w` is the plateau width, and both
flanks have width `f`. Evidence tests can be arbitrary binary64 computations. -/
def original (n f w i : Nat) (left right : Nat → Bool) : Bool :=
  decide (i + f + w + f ≤ n) && left i && right (i + f + w)

/-- Both cropped arrays have length `n - 3*f + 1`. The right array starts
at original position `2*f`, and widening a plateau shifts it by `w-f`. -/
def cropped (n f w i : Nat) (left right : Nat → Bool) : Bool :=
  decide (i < n - 3 * f + 1 - (w - f)) && left i && right (2 * f + (i + (w - f)))

theorem samePairing (n f w i : Nat) (left right : Nat → Bool)
    (width : f ≤ w) (fits : f + w + f ≤ n) :
    original n f w i left right = cropped n f w i left right := by
  have indexEq : i + f + w = 2 * f + (i + (w - f)) := by omega
  by_cases hit : i + f + w + f ≤ n
  · have croppedHit : i < n - 3 * f + 1 - (w - f) := by omega
    simp [original, cropped, hit, croppedHit]
    rw [indexEq]
  · have croppedMiss : ¬ i < n - 3 * f + 1 - (w - f) := by omega
    simp [original, cropped, hit, croppedMiss]

/-- The order and multiplicity of candidate starts are preserved, including
at either endpoint of the trend. The input may be any list of starts. -/
theorem sameCandidates (starts : List Nat) (n f w : Nat) (left right : Nat → Bool)
    (width : f ≤ w) (fits : f + w + f ≤ n) :
    starts.filter (fun i => original n f w i left right) =
      starts.filter (fun i => cropped n f w i left right) := by
  simp only [samePairing n f w _ left right width fits]

/-- The right moment lookup after filtering accesses the same pair of prefix values,
with the same origin. No real-number law is assumed for subtraction. -/
theorem sameRightFlank {α β γ : Type} (samples : Nat → α) (subtract : α → α → β)
    (atOrigin : β → Nat → γ) (f w i : Nat) (width : f ≤ w) :
    let e := i + f + w
    let j := e - 2 * f
    atOrigin (subtract (samples (2 * f + j + f)) (samples (2 * f + j))) (2 * f + j - 1) =
      atOrigin (subtract (samples (e + f)) (samples e)) (e - 1) := by
  dsimp only
  have h : 2 * f + (i + f + w - 2 * f) = i + f + w := by omega
  rw [h]

#print axioms sameCandidates
#print axioms sameRightFlank
end Regimex.PauseScan
