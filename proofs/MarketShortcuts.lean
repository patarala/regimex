import Lean

namespace Regimex.MarketShortcuts

-- The decimal threshold's numerator is positive for valid trend profiles.
-- With an unchanged positive reference, neither side of its band is reached.
theorem flatTrend (price scale threshold : Int) (p : 0 < price) (t : 0 < threshold) :
    ¬ ((price-price)*scale ≥ threshold*price ∨ (price-price)*scale ≤ -(threshold*price)) := by
  have bound := Int.mul_pos t p
  simp
  omega

-- Compare twice the exact remainder with its denominator to round to nearest
-- integer. On a midpoint, select the even tick as Fraction.__round__ does.
def roundedTick (whole rem den : Nat) : Nat :=
  if 2*rem > den ∨ (2*rem = den ∧ whole%2 = 1) then whole+1 else whole

theorem nearestEven (whole rem den : Nat) (proper : rem < den) :
    (rem < den-rem → roundedTick whole rem den = whole) ∧
    (den-rem < rem → roundedTick whole rem den = whole+1) ∧
    (rem = den-rem → (roundedTick whole rem den)%2 = 0) := by
  unfold roundedTick
  split <;> omega

-- Each active participant has a stream determined by seed and original owner
-- index. Filtering first retains the same initialized stream in the same order.
theorem streams (owners : List Nat) (active : Nat → Bool) (init : Nat → α) :
    (owners.map (fun i => (i, init i))).filter (fun pair => active pair.1) =
      (owners.filter active).map (fun i => (i,init i)) := by
  induction owners with
  | nil => rfl
  | cons i is ih =>
    cases h : active i <;> simp [List.map, List.filter, h, ih]

-- A first execution requires positive reserves on both sides. Before any
-- execution, reservations can move funds between free and reserved balances,
-- but cannot create funds for an entirely unfunded side.
theorem noFirstFill (buyerCash sellerLots bid quantity : Nat) (bp : 0 < bid)
    (qp : 0 < quantity) (empty : buyerCash = 0 ∨ sellerLots = 0) :
    ¬ (bid*quantity ≤ buyerCash ∧ quantity ≤ sellerLots) := by
  have pos := Nat.mul_pos bp qp
  omega

-- With no events every snapshot observes the opening state. Timestamping each
-- row separately retains the original grid and instrument order.
def idleRows (opening : List α) (step : Nat) : Nat → List (Nat × α)
  | 0 => []
  | n+1 => opening.map (fun x => (step,x)) ++ idleRows opening (step+1) n

private def stepNumbers (start : Nat) : Nat → List Nat
  | 0 => []
  | n+1 => start :: stepNumbers (start+1) n

theorem replayIdle (opening : List α) (steps start : Nat) :
    idleRows opening start steps =
    (stepNumbers start steps).bind (fun t => opening.map (fun x => (t,x))) := by
  induction steps generalizing start with
  | zero => rfl
  | succ n ih => simp [idleRows, stepNumbers, List.bind, ih]

-- The matching loop subtracts one positive quantity per fill. Whether the
-- final remainder rests or is cancelled, the incoming order's starting lots
-- minus that remainder equal the volume a journal would have recorded.
private def remaining (lots : Nat) : List Nat → Nat
  | [] => lots
  | filled :: rest => remaining (lots - filled) rest

private def volume : List Nat → Nat
  | [] => 0
  | fill :: rest => fill + volume rest

private theorem fillConservation (lots : Nat) (fills : List Nat) (available : volume fills ≤ lots) :
    remaining lots fills + volume fills = lots := by
  induction fills generalizing lots with
  | nil => simp [remaining, volume]
  | cons fill rest ih =>
    simp only [remaining, volume] at *
    have tail := ih (lots - fill) (by omega)
    omega

theorem aggregateVolume (lots : Nat) (fills : List Nat) (available : volume fills ≤ lots) :
    lots - remaining lots fills = volume fills := by
  have conserved := fillConservation lots fills available
  omega

end Regimex.MarketShortcuts
