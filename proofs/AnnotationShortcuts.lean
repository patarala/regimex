import Lean

/- Segmentation costs and margins are expressed in common nonnegative dyadic
units. The runtime compares the same floating values and preserves its allowance
for roundoff. These lemmas establish the decision once the inequalities hold. -/
namespace Regimex.AnnotationShortcuts

-- The first line is already in the tie band of every attainable minimum.
theorem lineWithinTolerance (first best tolerance : Nat) (close : first ≤ tolerance) :
    first ≤ best + tolerance := by omega

-- A constant observation path has zero residual for its unsplit line.
-- None of the candidate cut sequences can improve a zero objective.
private def preferSplit (best : Nat × Option Nat) (candidate : Nat × Nat) : Nat × Option Nat :=
  if candidate.1 < best.1 then (candidate.1, some candidate.2) else best

theorem constantPartition (cuts : List (Nat × Nat)) :
    cuts.foldl preferSplit (0, none) = (0, none) := by
  induction cuts with
  | nil => rfl
  | cons c _ ih => simpa [List.foldl, preferSplit] using ih

-- The observation count is additive even when the price coverage supplied by
-- carried prices is higher. Every nontrivial partition has two disjoint sides.
theorem insufficientExecutions (n a b m : Nat) (small : n < 2 * m)
    (disjoint : a + b ≤ n) : ¬(m ≤ a ∧ m ≤ b) := by omega

-- On a completely observed grid the two independent prefix bounds collapse
-- to one length bound. Starts and stops here are offsets on the original grid.
theorem denseStart (start stop duration minimum : Int) :
    (start ≤ stop - duration ∧ minimum ≤ stop - start) ↔
      start < stop - max duration minimum + 1 := by omega

-- A reversal surviving the adaptive noise threshold also survives the fixed
-- floor. If none pass its first-stage geometry, the MAD cannot introduce one.
theorem noIsolatedPrint {α : Type} (rows : List α) (shape : α → Prop)
    (excursion : α → Nat) (floor adaptive : Nat) (le : floor ≤ adaptive)
    (none : ∀ i ∈ rows, ¬(shape i ∧ excursion i > 6 * floor)) :
    ∀ i ∈ rows, ¬(shape i ∧ excursion i > 6 * adaptive) := by
  intro i hi h
  exact none i hi ⟨h.1, by have := h.2; omega⟩

-- A scalar range check can use two reductions. NaNs propagate in NumPy's
-- extrema, so the Python gate rejects any NaN before applying this lemma.
theorem endpointValidation (values : List Int) (lo hi floor ceiling : Int)
    (covers : ∀ v ∈ values, lo ≤ v ∧ v ≤ hi) (loIn : lo ∈ values) (hiIn : hi ∈ values) :
    (∀ v ∈ values, floor ≤ v ∧ v ≤ ceiling) ↔ floor ≤ lo ∧ hi ≤ ceiling := by
  constructor
  · intro h; exact ⟨(h lo loIn).1, (h hi hiIn).2⟩
  · intro h v hv
    exact ⟨Int.le_trans h.1 (covers v hv).1, Int.le_trans (covers v hv).2 h.2⟩

-- For a homogeneous winner, each deviation incurs at least its positive row
-- margin. Nonnegative switch fees cannot make a differing path cheaper.
private def deviation (margin : Nat) : List Bool → Nat
  | [] => 0
  | same :: rest => (if same then 0 else margin) + deviation margin rest

theorem strictWinner (agrees : List Bool) (margin tolerance switchFees : Nat)
    (changed : false ∈ agrees) (strict : tolerance < margin) :
    tolerance < deviation margin agrees + switchFees := by
  induction agrees with
  | nil => simp at changed
  | cons a xs ih =>
    cases a with
    | false => simp [deviation]; omega
    | true =>
      simp at changed
      simpa [deviation] using ih changed

-- Filtering observed fields, counting active steps and preserving adjacency
-- can all be folded over the same original range without changing any fold.
theorem fusedStats {Row A B : Type} (one : A → Row → A) (two : B → Row → B)
    (rows : List Row) (a : A) (b : B) :
    rows.foldl (fun (acc : A × B) r => (one acc.1 r, two acc.2 r)) (a,b) =
      (rows.foldl one a, rows.foldl two b) := by
  induction rows generalizing a b with
  | nil => rfl
  | cons r _ ih => exact ih (one a r) (two b r)

-- A constant population has zero sum of squared deviations from its common
-- value, including constants with a nonzero return.
theorem constantDispersion (values : List Int) (v : Int) (same : ∀ t ∈ values, t = v) :
    (values.map (fun x => (x-v)*(x-v))).foldr Int.add 0 = 0 := by
  induction values with
  | nil => rfl
  | cons a xs ih =>
    have ha := same a (by simp)
    have h := ih (fun x hx => same x (by simp [hx]))
    simp [ha, h, List.foldr]

-- The later trading-pause rule overrides the missing-price rule at every step.
theorem fullPause (missing : List Bool) (idle : List Bool) (n : Nat)
    (allIdle : idle = List.replicate n true) (length : missing.length = n) :
    (List.zipWith (fun (m z : Bool) => if z then 2 else if m then 1 else 0) missing idle) =
      List.replicate n 2 := by
  subst idle
  subst n
  induction missing with
  | nil => rfl
  | cons m ms ih =>
    simp [List.length, List.replicate, List.zipWith, ih]

-- The exact equality gate precedes element-by-element comparisons with their
-- individual absolute tolerances. An equal value passes any nonnegative bound.
theorem identicalStatistics (stats : List Int) (almost : Int → Int → Bool)
    (refl : ∀ x, almost x x = true) :
    (List.zipWith almost stats stats).all id = true := by
  induction stats with
  | nil => rfl
  | cons x xs ih => simp [List.zipWith, List.all, refl, ih]

-- A price fraction of one admits exactly intervals containing no missing row.
-- Once a start precedes the final gap, the end just after that gap witnesses
-- the failure of permanent eligibility. Every later start has a complete suffix.
theorem completeSuffix (lastGap start stop : Nat) (afterGap : lastGap < stop) :
    (¬ (start ≤ lastGap ∧ lastGap < stop)) ↔ lastGap < start := by omega

-- Prices can be carried, so the count of steps not certified as inactive
-- is an upper bound on usable execution prices, even with missing prices.
theorem insufficientSlope (price knownActive missingActive minObs : Nat)
    (accounted : price + missingActive = knownActive)
    (short : knownActive < minObs) : price < minObs := by omega

-- Rechecking an already validated grid before applying a pure scan returns
-- the exact same result. Imported interval partitions still use the checked path.
theorem validatedScan {α β : Type} (grid : α) (valid : α → Bool) (scan : α → β)
    (already : valid grid = true) :
    (if valid grid then some (scan grid) else none) = some (scan grid) := by simp [already]

end Regimex.AnnotationShortcuts
