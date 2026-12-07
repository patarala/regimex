import Lean

/- Evaluation's ordered boundary alignment and the integer pooling used for
   paired confidence intervals in the ML-free comparison path. -/
namespace Regimex.EvaluationAlignment

section Matching
-- The tolerance matcher consumes both heads when they agree.
def pairCount (tol : Nat) : Nat → List Nat → List Nat → Nat
  | 0, _, _ => 0
  | _+1, [], _ => 0
  | _+1, _, [] => 0
  | f+1, a :: as, b :: bs =>
    if a + tol < b then pairCount tol f as (b :: bs)
    else if b + tol < a then pairCount tol f (a :: as) bs
    else 1 + pairCount tol f as bs

theorem identicalBoundaries (tol : Nat) (xs : List Nat) (f : Nat) (enough : xs.length ≤ f) :
    pairCount tol f xs xs = xs.length := by
  induction xs generalizing f with
  | nil => cases f <;> rfl
  | cons x xs ih =>
    cases f with
    | zero => simp at enough
    | succ f =>
      have ne : ¬ x + tol < x := by omega
      simp only [pairCount, ne, if_false, List.length_cons]
      rw [ih f (by simp_all)]; omega

theorem separatedBoundaries (tol f : Nat) (xs ys : List Nat)
    (sep : ∀ a ∈ xs, ∀ b ∈ ys, a + tol < b) : pairCount tol f xs ys = 0 := by
  induction f generalizing xs ys with
  | zero => rfl
  | succ f ih =>
    cases xs with
    | nil => cases ys <;> rfl
    | cons x xs =>
      cases ys with
      | nil => rfl
      | cons y ys =>
        simp only [pairCount, sep x (by simp) y (by simp), if_true]
        exact ih xs (y :: ys) (fun a ha => sep a (by simp [ha]))

-- In an ordered assignment, a chosen long-grid index j is preceded by one
-- entry for every earlier left-grid point, plus at most the available skips.
def selected : List Bool → Nat
  | [] => 0
  | b :: bs => (if b then 1 else 0) + selected bs

private theorem selectedBound (xs : List Bool) : selected xs ≤ xs.length := by
  induction xs with
  | nil => simp [selected]
  | cons b _ ih => cases b <;> simp [selected] <;> omega

theorem feasibleBand (pre suffix : List Bool) :
    let i := selected pre
    let j := pre.length
    let shortSize := selected pre + 1 + selected suffix
    let longSize := pre.length + 1 + suffix.length
    i ≤ j ∧ j ≤ i + (longSize-shortSize) := by
  have := selectedBound pre
  have := selectedBound suffix
  dsimp; omega

-- Bound the sum of any admissible competitors by the sum of their
-- individual minima. Equality forces all pairs to attain the same minima.
def totalCost : List Nat → Nat
  | [] => 0
  | a :: xs => a + totalCost xs

theorem sumOfMinima (pairs : List (Nat × Nat)) (ok : ∀ p ∈ pairs, p.1 ≤ p.2) :
    totalCost (pairs.map Prod.fst) ≤ totalCost (pairs.map Prod.snd) ∧
    (totalCost (pairs.map Prod.fst) = totalCost (pairs.map Prod.snd) →
      ∀ p ∈ pairs, p.1 = p.2) := by
  induction pairs with
  | nil => simp [totalCost]
  | cons x xs ih =>
    obtain ⟨le,tie⟩ := ih (fun p hp => ok p (by simp [hp]))
    have lx := ok x (by simp)
    simp only [List.map, totalCost, List.mem_cons]
    constructor
    · omega
    · intro eq p hp
      rcases hp with rfl | hp
      · omega
      · exact tie (by omega) p hp

-- With exactly one skip at position j, every pair before j uses the
-- undisplaced index and every pair after it uses the next index. Moving
-- the skip one place changes only the two possible costs in that row.
def singleSkipCost : Nat → List (Int × Int) → Int
  | _, [] => 0
  | 0, x :: xs => x.2 + singleSkipCost 0 xs
  | j+1, x :: xs => x.1 + singleSkipCost j xs

theorem moveSkip (pre : List (Int × Int)) (x : Int × Int) (tail : List (Int × Int)) :
    singleSkipCost (pre.length+1) (pre ++ x :: tail) -
      singleSkipCost pre.length (pre ++ x :: tail) = x.1 - x.2 := by
  induction pre with
  | nil => simp [singleSkipCost]; omega
  | cons head rest ih =>
    change (head.1 + singleSkipCost (rest.length+1) (rest ++ x :: tail)) -
      (head.1 + singleSkipCost rest.length (rest ++ x :: tail)) = _
    omega

-- Ties between two single-skip paths prefer the earlier skip: it puts
-- every intervening paired index one place later and no index earlier.
theorem skipTie (j k i : Nat) (early : j ≤ k) :
    (i + (if k ≤ i then 1 else 0)) ≤ (i + (if j ≤ i then 1 else 0)) := by
  split <;> split <;> omega
end Matching

section PairedCounts
def sumN : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumN xs

-- Each low lane and all higher lanes can be added in the same integer sum.
theorem packSum (base : Nat) (rows : List (Nat × Nat)) :
    sumN (rows.map (fun x => x.1 + base * x.2)) =
      sumN (rows.map Prod.fst) + base * sumN (rows.map Prod.snd) := by
  induction rows with
  | nil => simp [sumN]
  | cons x xs ih => simp only [List.map, sumN, ih, Nat.mul_add]; omega

theorem laneBound (xs : List Nat) (largest : Nat) (h : ∀ x ∈ xs, x ≤ largest) :
    sumN xs ≤ xs.length * largest := by
  induction xs with
  | nil => simp [sumN]
  | cons x xs ih =>
    have := ih (fun v hv => h v (by simp [hv]))
    have := h x (by simp)
    simp only [sumN, List.length_cons, Nat.succ_mul]; omega

theorem unpackSum (base : Nat) (rows : List (Nat × Nat)) (safe : sumN (rows.map Prod.fst) < base) :
    let packed := sumN (rows.map (fun x => x.1 + base * x.2))
    packed % base = sumN (rows.map Prod.fst) ∧ packed / base = sumN (rows.map Prod.snd) := by
  have positive : 0 < base := by omega
  simp [packSum, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt safe,
    Nat.add_mul_div_left _ _ positive, Nat.div_eq_of_lt safe]
end PairedCounts

section FixedDirection
-- If one partition is constant, a point confusion cell accumulates the
-- changing side's matching lengths. No paired typed transition is possible.
def steps (wanted : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | (n, k) :: xs => (if wanted = k then n else 0) + steps wanted xs

def cell (wantFixed wantOther fixed : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | (n, k) :: xs =>
    (if wantFixed = fixed ∧ wantOther = k then n else 0) + cell wantFixed wantOther fixed xs

theorem fixedCells (a b fixed : Nat) (runs : List (Nat × Nat)) :
    cell a b fixed runs = if a = fixed then steps b runs else 0 := by
  induction runs with
  | nil => simp [cell,steps]
  | cons x xs ih =>
    cases x with
    | mk n k => by_cases h : a = fixed <;> simp_all [cell,steps]

def typedTransition (left right : Nat) := left ≠ right ∧ 0 < left ∧ 0 < right
theorem noFixedTransition (fixed : Nat) : ¬ typedTransition fixed fixed := by simp [typedTransition]

end FixedDirection
end Regimex.EvaluationAlignment
