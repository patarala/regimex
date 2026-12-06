import Lean

/-!
In `regimex.evaluation._interval_diagnostics`, the overlap sweep counts exactly
the steps of every class pair, including unavailable steps. At a transition with
both adjacent steps available, the count of ended gaps identifies its block. The input spans are ordered, contiguous, half-open intervals.
-/

namespace IntervalCounts

-- Take one arbitrary cell of the (reference class, predicted class) table.
-- The other cells are covered by the same theorem.
abbrev Cell := Nat × Nat
abbrev Run := Nat × Cell

def denseCount (cell : Cell) : List Cell → Nat
  | [] => 0
  | x :: xs => (if x = cell then 1 else 0) + denseCount cell xs

def expandRuns : List Run → List Cell
  | [] => []
  | (n, x) :: rs => List.replicate n x ++ expandRuns rs

def countRuns (cell : Cell) : List Run → Nat
  | [] => 0
  | (n, x) :: rs => (if x = cell then n else 0) + countRuns cell rs

theorem countAppend (cell : Cell) (xs ys : List Cell) :
    denseCount cell (xs ++ ys) = denseCount cell xs + denseCount cell ys := by
  induction xs with
  | nil => simp [denseCount]
  | cons x xs ih => simp [denseCount, ih, Nat.add_assoc]

theorem countRepeat (cell x : Cell) (n : Nat) :
    denseCount cell (List.replicate n x) = if x = cell then n else 0 := by
  induction n with
  | zero => simp [denseCount, List.replicate]
  | succ n ih =>
    simp [List.replicate, denseCount, ih]
    split <;> omega

theorem tableAgreesWithExpansion (cell : Cell) (runs : List Run) :
    denseCount cell (expandRuns runs) = countRuns cell runs := by
  induction runs with
  | nil => rfl
  | cons head _ ih =>
    rcases head with ⟨len, key⟩
    simp [expandRuns, countRuns, countAppend, countRepeat, ih]

-- Lists of (length, class) represent consecutive spans on each grid, in order.
-- The two cursors advance by the shorter remaining span. Fuel bounds the number
-- of consumed endpoints and is unnecessary in the iterative Python implementation.
abbrev ClassRun := Nat × Nat

def expandClasses : List ClassRun → List Nat
  | [] => []
  | (n, x) :: rs => List.replicate n x ++ expandClasses rs

def intersectRuns : Nat → List ClassRun → List ClassRun → List Run
  | fuel + 1, (n, x) :: xs, (m, y) :: ys =>
    if n < m then (n, (x, y)) :: intersectRuns fuel xs ((m - n, y) :: ys)
    else if m < n then (m, (x, y)) :: intersectRuns fuel ((n - m, x) :: xs) ys
    else (n, (x, y)) :: intersectRuns fuel xs ys
  | _, _, _ => []

theorem replicateAdd (a b x : Nat) :
    List.replicate (a + b) x = List.replicate a x ++ List.replicate b x := by
  induction a with
  | zero => simp [List.replicate]
  | succ a ih => simp [Nat.succ_add, List.replicate, ih]

theorem zipPrefix (n x y : Nat) (xs ys : List Nat) :
    List.zip (List.replicate n x ++ xs) (List.replicate n y ++ ys) =
    List.replicate n (x, y) ++ List.zip xs ys := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change (x, y) :: List.zip (List.replicate n x ++ xs) (List.replicate n y ++ ys) =
      (x, y) :: (List.replicate n (x, y) ++ List.zip xs ys)
    rw [ih]

theorem sweepIsDenseZip (fuel : Nat) (rs ps : List ClassRun)
    (bound : rs.length + ps.length ≤ fuel) :
    expandRuns (intersectRuns fuel rs ps) = (expandClasses rs).zip (expandClasses ps) := by
  induction fuel generalizing rs ps with
  | zero =>
    cases rs <;> cases ps <;> simp_all [intersectRuns, expandRuns, expandClasses] <;> omega
  | succ fuel ih =>
    cases rs with
    | nil => simp [intersectRuns, expandRuns, expandClasses]
    | cons hd xs =>
      rcases hd with ⟨n, x⟩
      cases ps with
      | nil => simp [intersectRuns, expandRuns, expandClasses]
      | cons hd ys =>
        rcases hd with ⟨m, y⟩
        simp only [List.length_cons] at bound
        by_cases h : n < m
        · have splitLen : m = n + (m - n) := by omega
          simp only [intersectRuns, if_pos h, expandRuns, expandClasses]
          rw [ih xs ((m - n, y)::ys) (by simp; omega)]
          simp only [expandClasses]
          rw [show List.replicate m y = List.replicate n y ++ List.replicate (m - n) y by
            conv => lhs; rw [splitLen, replicateAdd]]
          rw [List.append_assoc, zipPrefix]
        · by_cases h' : m < n
          · have splitLen : n = m + (n - m) := by omega
            simp only [intersectRuns, if_neg h, if_pos h', expandRuns, expandClasses]
            rw [ih ((n - m, x)::xs) ys (by simp; omega)]
            simp only [expandClasses]
            rw [show List.replicate n x = List.replicate m x ++ List.replicate (n - m) x by
              conv => lhs; rw [splitLen, replicateAdd]]
            rw [List.append_assoc, zipPrefix]
          · have heq : m = n := by omega
            subst m
            simp only [intersectRuns, Nat.lt_irrefl, if_false, expandRuns, expandClasses]
            rw [ih xs ys (by omega), zipPrefix]

theorem sparsePointTableCorrect (cell : Cell) (rs ps : List ClassRun) :
    countRuns cell (intersectRuns (rs.length + ps.length) rs ps) =
      denseCount cell ((expandClasses rs).zip (expandClasses ps)) := by
  rw [← tableAgreesWithExpansion, sweepIsDenseZip _ _ _ (by omega)]

-- The cursor starts where the previous run ended and emits precisely the
-- intersection of the remaining spans. At least one of the two ends is consumed.
theorem nextRun (start leftStop rightStop t : Nat)
    (hl : start < leftStop) (hr : start < rightStop) :
    (start ≤ t ∧ t < min leftStop rightStop ↔
      (start ≤ t ∧ t < leftStop) ∧ (start ≤ t ∧ t < rightStop)) ∧
    start < min leftStop rightStop ∧
    (min leftStop rightStop = leftStop ∨ min leftStop rightStop = rightStop) := by
  omega

structure Gap where
  start : Nat
  stop : Nat
  valid : start < stop

def touches (gap : Gap) (step : Nat) : Prop := gap.start ≤ step ∧ step ≤ gap.stop

theorem gapTouchesBoundary (gap : Gap) (step : Nat) (hs : 0 < step) :
    touches gap step ↔
      (gap.start ≤ step - 1 ∧ step - 1 < gap.stop) ∨
      (gap.start ≤ step ∧ step < gap.stop) := by
  have := gap.valid
  unfold touches
  omega

-- The sweep increments this count whenever it leaves a gap in either input.
def endsThrough (step : Nat) : List Gap → Nat
  | [] => 0
  | g :: gs => (if g.stop ≤ step then 1 else 0) + endsThrough step gs

def endingsBetween (a b : Nat) : List Gap → Nat
  | [] => 0
  | g :: gs => (if a < g.stop ∧ g.stop ≤ b then 1 else 0) + endingsBetween a b gs

theorem countEndingsBetween (a b : Nat) (hab : a ≤ b) (gs : List Gap) :
    endsThrough b gs = endsThrough a gs + endingsBetween a b gs := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    simp only [endsThrough, endingsBetween]
    split <;> split <;> split <;> omega

theorem sameBlock (a b : Nat) (hab : a ≤ b) (gs : List Gap) :
    endsThrough a gs = endsThrough b gs ↔ endingsBetween a b gs = 0 := by
  have := countEndingsBetween a b hab gs
  omega

-- At eligible transitions the two adjacent steps in each input are classified.
-- Every intervening end then belongs to a gap strictly between those transitions.
theorem separatingGap (g : Gap) (a b : Nat) (ha : ¬ touches g a) (hb : ¬ touches g b) :
    (a < g.stop ∧ g.stop ≤ b) ↔ (a < g.start ∧ g.stop < b) := by
  have := g.valid
  unfold touches at ha hb
  omega

-- _bootstrap_scores uses a binary64 division for nonnegative confusion counts
-- only when both integer operands fit in its contiguous exact-integer range.
theorem f1OperandsFit (tp fp fn bound : Nat)
    (htp : tp ≤ bound / 4) (hfp : fp ≤ bound / 4) (hfn : fn ≤ bound / 4) :
    2 * tp ≤ bound ∧ 2 * tp + fp + fn ≤ bound := by omega

end IntervalCounts
