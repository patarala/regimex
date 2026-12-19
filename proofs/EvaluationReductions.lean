import Lean

/- Exact identities used in boundary_statistics.py, evaluation.py, interval_agreement.py,
   interval_errors.py and paired_scores.py. Grids have integer endpoints and disjoint, positive-width
   spans. The numerical tests separately exercise binary64 rounding and NaNs. -/
namespace Regimex.EvaluationReductions

section DenseGrid
def width : List (Nat × α) → Nat
  | [] => 0
  | (n, _) :: rest => n + width rest

def expand : List (Nat × α) → List α
  | [] => []
  | (n, x) :: rest => List.replicate n x ++ expand rest

def paint (initial : List α) : List (Nat × α) → List α
  | [] => initial
  | (n, x) :: rest => List.replicate n x ++ paint (initial.drop n) rest

-- Once validation has established contiguous and complete coverage, filling
-- a dense-label buffer with a sentinel before writing the spans is redundant.
theorem coveredBuffer (spans : List (Nat × α)) (initial : List α)
    (complete : initial.length = width spans) : paint initial spans = expand spans := by
  induction spans generalizing initial with
  | nil => cases initial <;> simp_all [width, paint, expand]
  | cons h t ih =>
    rcases h with ⟨n, x⟩
    simp only [width] at complete
    simp [paint, expand, ih (initial.drop n) (by rw [List.length_drop, complete]; omega)]

-- _point_table shifts both class indices, including index -1, into one bin.
theorem jointBin (label predicted : Int) :
    (label + 1) * 4 + (predicted + 1) = label * 4 + predicted + 5 := by omega

-- A reduction over precisely three columns can be executed in the same order
-- independently on each column vector. The operator need not be associative.
theorem threeColumns (plus : α → α → α) (zero : α) (zeroAdd : ∀ x, plus zero x = x)
    (a b c : α) : [a,b,c].foldl plus zero = plus (plus a b) c := by simp [zeroAdd, List.foldl]

-- Min/max checks require both extrema to exist; runtime extrema propagate NaN.
theorem probabilityRange (lo hi : Int) (xs : List Int) (low : ∀ x ∈ xs, lo ≤ x)
    (high : ∀ x ∈ xs, x ≤ hi) (l : lo ∈ xs) (h : hi ∈ xs) (unit : Int) :
    (0 ≤ lo ∧ hi ≤ unit) ↔ ∀ x ∈ xs, 0 ≤ x ∧ x ≤ unit := by
  constructor
  · intro ⟨a,b⟩ x hx
    exact ⟨Int.le_trans a (low x hx), Int.le_trans (high x hx) b⟩
  · intro ok; exact ⟨(ok lo l).1, (ok hi h).2⟩

-- The pointwise leader in a three-direction row earns one count only when
-- both other directions are strictly smaller. Tied maxima earn zero counts.
def tops (a b c : Int) : Nat :=
  let m := max a (max b c)
  (if a = m then 1 else 0) + (if b = m then 1 else 0) + (if c = m then 1 else 0)

theorem uniqueLeader (a b c : Int) :
    (a = max a (max b c) ∧ tops a b c = 1) ↔ b < a ∧ c < a := by
  simp only [tops]; split <;> split <;> split <;> omega
-- Project an integer confusion matrix onto a direction: an observation
-- in its prediction column is either a hit or a false positive; all steps
-- in the reference row, including abstentions, are either hits or misses.
inductive CellKind | hit | falsePositive | falseNegative | irrelevant
  deriving DecidableEq

def mass (p : CellKind → Bool) : List (CellKind × Nat) → Nat
  | [] => 0
  | (x,n) :: xs => (if p x then n else 0) + mass p xs

-- The two sums in _point_direction_counts are the column of observed
-- predictions and the full reference row, respectively.
theorem pointProjection (xs : List (CellKind × Nat)) :
    let hits := mass (· == .hit) xs
    let fp := mass (· == .falsePositive) xs
    let fn := mass (· == .falseNegative) xs
    mass (fun x => x == .hit || x == .falsePositive) xs = hits + fp ∧
    mass (fun x => x == .hit || x == .falseNegative) xs = hits + fn := by
  induction xs with
  | nil => simp [mass]
  | cons pair xs ih =>
    obtain ⟨le,ri⟩ := ih
    rcases pair with ⟨kind,n⟩
    cases kind <;> simp [mass,le,ri] <;> omega
end DenseGrid

section RankLookup

-- For signed medians and absolute percentiles, boundary_statistics._rank_pair
-- searches exclusive cumulative counts using bisect_right. This works for
-- either ordering, including equal magnitudes of opposite signs.
private def stopsFrom (start : Nat) : List (Nat × α) → List Nat
  | [] => []
  | (n, _) :: rest => (start + n) :: stopsFrom (start + n) rest

private theorem getRepeated (value : α) (n i : Nat) (h : i < n) :
    (List.replicate n value).get? i = some value := by
  induction n generalizing i with
  | zero => omega
  | succ n ih =>
    cases i with
    | zero => rfl
    | succ i => exact ih i (by omega)

theorem rankLookup (runs : List (Nat × α)) (start rank : Nat) :
    (runs.map Prod.snd).get?
      (((stopsFrom start runs).takeWhile (fun x => decide (x ≤ start + rank))).length)
    = (expand runs).get? rank := by
  induction runs generalizing start rank with
  | nil => simp [stopsFrom, expand]
  | cons pair rest ih =>
    rcases pair with ⟨n, x⟩
    simp only [stopsFrom, List.map, List.takeWhile, expand]
    by_cases h : rank < n
    · have hskip : ¬ (start + n ≤ start + rank) := by omega
      rw [List.get?_append (by simpa using h)]
      simp [hskip, getRepeated x n rank h]
    · have hskip : start + n ≤ start + rank := by omega
      rw [List.get?_append_right (by rw [List.length_replicate]; omega)]
      simpa [hskip, show start + n + (rank - n) = start + rank by omega] using
        ih (start + n) (rank - n)

end RankLookup

section Overlap
def intersection (a b c d : Nat) := min b d - max a c

-- Every pair in two separated lists has zero intersection, and every span
-- outside a singleton's interior can be dropped from its maximum-IoU search.
theorem outside (a b c d : Nat) (disjoint : b ≤ c ∨ d ≤ a) : intersection a b c d = 0 := by
  unfold intersection; omega

theorem interior (a b c d : Nat) (ab : a < b) (cd : c < d) :
    0 < intersection a b c d ↔ a < d ∧ c < b := by unfold intersection; omega

-- On a positive-width grid the IoU threshold one can be checked by endpoints.
theorem unitRatio (a b c d : Nat) (ab : a < b) (cd : c < d) :
    intersection a b c d = (b-a) + (d-c) - intersection a b c d ↔ a = c ∧ b = d := by
  unfold intersection; omega

-- A strict fractional deficit on the supported grid is much larger
-- than the rounding interval adjacent to one in binary64.
theorem distinctBelowOne (overlap union : Nat) (smaller : overlap < union) (bounds : union ≤ 8192) :
    overlap * 2^53 ≤ union * (2^53-1) := by omega

-- comparison._IntervalAgreement: a positive pair's union lies inside one
-- instrument grid. Integer endpoints leave a finite gap below each cutoff.
theorem overlappingUnionBound (a b c d : Nat) (left : b ≤ 4096) (right : d ≤ 4096)
    (overlap : 0 < intersection a b c d) :
    (b-a) + (d-c) - intersection a b c d ≤ 4096 := by
  unfold intersection at *
  omega

theorem missedCutoffs (overlap union : Nat) (bounded : union ≤ 4096) :
    (2 * overlap < union → 8192 * overlap ≤ 4095 * union) ∧
    (4 * overlap < 3 * union → 16384 * overlap ≤ 12287 * union) := by omega

-- A span in a 3/4 match has no other 1/2 partner. Its intersections
-- with two different spans of the opposite grid are disjoint.
theorem uniqueStrictPartner (width hit other union otherUnion : Nat)
    (positive : 0 < width) (disjoint : hit + other ≤ width)
    (left : width ≤ union) (right : width ≤ otherUnion)
    (strict : 3 * union ≤ 4 * hit) : 2 * other < otherUnion := by omega

-- The matching with maximum IoU sum need not maximize the 1/2 match count.
-- Replacing its three nested counts by their separate upper bounds can
-- only raise the credit bound, expressed here in units of 1/16384.
theorem largerOverlapBound (s m n strict matched pairs : Nat)
    (sm : s ≤ m) (mn : m ≤ n) (tight : s ≤ strict) (primary : m ≤ matched)
    (capacity : n ≤ pairs) (nested : strict ≤ matched) (possible : matched ≤ pairs) :
    16384*s + 12287*(m-s) + 8190*(n-m) ≤
      16384*strict + 12287*(matched-strict) + 8190*(pairs-matched) := by omega

-- Aligned grids have an identity overlap matrix regardless of the labels.
theorem diagonal (a b : Nat) : intersection a b a b = b-a := by simp [intersection]

def maximum : List Nat → Nat
  | [] => 0
  | n :: ns => max n (maximum ns)

theorem zeroPrefix (zeros rest : List Nat) (h : ∀ x ∈ zeros, x = 0) :
    maximum (zeros ++ rest) = maximum rest := by
  induction zeros with
  | nil => rfl
  | cons x xs ih =>
    simp [maximum, h x (by simp), ih (fun n hn => h n (by simp [hn]))]

theorem zeroSuffix (inside : List Nat) (zeros : List Nat) (h : ∀ x ∈ zeros, x = 0) :
    maximum (inside ++ zeros) = maximum inside := by
  induction inside with
  | nil => simpa [maximum] using zeroPrefix zeros [] h
  | cons x xs ih => simp [maximum, ih]

-- The empty sideways reference list contributes no per-reference records.
theorem noSideways (p : α → Bool) (xs : List α) (none : ∀ x ∈ xs, ¬p x = true)
    (describe : α → β) : (xs.filter p).map describe = [] := by
  rw [List.filter_eq_nil.mpr none]; rfl

-- Status and direction project to a disjoint vocabulary for comparison reports.
inductive Label (D G : Type)
  | observed (name : D)
  | gap (reason : G)
  deriving DecidableEq

def project (direction : D → S) (status : G → S) : Label D G → S
  | .observed d => direction d
  | .gap g => status g

theorem projectedState (x y : Label D G) (direction : D → S) (status : G → S)
    (injD : ∀ a b, direction a = direction b → a = b)
    (injG : ∀ a b, status a = status b → a = b) (separate : ∀ d g, direction d ≠ status g) :
    project direction status x = project direction status y ↔ x = y := by
  constructor
  · intro h
    cases x with
    | observed a =>
      cases y with
      | observed b => exact congrArg Label.observed (injD a b h)
      | gap b => exact False.elim (separate a b h)
    | gap a =>
      cases y with
      | observed b => exact False.elim (separate b a h.symm)
      | gap b => exact congrArg Label.gap (injG a b h)
  · rintro rfl; rfl
end Overlap

section Quantiles
-- All values lie between observed extrema. If the extrema agree, every
-- order statistic, including both endpoints of interpolation, is that value.
theorem equalExtrema (lo hi : Int) (xs : List Int) (bounds : ∀ x ∈ xs, lo ≤ x ∧ x ≤ hi)
    (same : lo = hi) : ∀ x ∈ xs, x = lo := by
  intro x hx; have := bounds x hx; omega

def total : List Int → Int
  | [] => 0
  | x :: xs => x + total xs

theorem constantSum (xs : List Int) (v : Int) (h : ∀ x ∈ xs, x = v) :
    total xs = (xs.length : Int) * v := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    simp [total, h x (by simp), ih (fun i hi => h i (by simp [hi])), Int.add_mul, Int.add_comm]

-- A zero span in the quantile interpolator makes its numerator independent of q.
theorem constantQuantile (v q den : Int) : den * v + q * (v-v) = den * v := by simp

-- Only two of early/on-time/late require counting; these bins partition all lags.
def countWhere (p : Int → Bool) : List Int → Nat
  | [] => 0
  | x :: xs => (if p x then 1 else 0) + countWhere p xs

theorem signTotal (xs : List Int) :
    countWhere (· < 0) xs + countWhere (· == 0) xs + countWhere (· > 0) xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [countWhere, List.length_cons, decide_eq_true_eq, beq_iff_eq]
    split <;> split <;> split <;> omega

-- Comparing a metric to itself gives zero on every draw where it has support.
-- A constant support flag across experiments remains constant in every nonempty draw.
theorem uniformSupport (x : Nat) (xs : List Nat) (v : Bool)
    (h : ∀ n ∈ x :: xs, decide (n > 0) = v) :
    decide ((x :: xs).foldr (· + ·) 0 > 0) = v := by
  have hx := h x (by simp)
  induction xs generalizing x with
  | nil => simpa using hx
  | cons y ys ih =>
    have hy := ih y (fun n hn => h n (by simp [hn])) (h y (by simp))
    cases v <;> simp_all [List.foldr] <;> omega

-- The bootstrap matrix has one score per experiment-draw and metric. Selecting
-- a column after concatenating batches yields its original quantile population.
theorem columnPopulation (metric : α → β) (batches : List (List α)) :
    batches.join.map metric = (batches.map (List.map metric)).join := by
  induction batches with
  | nil => rfl
  | cons b bs ih => simp [List.join, ih, List.map_append]
end Quantiles

end Regimex.EvaluationReductions
