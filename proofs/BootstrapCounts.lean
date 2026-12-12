import Lean

/- Exact shortcuts in evaluation._resampled_counts and _bootstrap. Counts and
   sampling multiplicities are nonnegative integers. The floating kernel uses
   binary64, where every integer through 2^53 is exactly representable. -/
namespace Regimex.BootstrapCounts

-- Leaves are products of a draw multiplicity and one experiment count.
-- A matrix kernel can group those products in any reduction order.
inductive Dot where
  | term (weight count : Nat)
  | add (left right : Dot)

def weight : Dot → Nat
  | .term n _ => n
  | .add a b => weight a + weight b

def value : Dot → Nat
  | .term n x => n * x
  | .add a b => value a + value b

def countsAtMost (bound : Nat) : Dot → Prop
  | .term _ x => x ≤ bound
  | .add a b => countsAtMost bound a ∧ countsAtMost bound b

def everyOperationFits (limit : Nat) : Dot → Prop
  | .term n x => n * x ≤ limit
  | .add a b => value a + value b ≤ limit ∧ everyOperationFits limit a ∧ everyOperationFits limit b

private theorem dotBound (d : Dot) (bound : Nat) (h : countsAtMost bound d) :
    value d ≤ weight d * bound := by
  induction d with
  | term n x => exact Nat.mul_le_mul_left n h
  | add a b ia ib =>
    simp only [weight, value, Nat.add_mul]
    exact Nat.add_le_add (ia h.1) (ib h.2)

private theorem operationsFit (d : Dot) (limit : Nat) (h : value d ≤ limit) :
    everyOperationFits limit d := by
  induction d with
  | term n x => exact h
  | add a b ia ib =>
    change value a + value b ≤ limit at h
    exact ⟨h, ia (by omega), ib (by omega)⟩

theorem pooledCountsFit (d : Dot) (largest : Nat) (h : countsAtMost largest d)
    (safe : weight d * largest ≤ 2^53) : everyOperationFits (2^53) d :=
  operationsFit d _ (Nat.le_trans (dotBound d largest h) safe)

def evaluate (encode : Nat → α) (mul add : α → α → α) : Dot → α
  | .term n x => mul (encode n) (encode x)
  | .add a b => add (evaluate encode mul add a) (evaluate encode mul add b)

-- Given exact machine arithmetic in the contiguous integer range, the result
-- also equals the mathematical integer dot product, for any reduction tree.
theorem evaluationAgrees (encode : Nat → α) (mul add : α → α → α) (limit : Nat)
    (mulExact : ∀ a b, a ≤ limit → b ≤ limit → a * b ≤ limit →
      mul (encode a) (encode b) = encode (a * b))
    (addExact : ∀ a b, a + b ≤ limit → add (encode a) (encode b) = encode (a + b))
    (d : Dot) (weightsFit : weight d ≤ limit) (countsFit : countsAtMost limit d)
    (bounded : everyOperationFits limit d) : evaluate encode mul add d = encode (value d) := by
  induction d with
  | term n x => exact mulExact n x weightsFit countsFit bounded
  | add a b ia ib =>
    change weight a + weight b ≤ limit at weightsFit
    change add _ _ = encode (value a + value b)
    rw [ia (by omega) countsFit.1 bounded.2.1, ib (by omega) countsFit.2 bounded.2.2]
    exact addExact _ _ bounded.1

-- An entry may be repeated arbitrarily often in the list of sampled experiments.
def total (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + total f xs

theorem allZero (xs : List α) (f : α → Nat) :
    total f xs = 0 ↔ ∀ x ∈ xs, f x = 0 := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    simp only [total, List.mem_cons, forall_eq_or_imp]
    rw [← ih]
    omega

-- For each class, take d = 2*TP + FP + FN. A draw's supported classes
-- are the union of the class sets contributed by its sampled experiments.
theorem sampledSupport (xs : List α) (d : α → Nat) :
    total d xs ≠ 0 ↔ ∃ x ∈ xs, d x ≠ 0 := by
  simp [ne_eq, allZero]

-- Used separately for hits, point reference support and boundary denominators.
-- A uniformly present or absent quantity keeps that status in any nonempty draw.
theorem consistentSupport (x : α) (xs : List α) (f : α → Nat) (first : Nat)
    (same : ∀ a ∈ x :: xs, f a = 0 ↔ first = 0) :
    total f (x :: xs) = 0 ↔ first = 0 := by
  rw [allZero]
  exact ⟨fun h => (same x (by simp)).mp (h x (by simp)), fun h a ha => (same a ha).mpr h⟩

private def missing (support : α → Nat) (xs : List α) : Nat :=
  if total support xs = 0 then 1 else 0

-- comparison._Confidence: all metrics use the same whole-experiment draws.
-- The metric with narrower support must be undefined at least as often.
theorem missingDraws (draws : List (List α)) (narrow broad : α → Nat)
    (subset : ∀ x, broad x = 0 → narrow x = 0) :
    total (missing broad) draws ≤ total (missing narrow) draws := by
  induction draws with
  | nil => simp [total]
  | cons xs rest ih =>
    apply Nat.add_le_add _ ih
    unfold missing
    by_cases h : total broad xs = 0
    · have hn := (allZero xs narrow).mpr (fun x hx => subset x ((allZero xs broad).mp h x hx))
      simp [h, hn]
    · simp [h]

-- score_contracts.check_bootstrap_f1: take n = 2*TP and d = 2*TP+FP+FN
-- separately per class. Swapping the two sides gives the lower bound.
-- An absent class contributes zero to the macro average.
theorem pooledRatioBound (xs : List α) (n d : α → Nat) (u v : Nat)
    (bound : ∀ x ∈ xs, n x * v ≤ d x * u) :
    total n xs * v ≤ total d xs * u := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    simp only [total, Nat.add_mul]
    exact Nat.add_le_add (bound x (by simp)) (ih (fun a ha => bound a (by simp [ha])))

theorem pooledRatio (xs : List α) (hits errors : α → Nat) (firstHits firstErrors : Nat)
    (same : ∀ x ∈ xs, hits x * firstErrors = errors x * firstHits) :
    total hits xs * firstErrors = total errors xs * firstHits := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    simp only [total, Nat.add_mul]
    rw [same x (by simp), ih (fun a ha => same a (by simp [ha]))]

-- Cross multiplication certifies the exact F1 ratio for directions with hits.
-- A direction without any hits contributes zero. The runtime first checks the
-- support statuses above so empty point or boundary evidence stays undefined.
theorem pooledF1 (xs : List α) (hits errors : α → Nat) (h e : Nat)
    (same : ∀ x ∈ xs, hits x * e = errors x * h) :
    2 * total hits xs * (2 * h + e) = 2 * h * (2 * total hits xs + total errors xs) := by
  simp only [Nat.mul_add]
  rw [Nat.mul_comm (2 * total hits xs) (2 * h)]
  rw [Nat.mul_assoc 2 (total hits xs) e, pooledRatio xs hits errors h e same,
      Nat.mul_comm (total errors xs) h, Nat.mul_assoc 2 h (total errors xs)]

end Regimex.BootstrapCounts
