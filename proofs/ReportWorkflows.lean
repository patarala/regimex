import Lean

namespace Regimex.ReportWorkflows

-- A span produces the same step labels whether its label is read once or
-- separately for every covered step.
theorem repeatedLabel (label : α) (steps : List Nat) :
    steps.map (fun _ => label) = List.replicate steps.length label := by
  induction steps with
  | nil => rfl
  | cons _ steps ih => simp [List.replicate, ih]

def occurrences [DecidableEq α] (label : α) : List α → Nat
  | [] => 0
  | x :: xs => (if x = label then 1 else 0) + occurrences label xs

private theorem appendCount [DecidableEq α] (q : α) (xs ys : List α) :
    occurrences q (xs ++ ys) = occurrences q xs + occurrences q ys := by
  induction xs with
  | nil => simp [occurrences]
  | cons _ xs ih => simp [occurrences, ih, Nat.add_assoc]

private theorem uniformCount [DecidableEq α] (q k : α) (n : Nat) :
    occurrences q (List.replicate n k) = (if k = q then n else 0) := by
  induction n with
  | zero => simp [occurrences]
  | succ n ih =>
    rw [List.replicate, occurrences, ih]
    split <;> simp_all <;> omega

theorem weightedLabels [DecidableEq α] (q : α) (runs : List (α × Nat)) :
    occurrences q (runs.bind (fun r => List.replicate r.2 r.1)) =
      runs.foldr (fun r total => (if r.1 = q then r.2 else 0) + total) 0 := by
  induction runs with
  | nil => rfl
  | cons r rs ih =>
    change occurrences q (List.replicate r.2 r.1 ++ _) = _ + _
    rw [appendCount, uniformCount]
    exact congrArg (fun x => (if r.1 = q then r.2 else 0) + x) ih

-- Omitting recorded fields from missing-value increments leaves the same count.
theorem missingOnly (n : Nat) (xs : List (Option α)) :
    xs.foldl (fun c x => if x.isNone then c+1 else c) n =
      xs.foldl (fun c x => c + (if x.isNone then 1 else 0)) n := by
  induction xs generalizing n with
  | nil => rfl
  | cons x xs ih => cases x <;> simp [List.foldl, ih]

-- Equality of sorted endpoints forces every finite observation between them
-- to be equal; the squared deviations are then all zero, at any sample size.
theorem zeroDispersion (values : List Int) (lo hi : Int) (same : hi = lo)
    (bounds : ∀ x ∈ values, lo ≤ x ∧ x ≤ hi) :
    values.foldr (fun x total => (x-lo)*(x-lo) + total) 0 = 0 := by
  induction values with
  | nil => rfl
  | cons x xs ih =>
    have h := bounds x (by simp)
    have hx : x = lo := by omega
    have tail := ih (fun y hy => bounds y (by simp [hy]))
    simp [hx, tail]

-- Sorting snapshots cannot change the explicit identifier's membership.
inductive Reorder : List α → List α → Prop
  | nil : Reorder [] []
  | cons (x : α) {xs ys} : Reorder xs ys → Reorder (x::xs) (x::ys)
  | swap (x y : α) (xs : List α) : Reorder (x::y::xs) (y::x::xs)
  | trans {xs ys zs} : Reorder xs ys → Reorder ys zs → Reorder xs zs

theorem namedSample (xs ys : List α) (same : Reorder xs ys) (q : α) :
    q ∈ xs ↔ q ∈ ys := by
  induction same with
  | nil => rfl
  | cons x _ ih => simp [List.mem_cons, ih]
  | swap x y xs => simp only [List.mem_cons]; exact or_left_comm
  | trans _ _ left right => exact left.trans right

private theorem filterAppend (pred : α → Bool) (xs ys : List α) :
    (xs ++ ys).filter pred = xs.filter pred ++ ys.filter pred := by
  induction xs with
  | nil => rfl
  | cons x xs ih => cases h : pred x <;> simp [List.filter, h, ih]

-- Binary search on the stop and start columns supplies these two partitions.
-- Retaining original spans also preserves their unclipped boundaries and order.
theorem visibleWindow (visible : α → Bool) (before inside after : List α)
    (left : ∀ x ∈ before, visible x = false)
    (middle : ∀ x ∈ inside, visible x = true)
    (right : ∀ x ∈ after, visible x = false) :
    (before ++ inside ++ after).filter visible = inside := by
  have reject (xs : List α) (h : ∀ x ∈ xs, visible x = false) : xs.filter visible = [] := by
    induction xs with
    | nil => rfl
    | cons x xs ih => simp [List.filter, h x (by simp), ih (fun y hy => h y (by simp [hy]))]
  have keep (xs : List α) (h : ∀ x ∈ xs, visible x = true) : xs.filter visible = xs := by
    induction xs with
    | nil => rfl
    | cons x xs ih => simp [List.filter, h x (by simp), ih (fun y hy => h y (by simp [hy]))]
  rw [filterAppend, filterAppend, reject before left, keep inside middle, reject after right]
  simp

-- The half-integer center is strictly between consecutive native unit edges;
-- its doubled numerator is exactly representable throughout the admitted range.
theorem unitCenter (step count : Nat) (inside : step < count) (bounded : count ≤ 2^52) :
    2*step < step + (step+1) ∧ step + (step+1) < 2*(step+1) ∧
    step + (step+1) ≤ 2^53 := by omega

-- Numerator of the last bin's width in decimal integer coordinates.
theorem remainingWidth (origin finish width used : Int) :
    (finish - origin) - used * width = finish - (origin + used * width) := by omega

end Regimex.ReportWorkflows
