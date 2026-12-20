import Lean

namespace Regimex.FiniteStatistics

-- A common power-of-two denominator leaves signed integer observations.
def total : List Int → Int
  | [] => 0
  | x :: xs => x + total xs

def squares : List Int → Int
  | [] => 0
  | x :: xs => x * x + squares xs

-- Increasing the binary scale only requires two shifts of the accumulators.
theorem rescale (factor : Int) (xs : List Int) :
    total (xs.map (factor * ·)) = factor * total xs ∧
    squares (xs.map (factor * ·)) = factor * factor * squares xs := by
  induction xs with
  | nil => simp [total, squares]
  | cons x xs ih =>
    simp only [List.map, total, squares, ih.1, ih.2, Int.mul_add, Int.mul_assoc,
      Int.mul_left_comm, Int.mul_comm, and_self]

-- Clear the mean's denominator before summing squared distances.
def distances (n sum : Int) : List Int → Int
  | [] => 0
  | x :: xs => (n * x - sum) * (n * x - sum) + distances n sum xs

theorem expandDistances (n sum : Int) (xs : List Int) :
    distances n sum xs = n * n * squares xs - n * sum * total xs -
      n * sum * total xs + (xs.length : Int) * sum * sum := by
  induction xs with
  | nil => simp [distances, squares, total]
  | cons x xs ih =>
    have size : ((x :: xs).length : Int) = (xs.length : Int) + 1 := by simp
    simp only [distances, squares, total, ih, size, Int.mul_sub,
      Int.sub_mul, Int.mul_add, Int.add_mul, Int.one_mul,
      Int.mul_one, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
    omega

-- Dividing both sides by n^3 gives the population variance identity.
theorem varianceNumerator (xs : List Int) :
    let n : Int := xs.length
    distances n (total xs) xs = n * (n * squares xs - total xs * total xs) := by
  dsimp only
  rw [expandDistances]
  simp only [Int.mul_sub, Int.mul_assoc]
  omega

-- Given the integer square root of the scaled numerator, integer division
-- finds the adjacent grid points containing the exact standard deviation.
theorem adjacent (n root d : Nat) (positive : 0 < d) (lower : root * root ≤ n)
    (upper : n < (root + 1) * (root + 1)) :
    let lo := root / d
    lo * d * (lo * d) ≤ n ∧ n < (lo + 1) * d * ((lo + 1) * d) := by
  have l := Nat.div_mul_le_self root d
  have h : root < (root / d + 1) * d := by
    rw [← Nat.div_lt_iff_lt_mul positive]
    omega
  have hi : root + 1 ≤ (root / d + 1) * d := h
  exact ⟨Nat.le_trans (Nat.mul_le_mul l l) lower,
    Nat.lt_of_lt_of_le upper (Nat.mul_le_mul hi hi)⟩

def nearest (n d lo : Nat) : Nat :=
  let mid := ((2 * lo + 1) * d) ^ 2
  if mid < 4 * n ∨ (mid = 4 * n ∧ lo % 2 = 1) then lo + 1 else lo

-- For every alternative grid point the exact value is on the chosen
-- side of the midpoint. Squaring preserves order on the nonnegative grid.
theorem nearestGrid (n d lo : Nat)
    (lower : lo * d * (lo * d) ≤ n) (upper : n < (lo + 1) * d * ((lo + 1) * d)) :
    let q := nearest n d lo
    (∀ k, k < q → ((k + q) * d) ^ 2 ≤ 4 * n) ∧
    (∀ k, q < k → 4 * n ≤ ((q + k) * d) ^ 2) ∧
    (((2 * lo + 1) * d) ^ 2 = 4 * n → q % 2 = 0) := by
  have before : ((2 * lo) * d) ^ 2 ≤ 4 * n := by
    rw [Nat.mul_assoc, Nat.mul_pow, Nat.pow_two (lo * d)]
    exact Nat.mul_le_mul_left 4 lower
  have after : 4 * n ≤ ((2 * (lo+1)) * d) ^ 2 := by
    rw [Nat.mul_assoc, Nat.mul_pow, Nat.pow_two ((lo+1) * d)]
    exact Nat.mul_le_mul_left 4 (Nat.le_of_lt upper)
  have mono : ∀ a b : Nat, a ≤ b → (a*d)^2 ≤ (b*d)^2 := by
    intro a b h
    exact Nat.pow_le_pow_left (Nat.mul_le_mul_right d h) 2
  dsimp only [nearest]
  split
  · refine ⟨?_, ?_, by omega⟩
    · intro k hk
      exact Nat.le_trans (mono _ (2*lo+1) (by omega)) (by omega)
    · intro k hk
      exact Nat.le_trans after (mono _ _ (by omega))
  · refine ⟨?_, ?_, by omega⟩
    · intro k hk
      exact Nat.le_trans (mono _ (2*lo) (by omega)) before
    · intro k hk
      exact Nat.le_trans (show 4*n ≤ ((2*lo+1)*d)^2 by omega) (mono _ _ (by omega))

end Regimex.FiniteStatistics
