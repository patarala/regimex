import Lean

/- benchmarks.exposure_keys_overlap checks whether a final benchmark reuses a
   development exposure. Keys other than the two seed forms match only by identity. -/
namespace Regimex.ExposureOverlap

inductive Key where
  | exact (parts : List String)
  | unscoped (seed : String)
  | scoped (seed generator : String)
  deriving DecidableEq

def keyMatch : Key → Key → Prop
  | .unscoped s, .scoped t _ => s = t
  | .scoped s _, .unscoped t => s = t
  | a, b => a = b

def overlaps (xs ys : List Key) : Prop :=
  ∃ x ∈ xs, ∃ y ∈ ys, keyMatch x y

private theorem matchCases (x y : Key) :
    keyMatch x y ↔ x = y ∨
      (∃ s g, x = .scoped s g ∧ y = .unscoped s) ∨
      (∃ s g, y = .scoped s g ∧ x = .unscoped s) := by
  cases x <;> cases y <;> simp [keyMatch, eq_comm]

-- A scanned scoped key needs just one lookup in the opposite set.
def scopedHit (xs ys : List Key) : Prop :=
  ∃ s g, Key.scoped s g ∈ xs ∧ Key.unscoped s ∈ ys

def lookup (xs ys : List Key) : Prop :=
  (∃ x ∈ xs, x ∈ ys) ∨ scopedHit xs ys ∨
    ((∃ s, Key.unscoped s ∈ xs) ∧ scopedHit ys xs)

theorem lookup_correct (xs ys : List Key) : lookup xs ys ↔ overlaps xs ys := by
  constructor
  · intro h
    rcases h with ⟨x, hx, hy⟩ | ⟨s, g, hx, hy⟩ | ⟨_, s, g, hy, hx⟩
    · exact ⟨x, hx, x, hy, (matchCases x x).mpr (Or.inl rfl)⟩
    · exact ⟨_, hx, _, hy, rfl⟩
    · exact ⟨_, hx, _, hy, rfl⟩
  · rintro ⟨x, hx, y, hy, hm⟩
    rcases (matchCases x y).mp hm with rfl | ⟨s, g, rfl, rfl⟩ | ⟨s, g, rfl, rfl⟩
    · exact Or.inl ⟨x, hx, hy⟩
    · exact Or.inr (Or.inl ⟨s, g, hx, hy⟩)
    · exact Or.inr (Or.inr ⟨⟨s, hx⟩, s, g, hy, hx⟩)

-- Choosing the smaller side first preserves the same answer in either order.
theorem smallerSide (xs ys : List Key) :
    (if xs.length ≤ ys.length then lookup xs ys else lookup ys xs) ↔ overlaps xs ys := by
  split
  · exact lookup_correct xs ys
  · rw [lookup_correct]
    have symm : ∀ a b, overlaps a b → overlaps b a := by
      rintro a b ⟨x, hx, y, hy, h⟩
      refine ⟨y, hy, x, hx, ?_⟩
      cases x <;> cases y <;> exact Eq.symm h
    exact ⟨symm ys xs, symm xs ys⟩

-- With no unscoped candidate seed, these are all the keys the history
-- needs to answer. Count membership queries independently of hash collisions.
def probeKeys : Key → List Key
  | .scoped s g => [.scoped s g, .unscoped s]
  | k => [k]

def probePlan : List Key → List Key
  | [] => []
  | k :: ks => probeKeys k ++ probePlan ks

theorem probeBound (xs : List Key) : (probePlan xs).length ≤ 2 * xs.length := by
  induction xs with
  | nil => decide
  | cons k ks ih =>
    cases k <;> simp [probePlan, probeKeys] <;> omega

private theorem memPlan (q : Key) (xs : List Key) :
    q ∈ probePlan xs ↔ ∃ k ∈ xs, q ∈ probeKeys k := by
  induction xs with
  | nil => simp [probePlan]
  | cons k ks ih =>
    cases k <;> simp [probePlan, probeKeys, ih, or_assoc]

theorem probesSuffice (xs ys : List Key) (noBare : ∀ s, Key.unscoped s ∉ xs) :
    (∃ q ∈ probePlan xs, q ∈ ys) ↔ overlaps xs ys := by
  have hit (x y : Key) (hx : x ∈ xs) : y ∈ probeKeys x ↔ keyMatch x y := by
    cases x with
    | unscoped s => exact False.elim (noBare s hx)
    | exact p => cases y <;> simp [probeKeys, keyMatch, eq_comm]
    | «scoped» s g => cases y <;> simp [probeKeys, keyMatch, eq_comm]
  constructor
  · rintro ⟨q, hq, hy⟩
    obtain ⟨x, hx, h⟩ := (memPlan q xs).mp hq
    exact ⟨x, hx, q, hy, (hit x q hx).mp h⟩
  · rintro ⟨x, hx, q, hy, h⟩
    exact ⟨q, (memPlan q xs).mpr ⟨x, hx, (hit x q hx).mpr h⟩, hy⟩

end Regimex.ExposureOverlap
