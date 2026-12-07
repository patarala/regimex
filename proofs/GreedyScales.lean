import Lean

/- regimex.backends.adaptive_forest._greedy_partitions chooses the same local
   cut for every penalty: the earliest minimum of the two residuals. The
   gains below are the comparison results supplied by that numerical fit.
   The proof treats the cut and gain as opaque and verifies the tree traversal. -/
namespace Regimex.GreedyScales

inductive Tree (Gain : Type) where
  | leaf
  | split (step : Nat) (gain : Gain) (left right : Tree Gain)

/-- Ordered cuts found by traversing the tree for a single penalty. -/
def separate (passes : Gain → Bool) : Tree Gain → List Nat
  | .leaf => []
  | .split step gain left right =>
    if passes gain then separate passes left ++ [step] ++ separate passes right else []

/-- Read one scale from a shared traversal. Only a prefix of the ordered
    penalties reaches each node. A strict comparison excludes ties. -/
def sharedAt (below : Gain → Nat) (scale active : Nat) : Tree Gain → List Nat
  | .leaf => []
  | .split step gain left right =>
    let count := min active (below gain)
    if scale < count then
      sharedAt below scale count left ++ [step] ++ sharedAt below scale count right
    else []

-- bisect_left reports the number of sorted penalties strictly below the gain.
-- Its search restricted to the active prefix returns min active (below gain).
theorem sameCuts (below : Gain → Nat) (passes : Gain → Bool) (scale : Nat)
    (rank : ∀ gain, passes gain = true ↔ scale < below gain) (tree : Tree Gain) :
    ∀ active, sharedAt below scale active tree =
      (if scale < active then separate passes tree else []) := by
  induction tree with
  | leaf => intro active; simp [sharedAt, separate]
  | split step gain left right leftIH rightIH =>
    intro active
    by_cases enabled : scale < active
    · by_cases accepts : scale < below gain
      · have child : scale < min active (below gain) := by omega
        simp [sharedAt, separate, enabled, child, (rank gain).mpr accepts, leftIH, rightIH]
      · have child : ¬scale < min active (below gain) := by omega
        have rejected : passes gain = false := by
          cases h : passes gain with
          | false => rfl
          | true => exact False.elim (accepts ((rank gain).mp h))
        simp [sharedAt, separate, enabled, child, rejected]
    · have child : ¬scale < min active (below gain) := by omega
      simp [sharedAt, enabled, child]

end Regimex.GreedyScales
