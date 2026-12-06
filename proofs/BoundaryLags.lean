import Lean

/- evaluation._aligned_lags assigns distinct, ordered transition steps from the
longer grid to every step of the shorter grid. The DP chooses later pairs when
total distances tie. The shortcut below certifies that same choice. -/
namespace Regimex.BoundaryLags

def distance (step candidate : Nat) : Nat := step - candidate + (candidate - step)

def best (step chosen other : Nat) : Prop :=
  distance step chosen ≤ distance step other ∧
    (distance step chosen = distance step other → other ≤ chosen)

-- bisect_left brackets the query. Every allowed step lies on one side of
-- that bracket; at the two ends of the list only one neighbor exists.
theorem bracket (step left right other : Nat) (hl : left ≤ step) (hr : step ≤ right)
    (outside : other ≤ left ∨ right ≤ other) :
    best step (if step - left < right - step then left else right) other := by
  unfold best distance
  split <;> rcases outside with h | h <;> omega

theorem firstNeighbor (step first other : Nat) (hl : step ≤ first) (hr : first ≤ other) :
    best step first other := by unfold best distance; omega

theorem lastNeighbor (step last other : Nat) (hl : other ≤ last) (hr : last ≤ step) :
    best step last other := by unfold best distance; omega

def total (choice : Nat → Nat) : List Nat → Nat
  | [] => 0
  | step :: steps => distance step (choice step) + total choice steps

def increasing : List Nat → Prop
  | a :: b :: rest => a < b ∧ increasing (b :: rest)
  | _ => True

def assignment (steps candidates : List Nat) (choice : Nat → Nat) : Prop :=
  (∀ s ∈ steps, choice s ∈ candidates) ∧ increasing (steps.map choice)

-- If the sum reaches the lower bound then each pair does. On this tie the
-- nearest choice is at least as late at every coordinate as the alternative.
private theorem sumMinima (steps : List Nat) (nearest other : Nat → Nat)
    (localBest : ∀ s ∈ steps, best s (nearest s) (other s)) :
    total nearest steps ≤ total other steps ∧
      (total nearest steps = total other steps → ∀ s ∈ steps, other s ≤ nearest s) := by
  induction steps with
  | nil => simp [total]
  | cons s ss ih =>
    have head := localBest s (by simp)
    have tail := ih (fun i hi => localBest i (by simp [hi]))
    rcases head with ⟨leHead, tieHead⟩
    rcases tail with ⟨leTail, tieTail⟩
    simp only [total, List.mem_cons]
    constructor
    · omega
    · intro eq i hi
      rcases hi with rfl | hi
      · exact tieHead (by omega)
      · exact tieTail (by omega) i hi

theorem nearestAssignment (steps candidates : List Nat) (nearest : Nat → Nat)
    (inGrid : ∀ s ∈ steps, nearest s ∈ candidates)
    (ordered : increasing (steps.map nearest))
    (nearestIsBest : ∀ s ∈ steps, ∀ c ∈ candidates, best s (nearest s) c) :
    assignment steps candidates nearest ∧ ∀ other, assignment steps candidates other →
      total nearest steps ≤ total other steps ∧
        (total nearest steps = total other steps → ∀ s ∈ steps, other s ≤ nearest s) := by
  refine ⟨⟨inGrid, ordered⟩, ?_⟩
  intro other competitor
  exact sumMinima steps nearest other (fun s hs => nearestIsBest s hs _ (competitor.1 s hs))

end Regimex.BoundaryLags
