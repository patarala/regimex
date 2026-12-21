import Lean

/- The line-fit search in trend_partition.partition_trend. Costs are in common rational
   units, including the rounded prefix costs actually stored by the decoder.
   The proof takes bounds on the floating operations as hypotheses.

   For a block of N ≤ 4096 steps let Y bound the absolute centered log price,
   m be the minimum eligible execution count, P the penalty and u = 2⁻⁵².
   The Python guard uses 2048 B, with B = u (N³ Y² / m + P).

   Error budget for the hypotheses below (not a formal model of NumPy):
   integer x, x² and their prefix sums are exact. For n ≥ m ≥ 2 distinct
   execution steps, centered XX ≥ n(n²-1)/12 ≥ n³/16. Rounding sequential
   sums and differencing two prefixes perturbs Y, YY, XY sums by at most
   4uN²Y, 4uN²Y², 4uN³Y. After centering, conservative bounds on the three
   moments XX, XY, YY are 4unN², 16uN³Y, 32uN²Y². The optimal slope has
   magnitude ≤ 4Y/n by Cauchy-Schwarz, and ≤ 5Y/n with these perturbations.
   Bounding the quadratic YY - 2b XY + b² XX at both slopes leaves 512 B
   for a residual, including the final division, subtraction and clipping.
   A feasible prefix costs at most its unsplit fit, so 64 B covers the two
   additions in an option. No bound on accumulated path error is needed:
   both alternatives start at stored prefix costs. -/
namespace Regimex.AnnotationPruning

private theorem pathIncreases (add : Nat → Nat → Nat) (left : ∀ a b, a ≤ add a b)
    (penalty cost : Nat) (errors : List Nat) :
    cost ≤ errors.foldl (fun c e => add (add c e) penalty) cost := by
  induction errors generalizing cost with
  | nil => exact Nat.le_refl _
  | cons e es ih =>
    exact Nat.le_trans (left cost e) (Nat.le_trans (left _ _) (ih _))

-- A fit from the beginning with cost at most one penalty wins against any
-- nonempty list of extra cuts. Costs are nonnegative binary64 ranks. The
-- rounded addition of a nonnegative value cannot reduce either operand.
theorem directPrefix (add : Nat → Nat → Nat)
    (left : ∀ a b, a ≤ add a b) (right : ∀ a b, b ≤ add a b)
    (direct penalty first nextError : Nat) (rest : List Nat)
    (cheap : direct ≤ penalty) :
    direct ≤ rest.foldl (fun c e => add (add c e) penalty)
      (add (add first nextError) penalty) := by
  exact Nat.le_trans cheap (Nat.le_trans (right _ _) (pathIncreases add left penalty _ rest))

-- If the earliest legal split cannot precede this end, neither can a
-- later one. Only the direct line can reach this prefix.
theorem noInteriorCut (earliest limit : Nat)
    (short : limit ≤ earliest) : ¬∃ i : Nat, earliest ≤ i ∧ i < limit := by
  omega

-- Every interior end followed by at least one piece can serve as a last
-- cut with respect to the duration and observation bounds. Its suffix
-- extends its first such piece. Coverage is still tested separately.
theorem allInteriorEnds (finish next stop width needed : Nat)
    (count : Nat → Nat) (later : next ≤ stop) (monotone : count next ≤ count stop)
    (duration : finish + width ≤ next) (enough : count finish + needed ≤ count next) :
    finish + width ≤ stop ∧ count finish + needed ≤ count stop := by
  omega

-- Nonnegative scores are ordered by their binary64 ranks. Extension uses
-- rounded addition twice, so ordering alone suffices without reassociation.
-- The direct suffix wins an equal score because it has the earlier last cut.
theorem terminalSuffix (add : Nat → Nat → Nat)
    (monotone : ∀ a b c d, a ≤ c → b ≤ d → add a b ≤ add c d)
    (nondecreasing : ∀ a b, a ≤ add a b)
    (initial suffix penalty firstError lastError : Nat) (between : List Nat)
    (cheap : suffix ≤ penalty)
    : add (add initial suffix) penalty ≤
      add (add (between.foldl (fun c e => add (add c e) penalty)
        (add (add initial firstError) penalty)) lastError) penalty := by
  have first := monotone _ _ _ _ (nondecreasing initial firstError) cheap
  have middle := Nat.le_trans first (pathIncreases add nondecreasing penalty _ between)
  exact monotone _ _ _ _ (Nat.le_trans middle (nondecreasing _ lastError)) (Nat.le_refl _)

-- A line spanning the cut is an admissible line on each side separately.
theorem separateFits {Line : Type} (left right : Line → Int)
    (bestLeft bestRight whole : Line)
    (optimalLeft : ∀ l, left bestLeft ≤ left l)
    (optimalRight : ∀ l, right bestRight ≤ right l) :
    left bestLeft + right bestRight ≤ left whole + right whole := by
  exact Int.add_le_add (optimalLeft whole) (optimalRight whole)

-- Duration and observation count remain valid as the endpoint advances.
theorem permanentCut (cut first later width m nFirst nLater : Nat)
    (eligible : cut + width ≤ first ∧ m ≤ nFirst)
    (time : first ≤ later) (observations : nFirst ≤ nLater) :
    cut + width ≤ later ∧ m ≤ nLater := by omega

-- For each end, limits[end] is the exclusive bound on starts satisfying
-- duration and execution count. Passing the test on the largest price
-- balance below that bound lets partition_trend omit its separate coverage mask.
theorem redundantCoverage (balance : Nat → Int) (limit start finish : Nat)
    (largest : Int) (bound : ∀ s, s < limit → balance s ≤ largest)
    (admissible : start < limit) (check : largest ≤ balance finish) :
    balance start ≤ balance finish :=
  Int.le_trans (bound start admissible) check

-- With gaps, the right side must be valid at every later end. A suffix
-- minimum is a lower bound for all those balances. A masked left side
-- is always retained and cannot provide a pruning certificate.
theorem coveredReplacement (balance : Nat → Int) (old cut after later : Nat)
    (floor : Int) (suffix : ∀ t, after ≤ t → floor ≤ balance t)
    (ready : balance cut ≤ floor) (elapsed : after ≤ later)
    (score cutoff : Int)
    (discarded : ¬ (score ≤ cutoff ∨ balance old > balance cut)) :
    cutoff < score ∧ balance old ≤ balance cut ∧ balance cut ≤ balance later := by
  have h := suffix later elapsed
  omega

-- The start with prefix cost old loses to a cut with prefix cost chosen.
-- Strict separation keeps the earliest candidate on every rounded tie.
theorem dominatedStart (old chosen penalty left right whole budget : Int)
    (atCut threshold oldLater newLater : Int)
    (nonnegative : 0 ≤ budget)
    (fits : left + right ≤ whole)
    (option : atCut ≤ old + left + penalty + (512 + 64) * budget)
    (guard : chosen + penalty + (1900 - 64) * budget ≤ threshold)
    (discard : threshold < atCut)
    (oldBound : old + whole + penalty - (512 + 64) * budget ≤ oldLater)
    (newBound : newLater ≤ chosen + right + penalty + (512 + 64) * budget) :
    newLater < oldLater := by omega

-- A window uses at most 31 new steps. Local coordinates let the suffix use
-- the same moment budget N³Y²/m as the prefix containing m observations.
-- A suffix with fewer than two observations has zero residual.
theorem windowMomentBudget (size samples extra : Nat)
    (wide : 768 ≤ size) (count : samples ≤ size) (width : extra ≤ 31) :
    extra ^ 3 * samples ≤ size ^ 3 := by
  calc
    _ ≤ 31 ^ 3 * size := Nat.mul_le_mul (Nat.pow_le_pow_left width 3) count
    _ ≤ size ^ 2 * size := Nat.mul_le_mul_right size
      (Nat.le_trans (by decide : 31 ^ 3 ≤ 768 ^ 2) (Nat.pow_le_pow_left wide 2))
    _ = size ^ 3 := (Nat.pow_succ size 2).symm

-- At a later endpoint in the same window, extending the first winner gives
-- a feasible cost upper. The ceiling bounds upper minus the fitted suffix
-- over every such endpoint. Only strict losers can be omitted from that window.
theorem windowDominated (baseCost penalty left right whole budget : Int)
    (first later suffix upper ceiling threshold : Int)
    (nonnegative : 0 ≤ budget)
    (fits : left + right ≤ whole)
    (firstBound : first ≤ baseCost + left + penalty + (512 + 64) * budget)
    (laterBound : baseCost + whole + penalty - (512 + 64) * budget ≤ later)
    (suffixBound : suffix ≤ right + 512 * budget)
    (ceilingBound : upper - suffix ≤ ceiling + 64 * budget)
    (guard : ceiling + (1900 - 64) * budget ≤ threshold)
    (discard : threshold < first) :
    upper < later := by omega

end Regimex.AnnotationPruning
