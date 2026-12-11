import Lean

/- The line-fit search in segmentation._pieces. Costs are in common rational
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

-- A line spanning the cut is an admissible line on each side separately.
theorem separateFits {Line : Type} (left right : Line → Int)
    (bestLeft bestRight whole : Line)
    (optimalLeft : ∀ l, left bestLeft ≤ left l)
    (optimalRight : ∀ l, right bestRight ≤ right l) :
    left bestLeft + right bestRight ≤ left whole + right whole := by
  exact Int.add_le_add (optimalLeft whole) (optimalRight whole)

-- A new cut must meet both constraints before it can replace an old start.
-- With all prices covered, both remain true as the endpoint advances.
theorem permanentCut (cut first later width m nFirst nLater : Nat)
    (eligible : cut + width ≤ first ∧ m ≤ nFirst)
    (time : first ≤ later) (observations : nFirst ≤ nLater) :
    cut + width ≤ later ∧ m ≤ nLater := by omega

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

end Regimex.AnnotationPruning
