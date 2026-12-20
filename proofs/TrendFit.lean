import Lean

/- The refit in trend_fit.py removes an independent intercept on each
   price level. Use common integer units for time and log price and clear
   the mean's denominator. These identities concern the fit after the cuts
   have been chosen. They do not model threshold selection or floating log. -/
namespace Regimex.TrendFit

private def total : List Int → Int
  | [] => 0
  | x :: xs => x + total xs

-- A common vertical translation cancels even with irregular sampling.
private theorem affineSum (b c : Int) (xs : List Int) :
    total (xs.map (fun x => b * x + c)) =
      b * total xs + (xs.length : Int) * c := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    have size : ((x :: xs).length : Int) = (xs.length : Int) + 1 := by simp
    simp only [List.map, total, ih, size, Int.mul_add, Int.add_mul, Int.one_mul]
    omega

private def centered (xs : List Int) (x : Int) : Int :=
  (xs.length : Int) * x - total xs

theorem centeredTrend (xs : List Int) (x b c : Int) :
    centered (xs.map (fun t => b * t + c)) (b * x + c) = b * centered xs x := by
  simp only [centered, List.length_map, affineSum, Int.mul_add, Int.add_mul, Int.mul_sub,
    Int.mul_left_comm, Int.mul_assoc, Int.mul_comm]
  omega

theorem noSingletonSignal (t : Int) : centered [t] t = 0 := by
  simp [centered, total]

-- One slope explains all levels. Each sample has its own level and thus
-- its own mean. The weight can clear the different level denominators.
structure Sample where
  level : List Int
  time : Int
  offset : Int
  weight : Int

private def moment (price : Sample → Int) : List Sample → Int
  | [] => 0
  | p :: ps => p.weight * centered p.level p.time * price p + moment price ps

private def centeredPrice (b : Int) (p : Sample) : Int :=
  centered (p.level.map (fun t => b * t + p.offset)) (b * p.time + p.offset)

-- The normal equation has zero residual at the shared slope, irrespective
-- of the offsets. At least one nonconstant time level is needed to divide.
theorem commonSlope (b : Int) (samples : List Sample) :
    moment (centeredPrice b) samples =
      b * moment (fun p => centered p.level p.time) samples := by
  induction samples with
  | nil => simp [moment]
  | cons p ps ih =>
    simp only [moment, ih, centeredPrice, centeredTrend, Int.mul_add,
      Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]

end Regimex.TrendFit
