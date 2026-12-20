import Lean

namespace Regimex.MarketShortcuts

-- The decimal threshold's numerator is positive for valid trend profiles.
-- With an unchanged positive reference, neither side of its band is reached.
theorem flatTrend (price scale threshold : Int) (p : 0 < price) (t : 0 < threshold) :
    ¬ ((price-price)*scale ≥ threshold*price ∨ (price-price)*scale ≤ -(threshold*price)) := by
  have bound := Int.mul_pos t p
  simp
  omega

-- Compare twice the exact remainder with its denominator to round to nearest
-- integer. On a midpoint, select the even tick as Fraction.__round__ does.
def roundedTick (whole rem den : Nat) : Nat :=
  if 2*rem > den ∨ (2*rem = den ∧ whole%2 = 1) then whole+1 else whole

theorem nearestEven (whole rem den : Nat) (proper : rem < den) :
    (rem < den-rem → roundedTick whole rem den = whole) ∧
    (den-rem < rem → roundedTick whole rem den = whole+1) ∧
    (rem = den-rem → (roundedTick whole rem den)%2 = 0) := by
  unfold roundedTick
  split <;> omega

-- Each active participant has a stream determined by seed and original owner
-- index. Filtering first retains the same initialized stream in the same order.
theorem streams (owners : List Nat) (active : Nat → Bool) (init : Nat → α) :
    (owners.map (fun i => (i, init i))).filter (fun pair => active pair.1) =
      (owners.filter active).map (fun i => (i,init i)) := by
  induction owners with
  | nil => rfl
  | cons i is ih =>
    cases h : active i <;> simp [List.map, List.filter, h, ih]

-- A first execution requires positive reserves on both sides. Before any
-- execution, reservations can move funds between free and reserved balances,
-- but cannot create funds for an entirely unfunded side.
theorem noFirstFill (buyerCash sellerLots bid quantity : Nat) (bp : 0 < bid)
    (qp : 0 < quantity) (empty : buyerCash = 0 ∨ sellerLots = 0) :
    ¬ (bid*quantity ≤ buyerCash ∧ quantity ≤ sellerLots) := by
  have pos := Nat.mul_pos bp qp
  omega

-- With no events every snapshot observes the opening state. Timestamping each
-- row separately retains the original grid and instrument order.
def idleRows (opening : List α) (step : Nat) : Nat → List (Nat × α)
  | 0 => []
  | n+1 => opening.map (fun x => (step,x)) ++ idleRows opening (step+1) n

private def stepNumbers (start : Nat) : Nat → List Nat
  | 0 => []
  | n+1 => start :: stepNumbers (start+1) n

theorem replayIdle (opening : List α) (steps start : Nat) :
    idleRows opening start steps =
    (stepNumbers start steps).bind (fun t => opening.map (fun x => (t,x))) := by
  induction steps generalizing start with
  | zero => rfl
  | succ n ih => simp [idleRows, stepNumbers, List.bind, ih]

-- The matching loop subtracts one positive quantity per fill. Whether the
-- final remainder rests or is cancelled, the incoming order's starting lots
-- minus that remainder equal the volume a journal would have recorded.
private def remaining (lots : Nat) : List Nat → Nat
  | [] => lots
  | filled :: rest => remaining (lots - filled) rest

private def volume : List Nat → Nat
  | [] => 0
  | fill :: rest => fill + volume rest

private theorem fillConservation (lots : Nat) (fills : List Nat) (available : volume fills ≤ lots) :
    remaining lots fills + volume fills = lots := by
  induction fills generalizing lots with
  | nil => simp [remaining, volume]
  | cons fill rest ih =>
    simp only [remaining, volume] at *
    have tail := ih (lots - fill) (by omega)
    omega

theorem aggregateVolume (lots : Nat) (fills : List Nat) (available : volume fills ≤ lots) :
    lots - remaining lots fills = volume fills := by
  have conserved := fillConservation lots fills available
  omega

-- A buyer spends the maker's price for each filled lot. For a seller the
-- debited asset is lots, so both the limit and execution unit cost are one.
private def payment : List (Nat × Nat) → Nat
  | [] => 0
  | (price, lots) :: rest => price * lots + payment rest

private def refund (limit : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | (price, lots) :: rest => (limit - price) * lots + refund limit rest

private theorem fillCost (limit : Nat) (fills : List (Nat × Nat))
    (eligible : ∀ f ∈ fills, f.1 ≤ limit) :
    payment fills + refund limit fills = limit * volume (fills.map Prod.snd) := by
  induction fills with
  | nil => simp [payment, refund, volume]
  | cons f rest ih =>
    rcases f with ⟨price, lots⟩
    have allowed : price ≤ limit := eligible (price, lots) (by simp)
    have paid := congrArg (· * lots) (Nat.add_sub_of_le allowed)
    simp only [Nat.add_mul] at paid
    have tail := ih (fun g hg => eligible g (List.mem_cons_of_mem _ hg))
    simp only [payment, refund, List.map, volume, Nat.mul_add]
    omega

-- A nonempty resting bid book has a positive lot at its best price.
-- Unfilled buy volume can also include cancelled orders, so it only
-- provides an upper bound on the cash held for these bids.
theorem bidReserveRange (best quantity unfilled : Nat) (tail : List (Nat × Nat))
    (active : 1 ≤ quantity)
    (priority : ∀ order ∈ tail, order.1 ≤ best)
    (submitted : quantity + volume (tail.map Prod.snd) ≤ unfilled) :
    best ≤ payment ((best, quantity) :: tail) ∧
      payment ((best, quantity) :: tail) ≤ best * unfilled := by
  have enough := Nat.mul_le_mul_left best active
  have total := Nat.mul_le_mul_left best submitted
  have bound := fillCost best tail priority
  simp only [payment, Nat.mul_one, Nat.mul_add] at *
  omega

-- A partial execution retires at least one of two live orders.
-- Self-match prevention retires the incoming remainder. Count each
-- admission before processing its fills, including an immediate match.
inductive MarketEvents : Nat → Nat → Nat → Prop
  | empty : MarketEvents 0 0 0
  | admit {accepted events live : Nat} :
      MarketEvents accepted events live →
      MarketEvents (accepted + 1) events (live + 1)
  | retire {accepted events live left : Nat} :
      MarketEvents accepted events live → 2 ≤ live → left < live →
      MarketEvents accepted (events + 1) left

theorem eventBudget (accepted events live : Nat)
    (history : MarketEvents accepted events live) :
    events + live ≤ accepted ∧ events ≤ accepted - 1 := by
  induction history with
  | empty => decide
  | admit _ ih => omega
  | retire _ _ _ ih => omega

-- Reserving just the remainder after fills yields the same free and held
-- balances as reserving all lots first and refunding each improvement.
-- Releasing that remainder on self-match leaves only actual payments.
theorem deferReservation (free held limit lots : Nat) (fills : List (Nat × Nat))
    (funded : limit * lots ≤ free) (eligible : ∀ f ∈ fills, f.1 ≤ limit)
    (available : volume (fills.map Prod.snd) ≤ lots) :
    let units := fills.map Prod.snd
    let rest := limit * remaining lots units
    payment fills + rest ≤ free ∧
      free - payment fills - rest = free - limit * lots + refund limit fills ∧
      held + rest = held + limit * lots - limit * volume units ∧
      free - payment fills = free - limit * lots + refund limit fills + rest := by
  have charged := fillCost limit fills eligible
  have conserved := congrArg (limit * ·) (fillConservation lots _ available)
  have nonneg := Nat.zero_le (limit * remaining lots (fills.map Prod.snd))
  simp only [Nat.mul_add] at conserved
  dsimp only
  omega

private def ceilDiv (n d : Nat) : Nat := (n + (d - 1)) / d

private theorem ceilLe (n d x : Nat) (hd : 0 < d) :
    ceilDiv n d ≤ x ↔ n ≤ x * d := by
  unfold ceilDiv
  rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hd, Nat.succ_mul]
  omega

private theorem ceilShift (n d k : Nat) (hd : 0 < d) :
    ceilDiv (n + d * k) d = ceilDiv n d + k := by
  unfold ceilDiv
  rw [Nat.add_right_comm n, Nat.add_mul_div_left _ _ hd]

-- For each output bin, the accepted input words form one half-open interval.
-- Its length is the same for every bin, even for spans that do not divide
-- the number of possible words. The upper endpoint is within the source range.
theorem equalBins (range span bin : Nat) (hr : 0 < range) (hs : 0 < span)
    (hb : bin < span) :
    ∃ start, start + range / span ≤ range ∧ ∀ word : Nat,
      (word * span / range = bin ∧ range % span ≤ word * span % range) ↔
      (start ≤ word ∧ word < start + range / span) := by
  let start := ceilDiv (range * bin + range % span) span
  have stop : start + range / span = ceilDiv (range * (bin + 1)) span := by
    dsimp only [start]
    rw [← ceilShift _ _ _ hs, Nat.add_assoc, Nat.mod_add_div, Nat.mul_succ]
  refine ⟨start, ?_, ?_⟩
  · rw [stop, ceilLe _ _ _ hs]
    exact Nat.mul_le_mul_left range hb
  · intro word
    rw [stop, ← Nat.not_le, ceilLe _ _ _ hs, ceilLe _ _ _ hs]
    constructor
    · rintro ⟨binEq, accepted⟩
      have decomposition := Nat.mod_add_div (word * span) range
      rw [binEq] at decomposition
      rw [Nat.mul_succ]
      have := Nat.mod_lt (word * span) hr
      omega
    · rintro ⟨lower, upper⟩
      have binEq : word * span / range = bin := by
        have a : ¬ word * span / range < bin := by
          rw [Nat.div_lt_iff_lt_mul hr, Nat.mul_comm bin]
          omega
        have b : word * span / range < bin + 1 := by
          rw [Nat.div_lt_iff_lt_mul hr, Nat.mul_comm (bin + 1)]
          omega
        omega
      have decomposition := Nat.mod_add_div (word * span) range
      rw [binEq] at decomposition
      exact ⟨binEq, by omega⟩

-- The two bit operations used on the product recover exactly its remainder
-- and quotient. The latter is a valid zero-based index into the lots interval.
theorem orderIndex (word span : Nat) (hw : word < 2 ^ 32) (hs : 0 < span) :
    ((word * span) &&& (2 ^ 32 - 1)) = word * span % 2 ^ 32 ∧
    ((word * span) >>> 32) = word * span / 2 ^ 32 ∧
    ((word * span) >>> 32) < span := by
  rw [Nat.and_pow_two_is_mod, Nat.shiftRight_eq_div_pow]
  refine ⟨rfl, rfl, ?_⟩
  rw [Nat.div_lt_iff_lt_mul (by decide : 0 < 2 ^ 32), Nat.mul_comm span]
  exact Nat.mul_lt_mul_of_pos_right hw hs

-- With two books the rejection threshold is zero. Only the high bit matters.
theorem twoBooks (word : Nat) (inRange : word < 2 ^ 32) :
    word * 2 / (2 ^ 32) = (word >>> 31) ∧ (word >>> 31) < 2 := by
  rw [Nat.shiftRight_eq_div_pow]
  change word < 4294967296 at inRange
  change word * 2 / 4294967296 = word / 2147483648 ∧ word / 2147483648 < 2
  omega

-- Priorities are prices on the ask side and negated prices on the bid side.
-- With no opposing orders the best resting quote cannot be filled or cancelled.
private def precedes (x y : Int × Nat) : Prop :=
  x.1 < y.1 ∨ (x.1 = y.1 ∧ x.2 ≤ y.2)

private def leads (best : Int × Nat) (orders : List (Int × Nat)) : Prop :=
  best ∈ orders ∧ ∀ x ∈ orders, precedes best x

theorem quoteOnly (best incoming : Int × Nat) (orders : List (Int × Nat))
    (current : leads best orders) (newer : best.2 < incoming.2) :
    leads (if incoming.1 < best.1 then incoming else best) (incoming :: orders) := by
  obtain ⟨resting, first⟩ := current
  constructor
  · split <;> simp [resting]
  · intro order member
    rcases List.mem_cons.mp member with rfl | prior
    · unfold precedes
      split <;> omega
    · have h := first order prior
      unfold precedes at *
      split <;> omega

-- For a buyer each debit is price times lots. For a seller the input contains
-- just the lot debits of a single instrument. Rejected orders leave no reserve.
private def openOrders (free : Nat) (book : List Nat) : List Nat → List Nat
  | [] => book
  | cost :: rest =>
    if cost ≤ free then openOrders (free - cost) (cost :: book) rest
    else openOrders free book rest

private def held : List Nat → Nat
  | [] => 0
  | cost :: rest => cost + held rest

private def reserve (free total : Nat) : List Nat → Nat
  | [] => total
  | cost :: rest =>
    if cost ≤ free then reserve (free - cost) (total + cost) rest
    else reserve free total rest

theorem oneSidedReserve (costs book : List Nat) (free : Nat) :
    reserve free (held book) costs = held (openOrders free book costs) := by
  induction costs generalizing free book with
  | nil => rfl
  | cons cost rest ih =>
    simp only [reserve, openOrders]
    split
    · rw [← ih, held, Nat.add_comm cost]
    · exact ih book free

-- Without trades the opening prices stay fixed. For an owner who always
-- submits, a lower bound above the free balance rules out every future fill.
theorem unaffordable (cash cheapest price minimum lots : Nat)
    (low : cheapest ≤ price) (small : minimum ≤ lots)
    (short : cash < cheapest * minimum) : cash < price * lots :=
  Nat.lt_of_lt_of_le short (Nat.mul_le_mul low small)

theorem rejectedSuffix (costs book : List Nat) (free : Nat)
    (short : ∀ cost ∈ costs, free < cost) :
    openOrders free book costs = book ∧ reserve free (held book) costs = held book := by
  induction costs with
  | nil => exact ⟨rfl, rfl⟩
  | cons cost rest ih =>
    have cannot : ¬ cost ≤ free := Nat.not_le.mpr (short cost (by simp))
    simp only [openOrders, reserve, if_neg cannot]
    exact ih fun c hc => short c (List.mem_cons_of_mem _ hc)

end Regimex.MarketShortcuts
