import Lean

/- Selection laws used when preparing model features and validating training data.
   Numerical kernels are opaque where Python intentionally retains their binary64
   operation order. Count and indexing theorems use natural numbers. -/
namespace Regimex.ModelPreparation

variable {α β γ ι ρ : Type}

private def total : List Nat → Nat
  | [] => 0
  | x :: xs => x + total xs

-- features.log_price_changes: when log1p wins at every position the other
-- two logarithms would be overwritten without contributing any output.
theorem allSmallLogChanges (xs : List α) (small : α → Bool) (stable fallback : α → β)
    (h : ∀ x ∈ xs, small x = true) :
    xs.map (fun x => if small x then stable x else fallback x) = xs.map stable := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp [h x (by simp), ih (fun a ha => h a (by simp [ha]))]

-- Computing a scalar feature from aligned field columns at a time gives
-- precisely the feature computed from each row. This includes missing fields.
theorem columnFeature (rows : List ρ) (buy : ρ → Option α) (sell : ρ → Option β)
    (feature : Option α → Option β → γ) :
    List.zipWith feature (rows.map buy) (rows.map sell) =
      rows.map (fun row => feature (buy row) (sell row)) := by
  induction rows with
  | nil => rfl
  | cons x xs ih => simp [List.zipWith, ih]

-- price_segments.profile_blocks: accumulating each column in time order
-- retains even a non-associative operation, such as rounded addition.
private def rowScan (op : α → α → α) (state : ι → α) : List (ι → α) → List (ι → α)
  | [] => []
  | r :: rs =>
    let next := fun j => op (state j) (r j)
    next :: rowScan op next rs

private def scan (op : α → α → α) (state : α) : List α → List α
  | [] => []
  | x :: xs => op state x :: scan op (op state x) xs

theorem scanColumn (op : α → α → α) (rows : List (ι → α)) (j : ι) :
    ∀ state, (rowScan op state rows).map (fun r => r j) =
      scan op (state j) (rows.map (fun r => r j)) := by
  induction rows with
  | nil => intro state; rfl
  | cons r rs ih => intro state; simp [rowScan, scan, ih]

-- With only one interior cut, its left and right neighbors have fixed indices.
-- Constructing the full two grids and selecting a row/column returns these costs.
theorem fixedNeighbors (positions : List Nat) (left right : Nat)
    (pairCost : Nat → Nat → α) (join : α → α → α) :
    List.zipWith join (positions.map (pairCost left)) (positions.map (fun p => pairCost p right)) =
      positions.map (fun p => join (pairCost left p) (pairCost p right)) := by
  induction positions with
  | nil => rfl
  | cons x xs ih => simp [List.zipWith, ih]

-- Refining each distinct grid is deterministic, including earliest-cut ties.
theorem reuseRefinement (refine : α → β) (previous next : α) (same : previous = next) :
    refine next = refine previous := congrArg refine same.symm

-- _measure: residuals are clipped at zero. No candidate can strictly improve
-- on a nonpositive acceptance threshold.
theorem noResidualImprovement (residual threshold : Int) (clipped : 0 ≤ residual)
    (bound : threshold ≤ 0) : ¬ residual < threshold := by omega

-- _block_evidence: any pair in a constant price block, at any original-step
-- distance, has a zero change. Lists shorter than three never have two pairs.
theorem flatLag (prices : Nat → Int) (level : Int) (constant : ∀ i, prices i = level)
    (i lag : Nat) : prices (i + lag) - prices i = 0 := by simp [constant]
theorem insufficientLagPairs (size lag : Nat) (short : size < 3) (forward : 1 ≤ lag) :
    size - lag < 2 := by omega

-- Dense repetition and a compressed label run select the same sample weight.
theorem repeatedWeight (w : α) (size i : Nat) (inside : i < size) :
    (List.replicate size w).get? i = some w := by
  induction size generalizing i with
  | zero => omega
  | succ n ih =>
    cases i with
    | zero => simp [List.replicate, List.get?]
    | succ k => simpa [List.replicate, List.get?] using ih k (by omega)

-- After validating the input, unavailable observations cannot supply a
-- single training row no matter how often the feature vector changes.
theorem missingTrainingRows (rows : List ρ) (label : ρ → Option α)
    (nonePresent : ∀ r ∈ rows, label r = none) : rows.filterMap label = [] := by
  induction rows with
  | nil => rfl
  | cons x xs ih =>
    simp [List.filterMap, nonePresent x (by simp), ih (fun r hr => nonePresent r (by simp [hr]))]

-- Counting a class directly in a contiguous slice equals subtracting the
-- counts of two prefixes. This remains true for absent classes.
private def hits (p : α → Bool) (rows : List α) : Nat := (rows.filter p).length

theorem sliceCount (p : α → Bool) (before window : List α) :
    hits p (before ++ window) - hits p before = hits p window := by
  induction before with
  | nil => simp [hits]
  | cons x xs ih =>
    cases h : p x <;> simpa [hits, List.filter, h] using ih

-- Repeating the first and last prefix rows implements clipped windows even
-- when the radius is larger than the input.
theorem paddedEndpoints (size padding radius i : Nat) (fits : radius ≤ padding) :
    min size ((i + (padding - radius)) - padding) = min size (i - radius) ∧
    min size ((i + (padding + radius + 1)) - padding) = min size (i + radius + 1) := by
  have a : i + (padding - radius) - padding = i - radius := by omega
  have b : i + (padding + radius + 1) - padding = i + radius + 1 := by omega
  exact ⟨congrArg (min size) a, congrArg (min size) b⟩

private theorem supportedLengths (lengths : List Nat) (minimum : Nat)
    (support : ∀ n ∈ lengths, minimum ≤ n) : lengths.length * minimum ≤ total lengths := by
  induction lengths with
  | nil => simp [total]
  | cons n ns ih =>
    have hn := support n (by simp)
    have ht := ih (fun k hk => support k (by simp [hk]))
    simp [total, Nat.succ_mul]
    omega

-- A forest with as many nodes as trees must consist entirely of singleton
-- trees. Offset validation requires each tree to contain at least one node.
theorem rootLeaves (lengths : List Nat) (pos : ∀ n ∈ lengths, 0 < n)
    (equal : total lengths = lengths.length) : ∀ n ∈ lengths, n = 1 := by
  induction lengths with
  | nil => simp [total]
  | cons n ns ih =>
    have tailPos := fun k (hk : k ∈ ns) => pos k (by simp [hk])
    have ht := supportedLengths ns 1 tailPos
    rw [Nat.mul_one] at ht
    have hn := pos n (by simp)
    simp [total] at equal
    have one : n = 1 := by omega
    have rest : total ns = ns.length := by omega
    intro k hk
    rcases List.mem_cons.mp hk with rfl | hk
    · exact one
    · exact ih tailPos rest k hk

-- UtilityForest.validate checks two children per branch and a unique parent
-- for each non-root node. In a split tree, leaf sizes partition calibration
-- instruments and the trainer enforces a minimum number of rows per leaf.
theorem calibrationPopulation (nodes branches minimum : Nat) (sizes : List Nat)
    (kinds : nodes = branches + sizes.length) (edges : nodes = 2 * branches + 1)
    (support : ∀ n ∈ sizes, minimum ≤ n) :
    (nodes + 1) / 2 * minimum ≤ total sizes := by
  have count : (nodes + 1) / 2 = sizes.length := by omega
  rw [count]
  exact supportedLengths sizes minimum support

-- An unsplit root may be smaller than the minimum leaf size. A split tree
-- must support every child, so a small population rules out all branches.
theorem smallRouterHasNoBranches (nodes branches minimum : Nat) (sizes : List Nat)
    (kinds : nodes = branches + sizes.length) (edges : nodes = 2 * branches + 1)
    (support : 0 < branches → ∀ n ∈ sizes, minimum ≤ n)
    (small : total sizes < 2 * minimum) : nodes = 1 ∧ branches = 0 := by
  by_cases split : 0 < branches
  · have limit := calibrationPopulation nodes branches minimum sizes kinds edges (support split)
    have bound := Nat.mul_le_mul_right minimum (show 2 ≤ (nodes + 1) / 2 by omega)
    omega
  · omega

-- Without bootstrap sampling all unsplit trees use the same ordered rows.
-- Leave the reduction opaque so no floating-point reassociation is assumed.
theorem sharedRootValues (trees : List α) (samples : α → List β) (rows : List β)
    (same : ∀ t ∈ trees, samples t = rows) (weightedMean : List β → γ) :
    trees.map (fun t => weightedMean (samples t)) =
      List.replicate trees.length (weightedMean rows) := by
  induction trees with
  | nil => rfl
  | cons tree rest ih =>
    have tail := ih (fun t ht => same t (by simp [ht]))
    simp [same tree (by simp), tail, List.replicate]

-- Utility-forest targets all zero have zero weighted sum and zero squared
-- error in every child. No split strictly lowers squared error.
theorem zeroWeightedTargets (weights : List Nat) :
    total (weights.map (fun w => w * 0)) = 0 := by induction weights <;> simp_all [total]

-- Broadcasting each segment probability to its width is identical to
-- selecting it at all covered steps before appending the next segment.
theorem expandContiguous (p : α) (width : Nat) (tail : List α) :
    List.replicate width p ++ tail = Nat.rec tail (fun _ acc => p :: acc) width := by
  induction width with
  | zero => rfl
  | succ n ih => simp [List.replicate, ih]

-- Epoch selection can retain only the earliest maximum of each seed. The
-- strict comparison keeps the left candidate on equal validation scores.
private def prefer (score : α → Nat) (l r : α) := if score r > score l then r else l

theorem groupMaximum (score : α → Nat) (a b c : α) :
    prefer score (prefer score a b) c = prefer score a (prefer score b c) := by
  unfold prefer
  by_cases ab : score b > score a <;> by_cases bc : score c > score b <;>
    by_cases ac : score c > score a <;> simp [ab, bc, ac] <;> omega

-- If fewer than twice the minimum known observations exist, no path can
-- contain even two admissible pieces.
theorem twoPieceSupport (total a b minimum : Nat) (disjoint : a + b ≤ total)
    (left : minimum ≤ a) (right : minimum ≤ b) : 2 * minimum ≤ total := by omega

-- The unsplit predecessor wins equal costs. Nonnegative residuals and an
-- extra piece fee thus bound each scale independently.
theorem settledScale (whole residual penalty : Nat) (certified : whole ≤ penalty) :
    whole + penalty ≤ residual + penalty + penalty := by omega

-- If fewer than half of the finite changes are nonzero and the total is
-- positive, both central order statistics fall strictly inside the zero run.
-- The same indices apply to absolute deviations once the median is zero.
theorem majorityMedian (negative zero positive : Nat) (majority : negative + positive < zero) :
    negative ≤ (negative + zero + positive - 1) / 2 ∧
    (negative + zero + positive) / 2 < negative + zero := by omega

-- A monotone widening preserves sorted order. Thus selecting the middle
-- positions in float32 before widening gives exactly the same two operands.
private def sorted (le : α → α → Prop) : List α → Prop
  | [] => True
  | x :: xs => (∀ y ∈ xs, le x y) ∧ sorted le xs

theorem widenRanks (le : α → α → Prop) (le' : β → β → Prop) (widen : α → β)
    (monotone : ∀ a b, le a b → le' (widen a) (widen b))
    (xs : List α) (ordered : sorted le xs) : sorted le' (xs.map widen) := by
  induction xs with
  | nil => trivial
  | cons x xs ih =>
    constructor
    · intro y hy
      obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hy
      exact monotone _ _ (ordered.1 _ hz)
    · exact ih ordered.2

-- If all inputs are observed, masked and unmasked time-ordered folds apply
-- precisely the same updates, even when the update includes rounded arithmetic.
private def maskedFold (known : α → Bool) (step : β → α → β) : β → List α → β
  | seed, [] => seed
  | seed, x :: xs => maskedFold known step (if known x then step seed x else seed) xs

theorem observedFold (known : α → Bool) (step : β → α → β) (xs : List α)
    (allKnown : ∀ x ∈ xs, known x = true) :
    ∀ seed, maskedFold known step seed xs = xs.foldl step seed := by
  induction xs with
  | nil => intro seed; rfl
  | cons x xs ih =>
    intro seed
    simp [maskedFold, allKnown x (by simp), ih (fun y hy => allKnown y (by simp [hy]))]

-- No observed prices means zero coverage and too few observations for
-- a fitted slope in every window, including windows clipped by the grid.
theorem missingContext (window : List α) :
    hits (fun _ => false) window = 0 ∧ hits (fun _ => false) window < 2 := by
  have zero : hits (fun _ => false) window = 0 := by
    induction window with
    | nil => rfl
    | cons x xs ih => simpa [hits] using ih
  omega

-- At step i the signed difference of cumulative starts and stops equals
-- the number of neighborhoods containing that step. This works for overlaps.
private def events (i : Nat) : List (Nat × Nat) → Int
  | [] => 0
  | (a,b) :: xs => (if a ≤ i then 1 else 0) - (if b ≤ i then 1 else 0) + events i xs

private def covering (i : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | (a,b) :: xs => (if a ≤ i ∧ i < b then 1 else 0) + covering i xs

theorem boundaryMembership (i : Nat) (windows : List (Nat × Nat))
    (ordered : ∀ w ∈ windows, w.1 ≤ w.2) : events i windows = (covering i windows : Int) := by
  induction windows with
  | nil => rfl
  | cons w ws ih =>
    obtain ⟨a,b⟩ := w
    have hab := ordered (a,b) (by simp)
    have rest := ih (fun w hw => ordered w (by simp [hw]))
    by_cases ha : a ≤ i
    · by_cases hb : b ≤ i
      · have h : ¬ i < b := by omega
        simp [events, covering, ha, hb, h, rest]
      · have h : i < b := by omega
        simp [events, covering, ha, hb, h, rest]
    · have hb : ¬ b ≤ i := by omega
      simp [events, covering, ha, hb, rest]

-- A weight is a function only of the length within one instrument; memoizing
-- distinct lengths leaves all repeated factors in the same chronological order.
theorem cachedRunWeights (sizes : List Nat) (weight lookup : Nat → α)
    (valid : ∀ n ∈ sizes, lookup n = weight n) :
    sizes.map lookup = sizes.map weight := by
  induction sizes with
  | nil => rfl
  | cons n ns ih => simp [valid n (by simp), ih (fun x hx => valid x (by simp [hx]))]

-- Within a contiguous batch of equal-sized sequences each input coordinate
-- has a unique flat offset; copying that slice preserves all time positions.
theorem batchOffset (first row width col : Nat) :
    first * width + (row * width + col) = (first + row) * width + col := by
  simp [Nat.add_mul, Nat.add_assoc]

-- Zero smoothing omits the entire neighbor penalty and leaves the supervised
-- objective unchanged, for every set of classification and smoothing terms.
theorem unsmoothed (classification regularizer : Nat) :
    classification + 0 * regularizer = classification := by simp

-- In a padded TCN batch each active sequence has at least one label and at
-- most the batch width. Every other sequence has an unlabeled real step.
theorem batchSupport (width sequences active labels rows : Nat) (pos : 0 < width)
    (capacity : labels ≤ active * width) (labeled : active ≤ labels)
    (present : active ≤ sequences) (inactive : sequences - active + labels ≤ rows) :
    max ((labels + width - 1) / width) (sequences - (rows - labels)) ≤ active ∧
      active ≤ min sequences labels := by
  have h : (labels + width - 1) / width < active + 1 := by
    rw [Nat.div_lt_iff_lt_mul pos, Nat.succ_mul]
    omega
  omega

-- The validation schedule may be indexed once and shared across all repeats.
private def scheduled : List Nat → Nat → Bool
  | [], _ => false
  | step :: steps, i => (i == step) || scheduled steps i

theorem scheduleSet (steps : List Nat) (i : Nat) : scheduled steps i = true ↔ i ∈ steps := by
  induction steps with
  | nil => simp [scheduled]
  | cons k ks ih => simp [scheduled, ih]

-- Root-only predictors accumulate the same tree votes in the same order
-- independently of a row's features.
theorem rootVote (votes : List α) (sum : β → α → β) (seed : β) (rows : List γ) :
    rows.map (fun _ => votes.foldl sum seed) = List.replicate rows.length (votes.foldl sum seed) := by
  induction rows with
  | nil => rfl
  | cons _ xs ih => simp [List.replicate, ih]

-- Binary32 inputs have a significand of at most 24 bits. The running sum
-- across an instrument fits in binary64's 53-bit contiguous integer range,
-- in the units of the repeated input, with the same bound on every prefix.
theorem repeatedSignificand (steps mantissa : Nat) (bounded : steps ≤ 4096)
    (single : mantissa ≤ 2^24) : steps * mantissa ≤ 2^53 := by
  exact Nat.le_trans (Nat.mul_le_mul bounded single) (by decide)

theorem constantMean (steps mantissa : Nat) (nonempty : 0 < steps) :
    mantissa * steps / steps = mantissa := by simp [Nat.mul_div_cancel, nonempty]

-- A binary32 channel can be scaled to integers using its smallest nonzero
-- exponent. If the exponent span and row count meet the guard, every prefix
-- and every subinterval has magnitude at most 2^53 in those same units.
theorem indexedSignificands (steps bits span : Nat) (count : steps ≤ 2^bits)
    (guard : 24 + span + bits ≤ 53) :
    2^(24 + span) * steps ≤ 2^53 := by
  have h := Nat.mul_le_mul_left (2^(24 + span)) count
  rw [← Nat.pow_add] at h
  exact Nat.le_trans h (Nat.pow_le_pow_right (by decide) guard)

private def channelSum : List Int → Int
  | [] => 0
  | x :: xs => x + channelSum xs

theorem indexedChannelSum (before window : List Int) :
    channelSum (before ++ window) - channelSum before = channelSum window := by
  induction before with
  | nil => simp [channelSum]
  | cons x xs ih =>
    change (x + channelSum (xs ++ window)) - (x + channelSum xs) = channelSum window
    omega

-- A window in the padded array is covered by the suffix of its first
-- block and the prefix of its last block. At offset zero they coincide,
-- which is harmless for minimum and maximum.
theorem extremaScansCover (base offset width pos : Nat) (inside : offset < width) :
    (base + offset ≤ pos ∧ pos < base + offset + width) ↔
      ((base + offset ≤ pos ∧ pos < base + width) ∨
       ((if offset = 0 then base else base + width) ≤ pos ∧ pos < base + offset + width)) := by
  split <;> omega

-- Repeating the two endpoints introduces no new value in an edge window.
-- Conversely every original index in the clipped window remains present.
theorem paddedExtrema (length center left right i : Nat)
    (valid : center < length) (nonempty : 0 < right) :
    (center - left ≤ i ∧ i < min length (center + right)) ↔
      ∃ j, center ≤ j ∧ j < center + left + right ∧ min (length - 1) (j - left) = i := by
  constructor
  · intro h
    exact ⟨i + left, by omega⟩
  · rintro ⟨j, h⟩
    omega

-- If every connecting relation rejects the preceding piece, accumulation
-- carries no evidence from a neighbor at any position in this traversal.
private def support (combine : α → α → α) (initial : α) : List (Bool × α) → List α
  | [] => []
  | (take, val) :: rest =>
    let next := if take then combine val initial else val
    next :: support combine next rest

theorem independentSlopes (combine : α → α → α) (xs : List α) :
    ∀ initial, support combine initial (xs.map (fun x => (false, x))) = xs := by
  induction xs with
  | nil => intro _; rfl
  | cons _ xs ih => intro initial; simp [support, ih]

-- The temporal classifier always has three classes; its original row
-- reduction and the explicit vector additions have the same grouping.
theorem threeClassSum (add : α → α → α) (z a b c : α) (first : add z a = a) :
    [a, b, c].foldl add z = add (add a b) c := by simp [List.foldl, first]

end Regimex.ModelPreparation
