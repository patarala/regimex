import Lean

/- parse_snapshot_upload compares required schema members with an upper bound on
   separators in valid JSON. Each object member contributes a colon after a
   quote or JSON whitespace. Matches inside strings can only increase the bound.
   The JSON lexer and finite-number checks are supplied by Python. Required
   fields come from the original input; no before/wrap validator synthesizes
   a missing member. These are assumptions of the separator certificate. -/
namespace Regimex.ExportValidation

-- Names are decoded, so two spellings of the same key compare equal. The same
-- name in different objects is legitimate and is counted separately.
def distinctNames : List String → Nat
  | [] => 0
  | key :: keys => distinctNames keys + (if key ∈ keys then 0 else 1)

def uniqueNames : List String → Prop
  | [] => True
  | key :: keys => key ∉ keys ∧ uniqueNames keys

theorem distinctBound (keys : List String) : distinctNames keys ≤ keys.length := by
  induction keys with
  | nil => simp [distinctNames]
  | cons key keys ih =>
    simp only [distinctNames, List.length_cons]
    split <;> omega

theorem uniqueAtBound (keys : List String) (equal : distinctNames keys = keys.length) :
    uniqueNames keys := by
  induction keys with
  | nil => trivial
  | cons key keys ih =>
    simp only [distinctNames, List.length_cons] at equal
    have := distinctBound keys
    split at equal
    · omega
    · exact ⟨by assumption, ih (by omega)⟩

def distinctTotal : List (List String) → Nat
  | [] => 0
  | keys :: objects => distinctNames keys + distinctTotal objects

def memberTotal : List (List String) → Nat
  | [] => 0
  | keys :: objects => keys.length + memberTotal objects

theorem totalBound (objects : List (List String)) : distinctTotal objects ≤ memberTotal objects := by
  induction objects with
  | nil => simp [distinctTotal, memberTotal]
  | cons keys objects ih =>
    simp only [distinctTotal, memberTotal]
    have := distinctBound keys
    omega

theorem uniqueAtTotal (objects : List (List String)) (equal : distinctTotal objects = memberTotal objects) :
    ∀ keys ∈ objects, uniqueNames keys := by
  induction objects with
  | nil => simp
  | cons head tail ih =>
    simp only [distinctTotal, memberTotal] at equal
    have := distinctBound head
    have := totalBound tail
    intro keys member
    rcases List.mem_cons.mp member with rfl | rest
    · exact uniqueAtBound keys (by omega)
    · exact ih (by omega) keys rest

/-- Sufficient with either all colons or just colons preceded by a delimiter. -/
theorem separatorCertificate (objects : List (List String)) (required counted : Nat)
    (schemaLower : required ≤ distinctTotal objects) (wireUpper : memberTotal objects ≤ counted)
    (equal : counted = required) : ∀ keys ∈ objects, uniqueNames keys := by
  have := totalBound objects
  exact uniqueAtTotal objects (by omega)

def scanFirst (scanned : Except ε Unit) (typed : Except ε α) : Except ε α :=
  match scanned with
  | .error e => .error e
  | .ok () => typed

def validateFirst (scanned : Except ε Unit) (typed : Except ε α)
    (certificate : α → Bool) : Except ε α :=
  match typed with
  | .error _ => scanFirst scanned typed
  | .ok value =>
    if certificate value then typed else scanFirst scanned typed

theorem sameResult (scanned : Except ε Unit) (typed : Except ε α)
    (certificate : α → Bool)
    (sound : ∀ a, typed = .ok a → certificate a = true → scanned = .ok ()) :
    validateFirst scanned typed certificate = scanFirst scanned typed := by
  cases typed with
  | error => rfl
  | ok a =>
    cases h : certificate a with
    | false => simp [validateFirst, h]
    | true => simp [validateFirst, h, sound a rfl h, scanFirst]

-- Checking each prefix advances by exactly the corresponding encoded length.
-- Requiring an empty remainder rejects an otherwise canonical document with a suffix.
def matchesChunks : List (List α) → List α → Prop
  | [], bytes => bytes = []
  | head :: tail, bytes =>
    bytes.take head.length = head ∧ matchesChunks tail (bytes.drop head.length)

private theorem splitPrefix (a b : List α) :
    (a ++ b).take a.length = a ∧ (a ++ b).drop a.length = b := by
  induction a with
  | nil => simp
  | cons x xs ih => simp [List.take, List.drop, ih.left, ih.right]

theorem canonicalChunks (chunks : List (List α)) (bytes : List α) :
    matchesChunks chunks bytes ↔ bytes = chunks.join := by
  induction chunks generalizing bytes with
  | nil => simp [matchesChunks]
  | cons head tail ih =>
    simp only [matchesChunks, ih, List.join, List.foldr]
    constructor
    · rintro ⟨first, rest⟩
      exact (List.take_append_drop head.length bytes).symm.trans (by rw [first, rest])
    · intro equal
      rw [equal]
      exact splitPrefix _ _

end Regimex.ExportValidation
