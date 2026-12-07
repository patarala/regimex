import Lean

/- Catalog and benchmark transformations. Encoders and digests are abstract:
   none of these shortcuts assume that two distinct documents cannot collide. -/
namespace Regimex.CatalogWorkflows

-- Fingerprints project the fixed schema onto a row, normalizing each scalar
-- before encoding. The preordered list of fields is the canonical key order.
def project (keys : List κ) (read : κ → α) := keys.map (fun k => (k, read k))
def normalize (f : α → β) (fields : List (κ × α)) :=
  fields.map (fun kv => (kv.1, f kv.2))

theorem normalizedProjection (keys : List κ) (read : κ → α) (f : α → β) :
    normalize f (project keys read) = project keys (fun k => f (read k)) := by
  unfold normalize project
  rw [List.map_map]
  rfl

-- Encoding the ordered collection as a field preserves every member, including
-- order and duplicates. A non-member header is supplied outside the mapping.
theorem projectedMembers (encode : α → β) (members : List α) (suffix : List β) :
    members.foldr (fun m rest => encode m :: rest) suffix = members.map encode ++ suffix := by
  induction members with
  | nil => rfl
  | cons m ms ih => simp [ih]

-- A union of two identical representatives cannot change any parent pointer.
theorem unionWithSelf [DecidableEq α] (parents : α → α) (r : α) (root : parents r = r) :
    (fun i => if i = r then r else parents i) = parents := by
  funext i
  by_cases h : i = r
  · subst i; simp [root]
  · simp [h]

-- Revalidating checked metadata inside each partition adds no change. A
-- failed first validation still aborts before any partition reader is called.
theorem reuseValidation (check : α → Except ε α) (read : α → Except ε β)
    (stable : ∀ a b, check a = .ok b → check b = .ok b) (input : α) :
    ((check input).bind (fun x => (check x).bind read)) = (check input).bind read := by
  cases h : check input with
  | error e => rfl
  | ok x => simp [Except.bind, stable input x h]

def overlay (original updates : κ → Option α) (key : κ) :=
  match updates key with
  | some value => some value
  | none => original key

theorem skipReplacedFields (original updates : κ → Option α) :
    overlay (fun k => if (updates k).isSome then none else original k) updates =
      overlay original updates := by
  funext k
  cases h : updates k <;> simp [overlay, h]

-- The transition checks the attestation against the actual immutable history.
-- If this check fails, neither proposed digest may be committed.
theorem reuseAttestation [DecidableEq α] (history attested : α) :
    (if attested = history then some attested else none) =
      (if attested = history then some history else none) := by
  split <;> simp_all

def preserves (fixed : α → β) (events : α → κ → Option τ) (old new : α) : Prop :=
  fixed old = fixed new ∧ ∀ k v, events old k = some v → events new k = some v

theorem equalReservations (fixed : α → β) (events : α → κ → Option τ) (old new : α) :
    (old = new ∨ preserves fixed events old new) ↔ preserves fixed events old new := by
  constructor
  · rintro (rfl | h)
    · exact ⟨rfl, fun _ _ h => h⟩
    · exact h
  · exact Or.inr

-- Both a review record and a reference payload have already validated typed
-- provenance fields. A freshly computed SHA-256 satisfies its format by construction.
theorem reviewProjection (digest : α → β) (wellFormed : β → Prop)
    (generated : ∀ document, wellFormed (digest document)) (review : α → Prop) (doc : α) :
    (wellFormed (digest doc) ∧ review doc) ↔ review doc :=
  ⟨And.right, fun h => ⟨generated doc, h⟩⟩

-- A digest hit is sufficient to reject final-reference reuse regardless of
-- the more expensive overlap check. This leaves both successful checks intact.
theorem rejectKnownDataset [DecidableEq α] (d : α) (history : List α) (overlap : Prop) :
    (d ∈ history ∨ overlap) ↔ (if d ∈ history then True else overlap) := by
  by_cases h : d ∈ history <;> simp [h]

-- Binding a single encoded revision to both the checksum and the typed reader
-- avoids generating a second byte string. Invalid checksums bypass the reader.
theorem sharedRevisionBytes [DecidableEq β] (encode : α → γ) (digest : γ → β)
    (read : γ → Option τ) (doc : α) (expected : β) :
    (let bytes := encode doc; if digest bytes = expected then read bytes else none) =
    (if digest (encode doc) = expected then read (encode doc) else none) := rfl

theorem reuseCheckpoint (decode : α → Option β) (saved verified : α) (state : β)
    (valid : decode verified = some state) (equal : saved = verified) :
    decode saved = some state := equal.symm ▸ valid

end Regimex.CatalogWorkflows
