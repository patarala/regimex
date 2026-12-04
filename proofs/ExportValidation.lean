/- In parse_snapshot_upload the strict scanner and typed validator can report
   different errors. Preserve the scanner's priority when the typed validator runs first.
   The production condition checks byte equality with a typed writer. Its
   certificate is valid because ExportV2 has fixed keys and finite numbers. -/
namespace Regimex.ExportValidation

def scanFirst (scanned : Except ε Unit) (typed : Except ε α) : Except ε α :=
  match scanned with
  | .error e => .error e
  | .ok () => typed

def validateFirst (scanned : Except ε Unit) (typed : Except ε α)
    (matchesWriter : α → Bool) : Except ε α :=
  match typed with
  | .error _ => scanFirst scanned typed
  | .ok value =>
    if matchesWriter value then typed else scanFirst scanned typed

theorem sameResult (scanned : Except ε Unit) (typed : Except ε α)
    (matchesWriter : α → Bool)
    (strictWriter : ∀ a, typed = .ok a → matchesWriter a = true → scanned = .ok ()) :
    validateFirst scanned typed matchesWriter = scanFirst scanned typed := by
  cases typed with
  | error => rfl
  | ok a =>
    cases h : matchesWriter a with
    | false => simp [validateFirst, h]
    | true => simp [validateFirst, h, strictWriter a rfl h, scanFirst]

end Regimex.ExportValidation
