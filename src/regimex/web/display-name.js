// The API counts Unicode code points after NFC normalization.
export function displayName(value, kind) {
  if (/[\p{Cc}\p{Cf}\p{Cs}]/u.test(value))
    throw new Error("Remove control or invisible formatting characters from the name.");
  const name = value.trim().normalize("NFC");
  if (Array.from(name).length > 120)
    throw new Error("Use at most 120 characters for the " + kind + " name.");
  return name || null;
}

export function setNameSaving(form, controls, saving) {
  // Disabling a focused field drops focus onto the document body. Keep it
  // in the form so completion can tell whether the user has moved elsewhere.
  if (saving && form.contains(document.activeElement)) {
    form.tabIndex = -1;
    form.focus({preventScroll: true});
  }
  for (const control of controls) control.disabled = saving;
}
