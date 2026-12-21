export function setNameSaving(form, controls, saving) {
  // Disabling a focused field drops focus onto the document body. Keep it
  // in the form so completion can tell whether the user has moved elsewhere.
  if (saving && form.contains(document.activeElement)) {
    form.tabIndex = -1;
    form.focus({preventScroll: true});
  }
  for (const control of controls) control.disabled = saving;
}
