import {displayName} from "./display-name.js";

export function setNameSaving(form, controls, saving) {
  // Disabling a focused field drops focus onto the document body. Keep it
  // in the form so completion can tell whether the user has moved elsewhere.
  if (saving && form.contains(document.activeElement)) {
    form.tabIndex = -1;
    form.focus({preventScroll: true});
  }
  for (const control of controls) control.disabled = saving;
}

// Keep the revision from the start of the edit, even if a background read
// updates the heading before the user saves.
export function createNameEditor(
  {form, input, rename, save, cancel, status, menu},
  {session, kind, current, reload, applyName, afterSave},
) {
  const idKey = kind === "run" ? "run_id" : "snapshot_id";
  const collection = kind === "run" ? "training-runs" : "experiments";
  const controls = [input, save, cancel];
  if (menu) controls.push(rename);
  let draft = null;

  function snapshot(row) {
    return {id: row[idKey], revision: row.name_revision, name: row.display_name ?? null};
  }

  function close(focus = false) {
    draft = null;
    form.hidden = true;
    rename.disabled = false;
    setNameSaving(form, controls, false);
    input.value = status.textContent = "";
    if (focus) (menu && !menu.details.open ? menu.summary : rename).focus();
  }

  rename.addEventListener("click", () => {
    const row = current();
    if (!row || save.disabled) return;
    if (draft) return input.focus();
    draft = snapshot(row);
    input.value = draft.name ?? "";
    form.hidden = false;
    // A second click must not hit Archive when the editor opens.
    rename.disabled = !menu;
    input.focus();
  });
  cancel.addEventListener("click", () => close(true));
  form.addEventListener("keydown", event => {
    if (event.key !== "Escape" || event.isComposing || cancel.disabled) return;
    event.preventDefault();
    close(true);
  });

  async function reconcile(submitted, name, active) {
    const latest = await reload(submitted.id);
    if (!active()) return;
    if (latest?.[idKey] !== submitted.id || !Number.isSafeInteger(latest.name_revision) ||
        latest.name_revision < submitted.revision)
      throw new Error("Could not verify the current name. Refresh before retrying.");
    if (latest.name_revision > current().name_revision)
      applyName(submitted.id, latest.display_name, latest.name_revision);
    const saved = current();
    if ((saved.display_name ?? null) === name) return close(form.contains(document.activeElement));
    submitted.name = saved.display_name ?? null;
    submitted.revision = saved.name_revision;
    status.textContent = "The name changed elsewhere. Review the current name above and save again.";
  }

  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (!draft || save.disabled || current()?.[idKey] !== draft.id) return;
    let name;
    try { name = displayName(input.value, kind); }
    catch (error) {
      status.textContent = error.message;
      input.focus();
      return;
    }
    const submitted = draft, workspace = session.epoch;
    const active = () => draft === submitted && workspace === session.epoch && current()?.[idKey] === submitted.id;
    setNameSaving(form, controls, true);
    status.textContent = "Saving…";
    try {
      const path = "/api/v1/" + collection + "/" + encodeURIComponent(submitted.id) + "/name";
      const body = {display_name: name, expected_revision: submitted.revision};
      const saved = await session.json(path, {method: "PATCH", body});
      const revision = submitted.revision + Number(submitted.name !== name);
      if (saved?.[idKey] !== submitted.id || saved.revision !== revision || saved.display_name !== name)
        throw new Error("The service did not confirm this name. Refresh before retrying.");
      if (workspace !== session.epoch) return;
      applyName(submitted.id, name, revision);
      if (!active()) return;
      close(form.contains(document.activeElement));
      afterSave?.();
    } catch (error) {
      if (!active()) return;
      if (error.status !== 409) status.textContent = error.message;
      else {
        try { await reconcile(submitted, name, active); }
        catch (readError) { if (active()) status.textContent = readError.message; }
      }
    } finally {
      if (active()) {
        setNameSaving(form, controls, false);
        if (form.contains(document.activeElement)) input.focus();
      }
    }
  });
  return {close};
}
