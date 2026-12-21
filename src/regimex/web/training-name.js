import {$} from "./ui.js";
import {displayName} from "./display-name.js";
import {setNameSaving} from "./name-editor.js";

export function createRunNameEditor({session, getRun, applyName}) {
  const form = $("training-name-editor"), input = $("training-edited-name");
  const rename = $("training-rename"), save = $("training-name-save");
  const cancel = $("training-name-cancel"), controls = [input, save, cancel];
  const status = $("training-name-status");
  let edit = 0, revision = 0, originalName = null;
  const editorHadFocus = () => form.contains(document.activeElement);

  function close(focus = false) {
    edit++;
    form.hidden = true;
    rename.hidden = false;
    setNameSaving(form, controls, false);
    input.value = status.textContent = "";
    if (focus) rename.focus();
  }

  rename.addEventListener("click", () => {
    const run = getRun();
    if (!run) return;
    edit++;
    revision = run.name_revision;
    originalName = run.display_name ?? null;
    input.value = run.display_name || "";
    form.hidden = false;
    rename.hidden = true;
    input.focus();
  });
  cancel.addEventListener("click", () => close(true));
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (form.hidden || save.disabled) return;
    const stamp = edit, workspace = session.epoch, id = getRun().run_id;
    const path = "/api/v1/training-runs/" + encodeURIComponent(id);
    const name = input.value.trim() ? input.value : null;
    const submittedRevision = revision;
    let expectedName;
    try { expectedName = displayName(input.value, "run"); }
    catch (error) {
      status.textContent = error.message;
      input.focus();
      return;
    }
    const expectedRevision = submittedRevision + Number(originalName !== expectedName);
    const current = () => stamp === edit && workspace === session.epoch;
    setNameSaving(form, controls, true);
    status.textContent = "Saving…";
    try {
      const result = await session.json(path + "/name", {method: "PATCH",
        body: {display_name: name, expected_revision: submittedRevision}});
      if (result.run_id !== id || result.revision !== expectedRevision || result.display_name !== expectedName)
        throw new Error("The service did not confirm the name for this run. Refresh before retrying.");
      if (workspace === session.epoch) applyName(id, result.display_name, result.revision);
      if (current()) close(editorHadFocus());
    } catch (error) {
      if (!current()) return;
      status.textContent = error.message;
      if (error.status === 409) {
        try {
          const latest = await session.json(path);
          if (!current()) return;
          if (latest.run_id !== id || !Number.isSafeInteger(latest.name_revision) || latest.name_revision < revision)
            throw new Error("Could not verify the current name. Refresh this run before retrying.");
          revision = latest.name_revision;
          originalName = latest.display_name ?? null;
          applyName(id, latest.display_name, revision);
          if (latest.display_name === expectedName) close(editorHadFocus());
          else status.textContent = "The name changed elsewhere. Review the current name above and save again.";
        } catch (refreshError) { if (current()) status.textContent = refreshError.message; }
      }
    } finally {
      if (current()) {
        setNameSaving(form, controls, false);
        if (editorHadFocus()) input.focus();
      }
    }
  });
  return {close};
}
