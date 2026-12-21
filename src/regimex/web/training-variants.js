import {$, element} from "./ui.js";
import {defaultProfile} from "./training-data.js";
import {architectureName} from "./training-architectures.js";
import {trainingRequestKey} from "./training-json.js";

function selection(request) {
  return JSON.stringify([request.dataset_id, request.labels_reference_set_id, request.validation_reference_set_id,
    request.analysis_profile_id ?? defaultProfile, request.benchmark_selection_id]);
}

function validateGroup(bodies) {
  const inputs = selection(JSON.parse(bodies[0]));
  const keys = new Map();
  for (const [index, body] of bodies.entries()) {
    if (selection(JSON.parse(body)) !== inputs)
      throw new Error("Run " + (index + 1) + " must use the same dataset, labels, decoder and benchmark as run 1.");
    const key = trainingRequestKey(body);
    if (keys.has(key))
      throw new Error("Runs " + keys.get(key) + " and " + (index + 1) +
        " are identical. Change the settings or give each repeat a different name.");
    keys.set(key, index + 1);
  }
}

// The active slot lives in the existing form or JSON editor. Keep the others
// as exact JSON strings so changing tabs cannot round a seed or a model setting.
export function createTrainingVariants({currentBody, loadBody, onEdit, onError}) {
  const add = $("training-add-run"), list = $("training-variants-list");
  let slots = [null], limit = 1, locked = false;
  const bodies = () => slots.map(text => text ?? currentBody());
  function controls() {
    add.hidden = slots.length >= limit;
    add.disabled = locked || $("training-submit").disabled;
    for (const button of list.querySelectorAll("button")) button.disabled = locked;
  }
  function focusEditor() {
    const field = $("training-json-panel").hidden ? $("training-name") : $("training-json");
    field.focus({preventScroll: true});
    if (field.id === "training-name") field.select();
    $("training-config-title").scrollIntoView({block: "start"});
  }
  async function edit(index) {
    if (locked || !$("training-form").reportValidity()) return;
    try {
      const updated = bodies();
      if (!await loadBody(updated[index])) return;
      updated[index] = null;
      slots = updated;
      render();
      onEdit();
      focusEditor();
    } catch (error) {
      onError(error);
    }
  }
  function row(body, index) {
    const item = element("li");
    const number = index + 1;
    if (body === null) {
      item.setAttribute("aria-current", "true");
      item.append(element("span", "Editing run " + number));
      return item;
    }
    const request = JSON.parse(body);
    const model = architectureName(request.architecture_id, true);
    const name = element("bdi", request.display_name || model);
    const description = element("span");
    description.append(number + ". ", name);
    if (request.display_name) description.append(" · " + model);
    const seeds = request.policy.seeds;
    if (seeds?.length) description.append(" · " + seeds.length + (seeds.length === 1 ? " seed" : " seeds"));
    const actions = element("div", "", "actions");
    const change = element("button", "Edit", "quiet");
    const remove = element("button", "Remove", "quiet");
    change.type = remove.type = "button";
    change.setAttribute("aria-label", "Edit run " + number);
    remove.setAttribute("aria-label", "Remove run " + number + " from group");
    change.addEventListener("click", () => edit(index));
    remove.addEventListener("click", () => {
      slots.splice(index, 1);
      render();
      onEdit();
      if (slots.length === 1) focusEditor();
      else $("training-variants-title").focus();
    });
    actions.append(change, remove);
    item.append(description, actions);
    return item;
  }
  function render() {
    const grouped = slots.length > 1;
    $("training-variants").hidden = !grouped;
    $("training-variants-title").textContent = grouped ? "Training group · " + slots.length + " runs" : "";
    $("training-submit").textContent = grouped ? "Start " + slots.length + " runs" : "Start training";
    list.replaceChildren(...(grouped ? slots.map(row) : []));
    controls();
  }
  add.addEventListener("click", () => {
    if (add.disabled || slots.length >= limit || !$("training-form").reportValidity()) return;
    try {
      const updated = bodies();
      validateGroup(updated);
      slots = [...updated, null];
      render();
      onEdit();
      focusEditor();
    } catch (error) {
      onError(error);
    }
  });
  return {
    setLimit(value) { limit = Number.isSafeInteger(value) ? value : 1; controls(); },
    setLocked(value) { locked = value; controls(); },
    discard() { slots = [null]; limit = 1; render(); },
    payload() {
      if (slots.length === 1) return currentBody();
      if (slots.length > limit) throw new Error("The current group limit is " + limit + ". Remove a run before submitting.");
      const submitted = bodies();
      validateGroup(submitted);
      return '{"runs":[' + submitted.join(",") + ']}';
    },
  };
}
