import {$, element, isPlainLinkClick, shortDate} from "./ui.js";
import {automaticRetryMessage, isTransientRequestError} from "./request-retry.js";
import {defaultProfile, trainingProfiles} from "./training-data.js";
import {shortRecordId} from "./record-id.js";
import {uuid} from "./workspace-location.js";

const api = "/api/v1/training-preparations";
const options = "/api/v1/training-options/";
const inventoryStatement = "I confirm that all known prior uses of data from these sources are registered.";
const labels = {
  development: "Generate development experiments", final: "Generate final experiments",
  train: "Label training experiments", validation: "Label validation experiments", test: "Seal final test labels",
};
const pageSize = 10;
const mixedDevelopmentExperiments = 128;
const requestDefaults = {population: "exchange", analysis_profile_id: defaultProfile};

function browserDraft(owner) {
  try {
    const key = "regimex.training-preparation.v1." + owner;
    const stored = localStorage.getItem(key);
    const saved = JSON.parse(stored);
    if (uuid.test(saved?.id) && ["development", "final", "steps", "devSeed", "finalSeed"]
      .every(field => Number.isSafeInteger(saved[field]))) return {key, stored, saved};
  } catch { /* Older drafts can be unavailable in private sessions. */ }
  return null;
}

function confirmsPreparation(record, id) {
  return record.workspace_url === "/training/new?preparation=" + id &&
    (record.preparation_id == null || record.preparation_id === id);
}

function historyIds(page, offset) {
  const invalid = "The preparation history page is inconsistent. Reopen it to try again.";
  if (!Array.isArray(page?.items) || page.items.length > pageSize + 1 ||
      (page.offset != null && page.offset !== offset)) throw new Error(invalid);
  const ids = page.items.map(row => {
    if (typeof row?.workspace_url !== "string") throw new Error(invalid);
    const target = row.workspace_url.match(/^\/training\/new\?preparation=([0-9a-fA-F-]+)$/)?.[1];
    if (!uuid.test(target) || (row.preparation_id != null && row.preparation_id !== target))
      throw new Error("The service returned a mismatched preparation link. Reopen the history to try again.");
    return target.toLowerCase();
  });
  if (new Set(ids).size !== ids.length) throw new Error(invalid);
  return ids;
}

export function createDataPreparation({session, navigate, onUse, preparationPath = path => path}) {
  const panel = $("data-preparation"), form = $("data-preparation-form");
  const action = $("preparation-action"), status = $("preparation-status"), check = $("preparation-attest");
  const recent = $("preparation-recent");
  const importDraft = $("preparation-resume");
  const population = $("preparation-population");
  const profile = $("preparation-profile");
  const sizes = [$("preparation-development"), $("preparation-final")];
  const defaults = sizes.map(input => input.valueAsNumber);
  const schemaLimit = Number(sizes[0].max);
  const pendingByOwner = new Map();
  let id, record, inventory, pending, olderSetup, timer, busy = false, limitReady = false, formReady = false;
  let revision = 0, historyRevision = 0, historyOffset = 0, retryDelay = 1500;
  let historyRead, progressRead, importHint;
  const active = stamp => stamp === revision && session.value?.principal.role === "admin";

  function updateDevelopmentDefault() {
    const mixed = population.value === "exchange_and_drift";
    sizes[0].min = mixed ? "8" : "3";
    sizes[1].min = mixed ? "4" : "3";
    const suggested = mixed ? mixedDevelopmentExperiments : defaults[0];
    // Updating defaultValue preserves an edited count and supplies the next form reset.
    sizes[0].defaultValue = String(Math.min(suggested, Number(sizes[0].max)));
  }
  function pendingKey() {
    return "regimex.pending-preparation.v1." + session.value.principal.owner_id;
  }
  function rememberPending(value) {
    pending = value;
    const key = pendingKey();
    if (value) pendingByOwner.set(key, value);
    else pendingByOwner.delete(key);
    try {
      if (value) window.sessionStorage.setItem(key, JSON.stringify(value));
      else window.sessionStorage.removeItem(key);
    } catch { /* An in-memory retry is still available in this tab. */ }
  }
  function fields() {
    const request = Object.fromEntries(["development", "final", "steps"].map(name =>
      [name, $("preparation-" + name).valueAsNumber]));
    if (population.value === "exchange_and_drift") request.population = population.value;
    if (profile.value && profile.value !== defaultProfile) request.analysis_profile_id = profile.value;
    return request;
  }
  function restoreFields(request) {
    population.value = request.population ?? "exchange";
    profile.value = request.analysis_profile_id ?? defaultProfile;
    updateDevelopmentDefault();
    for (const field of ["development", "final", "steps"]) $("preparation-" + field).value = request[field];
  }
  function matchesPending(request) {
    if (!pending || !request) return false;
    // The service can omit defaults and serialize the fields in a different order.
    const saved = {...requestDefaults, ...pending.request}, received = {...requestDefaults, ...request};
    const keys = Object.keys(saved);
    return keys.length === Object.keys(received).length && keys.every(key => saved[key] === received[key]);
  }
  function generationLabel() {
    return matchesPending(fields()) ? "Retry request" : "Generate datasets";
  }
  function counts() {
    const hint = $("preparation-population-hint");
    hint.hidden = population.value !== "exchange_and_drift";
    if (hint.hidden) population.removeAttribute("aria-describedby");
    else population.setAttribute("aria-describedby", hint.id);
    const {development, final} = fields();
    if (!sizes.every(input => Number.isSafeInteger(input.valueAsNumber) &&
        input.valueAsNumber >= Number(input.min) && input.valueAsNumber <= Number(input.max))) {
      $("preparation-router-capacity").textContent = $("preparation-counts").textContent = "";
      return;
    }
    const train = Math.min(development - 2, Math.max(1, Math.floor(development * 0.7)));
    const validation = Math.min(development - train - 1, Math.max(1, Math.floor(development * 0.25)));
    const groups = Math.ceil(train / 5);
    $("preparation-router-capacity").textContent = !hint.hidden && development >= 3
      ? ` Up to ${groups} training ${groups === 1 ? "group is" : "groups are"} available to calibrate the routed model. Its default tree split needs 16 labeled instruments.`
      : "";
    $("preparation-counts").textContent = development >= 3 && final >= 3
      ? `${train} training and ${validation} validation experiments. ${final - 2} separate experiments are reserved for final testing.`
      : "";
  }
  function stageLabel(row) {
    if (row.selection_closed) return "Selection closed";
    if (row.benchmark_id) return "Benchmark reserved";
    if (row.outputs.test) return "Ready for review";
    return labels[row.stage] + " · " + row.state.replaceAll("_", " ");
  }
  function showBrowserDraft(draft) {
    olderSetup = draft;
    importDraft.hidden = !draft;
    importHint?.remove();
    if (!draft) return;
    const {development, final, steps} = draft.saved;
    const text = `This browser has a draft with ${development} development experiments, ${final} final experiments and ${steps} steps each. ` +
      "Importing reuses matching jobs and can start new generation and labeling jobs.";
    importHint = element("p", text, "hint");
    importHint.id = "preparation-import-hint";
    importDraft.parentElement.before(importHint);
    importDraft.setAttribute("aria-describedby", importHint.id);
    importDraft.textContent = "Import browser draft";
  }
  function show(message = "", error = false) {
    const ready = Boolean(record?.benchmark_id) && !record.selection_closed;
    const failed = ["failed", "cancelled"].includes(record?.state);
    const review = Boolean(inventory) && !record?.benchmark_id;
    $("preparation-size").disabled = Boolean(id) || busy;
    $("preparation-review").hidden = !review;
    $("preparation-inventory").textContent = review
      ? `The service-wide inventory has ${inventory.dataset_count} registered datasets. Confirm its full scope to register the development dataset and reserve the final test partition.` : "";
    $("preparation-source-count").textContent = review ? `Review ${inventory.source_namespaces.length} source namespaces` : "";
    $("preparation-datasets").textContent = review ? `Development: ${record.outputs.development} · Final: ${record.outputs.final}` : "";
    $("preparation-sources").textContent = review ? inventory.source_namespaces.join("\n") : "";
    check.disabled = busy;
    action.hidden = Boolean(record && !failed && !review && !ready && !error);
    action.disabled = busy || (!id && !limitReady) || (review && !check.checked) || (ready && !formReady);
    action.textContent = ready ? "Use prepared data" : review ? "Reserve benchmark" : failed ? "Retry stage"
      : id ? "Refresh preparation" : generationLabel();
    $("preparation-new").hidden = !id;
    importDraft.disabled = busy;
    status.textContent = message || (record ? [stageLabel(record), record.failure].filter(Boolean).join(". ") : "");
    status.hidden = !status.textContent;
    status.classList.toggle("error", error || failed);
  }

  async function refresh(stamp = revision) {
    clearTimeout(timer);
    progressRead?.abort();
    const request = new AbortController();
    progressRead = request;
    try {
      const next = await session.json(api + "/" + id, {signal: request.signal});
      if (!active(stamp) || request.signal.aborted) return;
      if (next.preparation_id != null && next.preparation_id !== id) {
        record = inventory = null;
        busy = check.checked = false;
        show("The service returned a different preparation. Refresh to try again.", true);
        return;
      }
      record = next;
      // Opening the accepted request from history also resolves a lost PUT response.
      if (pending?.id === id && confirmsPreparation(record, id) && matchesPending(record.request))
        rememberPending(null);
      restoreFields(record.request);
      counts();
      if (record.outputs.test && !record.benchmark_id) {
        const query = new URLSearchParams({dataset_id: record.outputs.development, final_dataset_id: record.outputs.final});
        const reviewed = await session.json(options + "inventory?" + query, {signal: request.signal});
        if (!active(stamp) || request.signal.aborted) return;
        if (!Number.isSafeInteger(reviewed.revision) || reviewed.revision < -1 ||
            !Number.isSafeInteger(reviewed.dataset_count) || reviewed.dataset_count < 0 ||
            !Array.isArray(reviewed.source_namespaces) || !reviewed.source_namespaces.every(s => typeof s === "string" && s))
          throw new Error("The data inventory is incomplete. Refresh before confirming it.");
        if (inventory?.revision !== reviewed.revision) check.checked = false;
        inventory = reviewed;
      } else {
        inventory = null;
        check.checked = false;
      }
      busy = false;
      show();
      retryDelay = 1500;
      if (!document.hidden && !record.outputs.test && !["failed", "cancelled"].includes(record.state))
        timer = setTimeout(() => void refresh(stamp), 1500);
    } catch (error) {
      if (!active(stamp) || request.signal.aborted) return;
      busy = false;
      if (error.status === 403 || error.status === 404) record = null;
      inventory = null;
      check.checked = false;
      if (isTransientRequestError(error)) {
        show(automaticRetryMessage(error));
        if (!document.hidden) timer = setTimeout(() => void refresh(stamp), Math.max(retryDelay, error.retryAfter || 0));
        retryDelay = Math.min(30000, retryDelay * 2);
      } else show(error.message, true);
    }
  }
  function close() {
    ++revision;
    ++historyRevision;
    clearTimeout(timer);
    progressRead?.abort();
    historyRead?.abort();
    retryDelay = 1500;
    record = id = inventory = pending = null;
    showBrowserDraft(null);
    historyOffset = 0;
    $("preparation-list").replaceChildren();
    $("preparation-previous").hidden = $("preparation-next").hidden = true;
    busy = false;
    check.checked = false;
    recent.open = panel.open = false;
    const scope = $("preparation-sources").closest?.("details");
    if (scope) scope.open = false;
    form.reset();
    updateDevelopmentDefault();
    show();
  }
  function select(idToShow) {
    close();
    id = idToShow;
    if (session.value?.principal.role === "admin") {
      try {
        const previous = pendingByOwner.get(pendingKey()) ?? JSON.parse(window.sessionStorage.getItem(pendingKey()));
        if (uuid.test(previous?.id) && ["development", "final", "steps"].every(k => Number.isSafeInteger(previous.request?.[k]))) {
          pending = previous;
          if (!id) {
            restoreFields(pending.request);
            panel.open = true;
          }
        }
      } catch { /* Ignore incomplete local entries. */ }
      if (!id) showBrowserDraft(browserDraft(session.value.principal.owner_id));
    }
    show();
    counts();
    if (id) {
      busy = true;
      panel.open = true;
      show("Loading preparation…");
      void refresh();
    }
  }
  importDraft.addEventListener("click", async () => {
    if (!olderSetup || busy || session.value?.principal.role !== "admin") return;
    const {key, stored, saved} = olderSetup;
    const latest = browserDraft(session.value.principal.owner_id);
    if (latest?.key !== key || latest.stored !== stored) {
      showBrowserDraft(latest);
      show(latest ? "The browser draft changed. Review it before importing." : "The browser draft is no longer available.", true);
      return;
    }
    const stamp = ++revision;
    busy = true;
    show("Importing the browser draft…");
    try {
      const accepted = await session.json(api + "/" + encodeURIComponent(saved.id), {
        method: "PUT", body: {development: saved.development, final: saved.final, steps: saved.steps,
          browser_seeds: {development: saved.devSeed, final: saved.finalSeed}},
      });
      if (!active(stamp)) return;
      if (!confirmsPreparation(accepted, saved.id))
        throw new Error("The service did not confirm the saved preparation. Retry the request.");
      const clearImported = () => {
        if (active(stamp) && localStorage.getItem(key) === stored) localStorage.removeItem(key);
      };
      try {
        // Older tabs take this lock when creating a replacement draft.
        if (globalThis.navigator?.locks) await navigator.locks.request(key, clearImported);
        else clearImported();
      } catch { /* Replaying is idempotent. */ }
      if (active(stamp)) await navigate(preparationPath(accepted.workspace_url));
    } catch (error) {
      if (active(stamp)) { busy = false; show(error.message, true); }
    }
  });
  async function submit(event) {
    event.preventDefault();
    if (action.disabled || session.value?.principal.role !== "admin") return;
    clearTimeout(timer);
    const stamp = ++revision;
    busy = true;
    show();
    try {
      if (!id) {
        const request = fields();
        if (!matchesPending(request)) rememberPending({id: crypto.randomUUID(), request});
        const accepted = await session.json(api + "/" + pending.id, {method: "PUT", body: request});
        if (active(stamp)) {
          if (!confirmsPreparation(accepted, pending.id))
            throw new Error("The service did not confirm this preparation. Retry the request.");
          rememberPending(null);
          await navigate(preparationPath(accepted.workspace_url));
        }
      } else if (record?.benchmark_id && !record.selection_closed) {
        show("Loading the prepared dataset, labels and benchmark…");
        const used = await onUse(record, () => active(stamp));
        if (!active(stamp)) return;
        if (used) {
          await navigate(preparationPath("/training/new"));
          $("training-dataset").focus();
        } else { busy = false; show("The form changed. Select the prepared data again."); }
      } else if (inventory && check.checked) {
        await session.json(options + "selection", {method: "POST", body: {
          dataset_id: record.outputs.development, final_dataset_id: record.outputs.final,
          final_reference_set_id: record.outputs.test, expected_registry_revision: inventory.revision,
          inventory_statement: inventoryStatement,
        }});
        if (active(stamp)) await refresh(stamp);
      } else if (["failed", "cancelled"].includes(record?.state)) {
        await session.json(api + "/" + id + "/retry", {method: "POST", body: {operation_id: record.operation_id}});
        if (active(stamp)) await refresh(stamp);
      } else await refresh(stamp);
    } catch (error) {
      if (!active(stamp)) return;
      busy = false;
      inventory = null;
      check.checked = false;
      show(error.message, true);
    }
  }
  async function list(offset, trigger) {
    const stamp = ++historyRevision;
    historyRead?.abort();
    const request = new AbortController();
    historyRead = request;
    const rows = $("preparation-list");
    const previous = $("preparation-previous"), next = $("preparation-next");
    previous.disabled = next.disabled = true;
    try {
      const page = await session.json(api + `?limit=${pageSize + 1}&offset=${offset}`, {signal: request.signal});
      if (stamp !== historyRevision || request.signal.aborted) return;
      const ids = historyIds(page, offset);
      if (offset > 0 && !page.items.length) return list(0, trigger);
      rows.replaceChildren(...page.items.slice(0, pageSize).map((row, index) => {
        const item = element("li");
        const link = element("a");
        if (row.request) {
          const source = row.request.population ?? "exchange";
          const name = Array.from(population.options).find(option => option.value === source)?.label ?? source;
          const {development, final, steps} = row.request;
          const decoder = trainingProfiles.get(row.request.analysis_profile_id);
          link.append(`${name} · ${development} development · ${final} final · ${steps} steps` +
            (decoder ? " · " + decoder : ""), element("br"));
        }
        link.append(element("small", `${stageLabel(row)} · ${shortDate(row.created_at)} · #${shortRecordId(ids[index], ids)}`));
        link.href = preparationPath(row.workspace_url);
        link.dataset.workspaceLink = "";
        item.append(link);
        return item;
      }));
      historyOffset = offset;
      if (!page.items.length) rows.append(element("li", "No saved preparations."));
      previous.hidden = !offset;
      next.hidden = page.items.length <= pageSize;
    } catch (error) {
      if (stamp === historyRevision && !request.signal.aborted) {
        const item = element("li", error.message + " ");
        const retry = element("button", "Retry", "quiet");
        retry.type = "button";
        retry.addEventListener("click", () => void list(offset, retry));
        item.append(retry);
        rows.replaceChildren(item);
        previous.hidden = next.hidden = true;
      }
    } finally {
      if (stamp === historyRevision) {
        previous.disabled = next.disabled = false;
        if (recent.open && !request.signal.aborted && trigger &&
            (document.activeElement === document.body || document.activeElement === trigger))
          (rows.querySelector("a, button") ?? recent.querySelector("summary")).focus();
      }
    }
  }
  document.addEventListener("visibilitychange", () => {
    clearTimeout(timer);
    if (!document.hidden && id && !busy) void refresh(++revision);
  });
  recent.addEventListener("toggle", () => {
    if (recent.open) void list(0);
    else historyRead?.abort();
  });
  $("preparation-previous").addEventListener("click", event => void list(Math.max(0, historyOffset - pageSize), event.currentTarget));
  $("preparation-next").addEventListener("click", event => void list(historyOffset + pageSize, event.currentTarget));
  form.addEventListener("submit", submit);
  population.addEventListener("input", updateDevelopmentDefault);
  $("preparation-size").addEventListener("input", () => {
    counts();
    // Keep the original key available if the user restores the unconfirmed settings.
    if (!id && pending) action.textContent = generationLabel();
  });
  check.addEventListener("change", () => show());
  $("preparation-new").addEventListener("click", async event => {
    if (!isPlainLinkClick(event)) return;
    event.preventDefault();
    await navigate(preparationPath("/training/new"));
    panel.open = true;
    sizes[0].focus();
  });
  function setExperimentLimit(limit = schemaLimit) {
    for (const input of sizes) input.max = String(limit);
    const mixed = population.querySelector('option[value="exchange_and_drift"]');
    mixed.disabled = limit < 8;
    const switchPopulation = !id && mixed.disabled && population.value === mixed.value;
    if (switchPopulation) population.value = "exchange";
    updateDevelopmentDefault();
    sizes[1].defaultValue = String(Math.min(defaults[1], limit));
    limitReady = true;
    if (!id) {
      counts();
      show(switchPopulation ? "Using exchange simulations. Mixed data needs at least 8 development experiments." : "");
    }
  }
  function updateLinks() {
    $("preparation-new").href = preparationPath("/training/new");
    for (const link of $("preparation-list").querySelectorAll("a")) link.href = preparationPath(link.href);
  }
  function open(idToShow) { limitReady = false; select(idToShow); updateLinks(); }
  function setFormReady(ready) {
    formReady = ready;
    if (record?.benchmark_id && !record.selection_closed) action.disabled = busy || !ready;
  }
  return {open, select, close, setExperimentLimit, setFormReady, updateLinks};
}
