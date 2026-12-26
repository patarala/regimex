import {modelLabel} from "./choices.js";
import {analysisStateLabel, element, isPlainLinkClick, notice, shortDate} from "./ui.js";
import {displayName} from "./display-name.js";
import {setNameSaving} from "./name-editor.js";
import {syncRows, validPage} from "./list-page.js";
import {shortRecordId} from "./record-id.js";

const PAGE_SIZE = 20;

export function validHistoryAnalysis(item) {
  return typeof item?.analysis_id === "string" && item.analysis_id.trim() !== "" &&
    typeof item.job?.state === "string" &&
    (modelVersion(item) == null || typeof modelVersion(item) === "string") &&
    (item.job.resource_id == null || item.job.resource_id === item.analysis_id) &&
    (item.job.kind == null || item.job.kind === "analysis");
}

function title(experiment) {
  return experiment.display_name || experiment.instrument_ids.join(", ") || "Market experiment";
}

function canCompare(item) {
  return item.job.state === "succeeded" && item.result_available === true;
}

// Two names can look identical after the browser collapses spaces.
function visibleText(text) {
  return text.normalize("NFC").trim().replace(/\s+/g, " ");
}

function modelVersion(analysis) {
  return analysis?.job.model?.model_version_id;
}

function latestModel(experiment, page) {
  if (!experiment.latest_analysis)
    return experiment.analysis_count ? "Latest analysis unavailable" : "No analyses";
  return modelLabel(modelVersion(experiment.latest_analysis),
    page.map(peer => modelVersion(peer.latest_analysis)));
}

function button(className, text) {
  const node = element("button", text, className);
  node.type = "button";
  return node;
}

export function createExperimentHistory({session, experiment, filters, isActive, getSelection,
  openAnalysis, chooseExperiment, compareAnalyses, deleteExperiment, refresh, labelExperiments}) {
  let value = experiment;
  let pageRequest = null;
  let offset = 0;
  let hasMore = false;
  let items = [];
  let pendingOffset = null;
  let editRevision = null, originalName = null;
  let editing = 0;
  const selected = new Map();
  const labels = new Map();
  const node = element("li", "", "history-experiment");
  node.dataset.snapshotId = value.snapshot_id;
  let openedFromRuns = false;
  function analysisLink(className) {
    const link = element("a", "", className);
    link.addEventListener("click", event => {
      if (!link.dataset.analysisId || !isPlainLinkClick(event)) return;
      event.preventDefault();
      if (!isActive()) return;
      openedFromRuns = link !== latest;
      return openAnalysis(link.dataset.analysisId);
    });
    return link;
  }
  function linkToAnalysis(link, id) {
    link.dataset.analysisId = id || "";
    if (id) link.href = "/?analysis=" + encodeURIComponent(id);
    else link.removeAttribute("href");
  }
  const latest = analysisLink("history-entry experiment-open");
  const name = element("strong");
  name.setAttribute("dir", "auto");
  const model = element("span", "", "history-model");
  const context = element("span", "", "history-run");
  let snapshotLabel = "";
  const date = element("time");
  const state = element("span", "", "history-state");
  latest.append(name, model, context, date, state);

  const tools = element("div", "", "experiment-tools");
  const expand = button("quiet experiment-expand", "");
  const setup = button("quiet experiment-setup", "Set up analysis");
  setup.addEventListener("click", () => {
    if (isActive() && !value.latest_analysis) chooseExperiment(value, snapshotLabel);
  });
  const rename = button("quiet experiment-rename", "Rename");
  const remove = button("quiet delete-action experiment-delete", "Delete experiment");
  const management = element("details", "", "experiment-management");
  const manage = element("summary", "Manage");
  const manageActions = element("div", "", "experiment-tools");
  manageActions.append(rename, remove);
  management.append(manage, manageActions);
  remove.addEventListener("click", () => {
    if (isActive()) return deleteExperiment(value.snapshot_id, title(value));
  });
  tools.append(expand, setup, management);
  const editor = element("form", "", "experiment-name");
  editor.hidden = true;
  const label = element("label", "Experiment name");
  const input = element("input");
  input.type = "text";
  input.setAttribute("dir", "auto");
  input.placeholder = "Use instrument names";
  label.append(input);
  const save = button("quiet", "Save");
  save.type = "submit";
  const cancel = button("quiet", "Cancel");
  const editControls = [input, save, cancel, rename];
  const nameActions = element("div", "", "experiment-tools");
  nameActions.append(save, cancel);
  const nameStatus = element("p", "", "hint");
  nameStatus.setAttribute("role", "status");
  editor.append(label, nameActions, nameStatus);

  const runs = element("div", "", "experiment-runs");
  runs.setAttribute("role", "group");
  runs.hidden = true;
  runs.id = `experiment-runs-${value.snapshot_id}`;
  expand.setAttribute("aria-controls", runs.id);
  expand.setAttribute("aria-expanded", "false");
  const list = element("ul", "", "experiment-run-list");
  let runRows = new Map();
  const runStatus = element("p", "", "hint");
  runStatus.setAttribute("role", "status");
  const pages = element("div", "", "experiment-tools experiment-run-pages");
  const previous = button("quiet", "Newer");
  const next = button("quiet", "Earlier");
  const reload = button("quiet", "Refresh");
  pages.append(previous, next, reload);
  const compare = button("quiet experiment-compare", "Compare selected");
  compare.disabled = true;
  const clear = button("quiet experiment-clear-selection", "Clear selection");
  clear.disabled = true;
  clear.addEventListener("click", () => {
    selected.clear();
    updateComparison();
    const available = [...runRows.values()].find(row => !row.checkbox.disabled);
    (available?.checkbox ?? expand).focus();
  });
  const selectionCount = element("p", "", "hint comparison-count");
  selectionCount.setAttribute("aria-live", "polite");
  const chosen = element("p", "", "hint comparison-selection");
  chosen.id = runs.id + "-selection";
  compare.setAttribute("aria-describedby", chosen.id);
  const selectionActions = element("div", "", "experiment-tools comparison-actions");
  selectionActions.append(compare, clear);
  // Long model IDs can span several lines. Keep them below the choices so a
  // selection never moves the next checkbox away from the pointer.
  runs.append(selectionActions, selectionCount, list, runStatus, pages, chosen);
  node.append(latest, tools, editor, runs);

  function labelExperiment(page) {
    const instruments = value.display_name ? value.instrument_ids.join(", ") : "";
    model.textContent = [instruments, latestModel(value, page)].filter(Boolean).join(" · ");
    model.title = modelVersion(value.latest_analysis) || "";

    const displayed = visibleText(title(value));
    const peers = page.filter(other => visibleText(title(other)) === displayed);
    const run = visibleText(value.run_id);
    const sameRun = peers.filter(other => visibleText(other.run_id) === run);
    snapshotLabel = sameRun.length > 1
      ? "#" + shortRecordId(value.snapshot_id, sameRun.map(other => other.snapshot_id)) : "";
    context.hidden = peers.length < 2;
    context.textContent = context.hidden ? "" : [`Run ${run}`, snapshotLabel].filter(Boolean).join(" · ");
    labelActions();
  }
  function labelActions() {
    const label = [title(value), context.textContent].filter(Boolean).join(" · ");
    const description = [value.display_name && value.instrument_ids.join(", "),
      modelVersion(value.latest_analysis), date.textContent, state.textContent];
    latest.setAttribute("aria-description", description.filter(Boolean).join(", "));
    latest.setAttribute("aria-label", value.latest_analysis ? `Open latest analysis of ${label}` : label);
    setup.setAttribute("aria-label", "Set up analysis of " + label);
    expand.setAttribute("aria-label", expand.textContent + " for " + label);
    editor.setAttribute("aria-label", "Rename " + label);
    runs.setAttribute("aria-label", "Analyses of " + label);
    reload.setAttribute("aria-label", "Refresh analyses of " + label);
    for (const action of [manage, rename, remove])
      action.setAttribute("aria-label", action.textContent + " " + label);
  }
  function update(nextValue) {
    // A list request started before a rename must not restore its older name.
    if (nextValue.name_revision < value.name_revision)
      nextValue = {...nextValue, display_name: value.display_name, name_revision: value.name_revision};
    value = nextValue;
    const analysis = value.latest_analysis;
    name.textContent = title(value);
    date.dateTime = analysis?.job.created_at || value.created_at;
    date.textContent = shortDate(date.dateTime, {compact: true});
    state.dataset.state = analysis?.job.state || "saved";
    state.hidden = !analysis;
    state.textContent = analysis ? analysisStateLabel(analysis.job.state) : "";
    linkToAnalysis(latest, analysis?.analysis_id);
    latest.title = analysis ? `Open latest analysis · ${value.run_id}` : value.run_id;
    const count = value.matching_analysis_count === value.analysis_count
      ? value.analysis_count : `${value.matching_analysis_count} of ${value.analysis_count}`;
    expand.textContent = `${runs.hidden ? "Show" : "Hide"} ${count} ${value.analysis_count === 1 ? "analysis" : "analyses"}`;
    expand.hidden = value.analysis_count === 0;
    setup.hidden = Boolean(value.analysis_count);
    labelActions();
    if (!value.analysis_count) {
      stopReading();
      clearRuns();
      runs.hidden = true;
      expand.setAttribute("aria-expanded", "false");
    }
    markSelected();
  }
  function markSelected() {
    const id = getSelection()?.id;
    function mark(entry) {
      if (entry.dataset.analysisId === id) entry.setAttribute("aria-current", "true");
      else entry.removeAttribute("aria-current");
    }
    mark(latest);
    for (const {entry} of runRows.values()) mark(entry);
  }
  function focusAnalysis(id) {
    const expanded = runs.hidden ? null : runRows.get(id)?.entry;
    const link = latest.dataset.analysisId === id && !(openedFromRuns && expanded) ? latest : expanded;
    link?.focus();
    return Boolean(link);
  }
  function updateComparison() {
    compare.disabled = selected.size !== 2;
    clear.disabled = !selected.size;
    const count = selected.size ? `${selected.size} of 2 selected` : "Select two completed analyses.";
    if (selectionCount.textContent !== count) selectionCount.textContent = count;
    chosen.hidden = !selected.size;
    const descriptions = [...selected.keys()].map(id => {
      const {model, date, suffix} = labels.get(id);
      return `${model} (${date})${suffix}`;
    });
    chosen.textContent = selected.size ? `${selected.size} selected · ${descriptions.join(", ")}` : "";
    for (const {checkbox, item} of runRows.values()) {
      checkbox.checked = selected.has(item.analysis_id);
      checkbox.disabled = !canCompare(item) || (selected.size === 2 && !checkbox.checked);
    }
  }
  function createRunRow(id) {
    const node = element("li", "", "experiment-run");
    const checkbox = element("input");
    checkbox.type = "checkbox";
    checkbox.dataset.analysisId = id;
    checkbox.addEventListener("change", () => {
      const current = runRows.get(id);
      if (!isActive() || current?.checkbox !== checkbox) return;
      if (checkbox.checked && canCompare(current.item) && selected.size < 2) selected.set(id, current.item);
      else selected.delete(id);
      updateComparison();
    });
    const entry = analysisLink("history-entry");
    linkToAnalysis(entry, id);
    const model = element("strong", "", "history-model");
    const stamp = element("span", "", "history-run");
    const time = element("time");
    const suffix = element("span");
    const state = element("span", "", "history-state");
    stamp.append(time, suffix);
    entry.append(model, stamp, state);
    node.append(checkbox, entry);
    return {node, checkbox, entry, model, time, suffix, state};
  }
  function renderRuns() {
    // Include selections from other pages when two runs share a model and displayed minute.
    labels.clear();
    for (const item of [...selected.values(), ...items]) {
      labels.set(item.analysis_id, {model: modelVersion(item) || "Model unavailable",
        date: shortDate(item.job.created_at)});
    }
    const records = [...labels];
    const versions = records.map(([, label]) => label.model);
    for (const [id, label] of records) {
      const peers = records.filter(([, other]) => other.model === label.model && other.date === label.date);
      label.suffix = peers.length > 1 ? " #" + shortRecordId(id, peers.map(([key]) => key)) : "";
    }
    // Keep an unchanged row under the pointer when a focus refresh finishes mid-click.
    const nextRows = new Map();
    for (const item of items) {
      const row = runRows.get(item.analysis_id) ?? createRunRow(item.analysis_id);
      const {model, date, suffix} = labels.get(item.analysis_id);
      row.item = item;
      row.checkbox.setAttribute("aria-label", `Select ${model}, ${date}${suffix} for comparison`);
      row.model.textContent = modelLabel(model, versions);
      row.model.title = model;
      row.time.dateTime = item.job.created_at;
      row.state.dataset.state = item.job.state;
      row.time.textContent = date;
      row.suffix.textContent = suffix;
      row.state.textContent = analysisStateLabel(item.job.state);
      nextRows.set(item.analysis_id, row);
    }
    runRows = nextRows;
    syncRows(list, Array.from(runRows.values(), row => row.node));
    updateComparison();
    markSelected();
  }
  function stopReading() {
    pageRequest?.abort();
    pageRequest = null;
    pendingOffset = null;
    list.setAttribute("aria-busy", "false");
  }
  function clearRuns() {
    items = [];
    selected.clear();
    offset = 0;
    hasMore = false;
    renderRuns();
  }
  async function load(page = offset, fallback = Math.max(0, page - PAGE_SIZE)) {
    stopReading();
    const request = new AbortController();
    pageRequest = request;
    const workspace = session.epoch;
    const active = () => isActive() && workspace === session.epoch && pageRequest === request;
    pendingOffset = page;
    previous.disabled = next.disabled = reload.disabled = true;
    list.setAttribute("aria-busy", "true");
    // A loading line here would also move every expanded experiment below us.
    if (page !== offset || !items.length) runStatus.textContent = "Loading analyses…";
    try {
      const query = new URLSearchParams({snapshot_id: value.snapshot_id, limit: PAGE_SIZE + 1, offset: page});
      if (filters.q) query.set("q", filters.q);
      if (filters.state) query.set("state", filters.state);
      const data = await session.json(`/api/v1/analyses?${query}`, {signal: request.signal});
      if (!active()) return;
      // Validate before changing the page or pruning selections from other pages.
      if (!validPage(data, PAGE_SIZE + 1, page, "analysis_id") ||
          !data.items.every(validHistoryAnalysis))
        throw new Error("The service returned an inconsistent analysis list. Refresh to try again.");
      if (data.items.some(item => item.snapshot_id !== value.snapshot_id))
        throw new Error("The service returned analyses for a different experiment. Refresh to try again.");
      if (!data.items.length && page > 0) return load(fallback, 0);
      if (offset !== page) list.scrollTop = 0;
      offset = page;
      hasMore = data.items.length > PAGE_SIZE;
      items = data.items.slice(0, PAGE_SIZE);
      if (page === 0 && !hasMore) {
        for (const id of selected.keys()) {
          if (!items.some(item => item.analysis_id === id)) selected.delete(id);
        }
      }
      for (const item of items) {
        if (selected.has(item.analysis_id)) {
          if (canCompare(item)) selected.set(item.analysis_id, item);
          else selected.delete(item.analysis_id);
        }
      }
      renderRuns();
      runStatus.textContent = items.length ? "" : "No analyses on this page.";
    } catch (error) {
      if (!active()) return;
      if (error.status === 403 || error.status === 404) clearRuns();
      runStatus.textContent = error.message;
    } finally {
      if (active()) {
        pageRequest = null;
        pendingOffset = null;
        list.setAttribute("aria-busy", "false");
        previous.hidden = offset === 0;
        next.hidden = !hasMore;
        previous.disabled = offset === 0;
        next.disabled = !hasMore;
        reload.disabled = false;
      }
    }
  }
  function observe(analysis) {
    if (value.latest_analysis?.analysis_id === analysis.analysis_id) {
      const version = modelVersion(value.latest_analysis);
      update({...value, latest_analysis: {...value.latest_analysis, ...analysis}});
      if (modelVersion(value.latest_analysis) !== version) labelExperiments();
    }
    const index = items.findIndex((item) => item.analysis_id === analysis.analysis_id);
    if (index >= 0 && (items[index].job.state !== analysis.job.state ||
        (analysis.result_available !== undefined && analysis.result_available !== items[index].result_available))) {
      const merged = {...items[index], ...analysis};
      items[index] = merged;
      if (!canCompare(merged)) selected.delete(analysis.analysis_id);
      renderRuns();
    }
  }
  function refreshRuns() {
    if (!runs.hidden) return load(pendingOffset ?? offset);
  }
  expand.addEventListener("click", () => {
    if (!isActive()) return;
    runs.hidden = !runs.hidden;
    if (runs.hidden) stopReading();
    expand.setAttribute("aria-expanded", String(!runs.hidden));
    update(value);
    return refreshRuns();
  });
  previous.addEventListener("click", () => load(Math.max(0, offset - PAGE_SIZE)));
  next.addEventListener("click", () => load(offset + PAGE_SIZE));
  reload.addEventListener("click", () => load());
  compare.addEventListener("click", () => {
    if (!isActive() || selected.size !== 2) return;
    const workspace = session.epoch;
    return compareAnalyses(...selected.values()).catch((error) => {
      if (isActive() && workspace === session.epoch) notice(error.message, true);
    });
  });
  rename.addEventListener("click", () => {
    if (!isActive()) return;
    if (!editor.hidden) return input.focus();
    editing++;
    editRevision = value.name_revision;
    originalName = value.display_name ?? null;
    input.value = value.display_name || "";
    nameStatus.textContent = "";
    editor.hidden = false;
    input.focus();
  });
  function closeEditor(restoreFocus) {
    setNameSaving(editor, editControls, false);
    editor.hidden = true;
    if (restoreFocus) (management.open ? rename : manage).focus();
  }
  cancel.addEventListener("click", () => {
    editing++;
    closeEditor(true);
  });
  editor.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (editor.hidden || save.disabled || !isActive()) return;
    let name;
    try { name = displayName(input.value, "experiment"); }
    catch (error) {
      nameStatus.textContent = error.message;
      input.focus();
      return;
    }
    const edit = editing;
    const workspace = session.epoch;
    const active = () => isActive() && workspace === session.epoch && edit === editing;
    const body = {display_name: name, expected_revision: editRevision};
    setNameSaving(editor, editControls, true);
    nameStatus.textContent = "Saving…";
    try {
      const saved = await session.json(`/api/v1/experiments/${value.snapshot_id}/name`, {method: "PATCH", body});
      if (!active()) return;
      if (saved.snapshot_id !== value.snapshot_id || saved.revision !== editRevision + Number(originalName !== name) ||
          saved.display_name !== body.display_name)
        throw new Error("The service did not confirm this name. Refresh the experiment history and try again.");
      update({...value, display_name: saved.display_name, name_revision: saved.revision});
      labelExperiments();
      closeEditor(editor.contains(document.activeElement));
      await refresh().catch((error) => {
        if (active()) notice(error.message, true);
      });
    } catch (error) {
      if (!active()) return;
      nameStatus.textContent = error.message;
      if (error.status === 409) {
        try {
          await refresh();
          if (active()) {
            editRevision = value.name_revision;
            originalName = value.display_name ?? null;
            nameStatus.textContent = "The name changed elsewhere. Review the current name above and save again.";
          }
        } catch (refreshError) {
          if (active()) nameStatus.textContent = refreshError.message;
        }
      }
    } finally {
      if (active() && !editor.hidden) {
        setNameSaving(editor, editControls, false);
        if (editor.contains(document.activeElement)) input.focus();
      }
    }
  });
  update(value);
  function forgetAnalysis(id) {
    const latest = value.latest_analysis?.analysis_id === id;
    if (!latest && !selected.has(id) && !items.some(item => item.analysis_id === id)) return;
    selected.delete(id);
    items = items.filter(item => item.analysis_id !== id);
    update({...value, latest_analysis: latest ? (!offset && items[0]) || null : value.latest_analysis,
      analysis_count: Math.max(0, value.analysis_count - 1),
      matching_analysis_count: Math.max(0, value.matching_analysis_count - 1)});
    labelExperiments();
    renderRuns();
  }
  return {node, update, get experiment() { return value; }, labelExperiment, observe, markSelected,
    focusAnalysis, refreshRuns, forgetAnalysis, stopReading};
}
