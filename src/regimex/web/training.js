import {$, analysisStateLabel, bindTooltip, element, isPlainLinkClick, launchSourceLabel, shortDate} from "./ui.js";
import {setText} from "./training-elements.js";
import {showTrainingActions} from "./training-evaluation.js";
import {createListSearch, markStale, validPage} from "./list-search.js";
import {createFinalBenchmark} from "./training-benchmark.js";
import {createTrainingMetrics} from "./training-metrics.js";
import {createTrainingAttempts} from "./training-attempts.js";
import {confirmsRun, createTrainingSubmissions} from "./training-submission.js";
import {checkSubmissionReady, labelSubmissions, recordSubmissionError} from "./submission-recovery.js";
import {createTrainingProgress} from "./training-progress.js";
import {createRunArchive, finished} from "./training-archive.js";
import {architectureName} from "./training-architectures.js";
import {createTrainingForm} from "./training-form.js";
import {datasetName} from "./training-data.js";
import {readTrainingRuns, renamedConfiguration, trainingRequestKey} from "./training-json.js";
import {createTrainingComparison} from "./training-comparison.js";
import {createTrainingGroup, groupPath, groupRoute, verifyGroup} from "./training-group.js";
import {peakMemory, predictionLabel, warmPredictionLabel} from "./training-performance.js";
import {createRunNameEditor} from "./training-name.js";
import {parameterCountLabel} from "./training-size.js";
import {queuedStageLabel} from "./queue-status.js";
import {automaticRetryMessage, isTransientRequestError} from "./request-retry.js";
import {importedFacts, isImported, showImportedResults, versionFacts} from "./training-import.js";
import {shortId} from "./choices.js";
import {shortRecordId} from "./record-id.js";
import {uuid} from "./workspace-location.js";

const api = "/api/v1/";
const pageSize = 12;
const submittingMessage = "Submitting training run…";
const openingMessage = "Loading training run…";
const inProgress = (job) => ["queued", "running", "cancel_requested"].includes(job.state);
const route = (id) => api + "training-runs/" + encodeURIComponent(id);

function currentEvaluation(rows) {
  // Actions are newest first. Older installations can have several successful evaluations.
  return rows.findLast(row => row.job.state === "succeeded") ||
    rows.findLast(row => inProgress(row.job)) || rows[0];
}

function duration(seconds) {
  if (seconds > 0 && seconds < 1) return "<1 s";
  const whole = Math.floor(seconds);
  if (whole < 60) return whole + " s";
  const minutes = Math.floor(whole / 60);
  if (minutes < 60) return minutes + " min " + whole % 60 + " s";
  return Math.floor(minutes / 60) + " h " + minutes % 60 + " min";
}

function showTiming(statistics) {
  $("training-timing").hidden = !statistics;
  if (!statistics) return;
  for (const [id, seconds] of [["training-elapsed", statistics.elapsed_seconds],
    ["training-queued", statistics.queued_seconds], ["training-running", statistics.running_seconds]]) {
    const value = $(id);
    value.parentElement.hidden = seconds == null;
    if (seconds != null) setText(value, duration(seconds));
  }
}

function runContext(row) {
  return [architectureName(row.training.architecture_id, true),
    row.trainable_parameters && parameterCountLabel(row.trainable_parameters),
    isImported(row) ? row.training.model_version_id : datasetName(row.training.dataset_id)].filter(Boolean).join(" · ");
}

const historyDateFormatters = new Map();
function historyDate(value) {
  const date = new Date(value);
  if (value == null || !Number.isFinite(date.getTime())) return "Unavailable";
  const includeYear = date.getFullYear() !== new Date().getFullYear();
  if (!historyDateFormatters.has(includeYear))
    historyDateFormatters.set(includeYear, new Intl.DateTimeFormat(undefined, {
      month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
      year: includeYear ? "numeric" : undefined,
    }));
  return historyDateFormatters.get(includeYear).format(date);
}

function historyEntry(row, view) {
  const {architecture_id, dataset_id} = row.training;
  const imported = isImported(row), model = architectureName(architecture_id, true);
  const key = imported ? null : shortId(dataset_id);
  return {
    id: row.run_id, name: row.display_name || (imported ? row.training.model_version_id : model + " · " + datasetName(dataset_id)),
    compactTitle: !imported && !row.display_name && key !== dataset_id ? {model, key} : null,
    created: row.job.created_at, date: historyDate(row.job.created_at), state: imported ? "imported" : row.job.state,
    archivedAt: row.archived_at, showArchiveIcon: view === "all" && Boolean(row.archived_at),
    architecture: architectureName(architecture_id), dataset: dataset_id, parameters: row.trainable_parameters,
    version: imported ? row.training.model_version_id : null,
  };
}

function historyTitle(row) {
  const heading = element("span", "", "training-run-title");
  if (row.showArchiveIcon) heading.append($("training-archive-icon").content.cloneNode(true));
  const title = element("strong");
  title.dir = "auto";
  if (row.compactTitle) {
    title.className = "training-dataset-title";
    title.append(row.compactTitle.model, element("span", " · Dataset ", "visually-hidden"),
      element("span", row.compactTitle.key, "training-dataset-key"));
  } else {
    const [first, ...parts] = row.name.split("_");
    title.append(first);
    for (const part of parts) title.append("_", document.createElement("wbr"), part);
  }
  heading.append(title);
  return heading;
}

function appendRunInfo(item, link, row, label) {
  const info = element("button", "", "field-help-toggle training-run-info");
  info.type = "button";
  info.dataset.runInfo = row.id;
  info.setAttribute("aria-label", "Details for " + label);
  const icon = element("span", "i");
  icon.setAttribute("aria-hidden", "true");
  info.append(icon);
  const note = element("div", "", "field-help run-info");
  const model = element("div", "", "run-info-line");
  model.append(element("strong", row.architecture));
  if (row.parameters != null) {
    model.append(" ", element("span", parameterCountLabel(row.parameters), "run-info-size"));
  }
  const dataset = element("div", "", "run-info-line");
  dataset.append(element("span", row.version ? "Model version:" : "Dataset:"), " ",
    element("span", row.version || row.dataset, "run-info-dataset"));
  note.append(model, dataset, element("div", (row.version ? "Imported " : "Created ") + shortDate(row.created)));
  if (row.archivedAt) note.append(element("div", "Archived " + shortDate(row.archivedAt)));
  note.id = "run-info-" + row.id;
  item.append(info, note);
  bindTooltip(info, note, {trigger: link, beside: $("training-runs")});
}

// Delayed list and detail responses can predate a rename or weight deletion.
function withSavedChanges(row, known) {
  if (known?.weights_deletion_id && !row.weights_deletion_id)
    row = {...row, weights_deletion_id: known.weights_deletion_id};
  if ((known?.name_revision ?? 0) > (row.name_revision ?? 0)) {
    row = {...row, display_name: known.display_name, name_revision: known.name_revision};
    if (row.configuration && !isImported(row)) row.configuration = renamedConfiguration(row.configuration, row.display_name);
  }
  return row;
}

export function createTraining({session, navigate, deletion, onPublication}) {
  let opened = false, epoch = 0, selection = 0, listRequest = 0;
  let offset = 0, timer = null, busy = false, pollRevision = 0;
  let run = null, evaluation = null, activeModel, chartRead = null;
  let verifyMetricsAfter = null;
  let pendingDownstream = false, retryDelay = 2500, target = null, openingRun = null;
  let renderedFacts = null;
  let renderedEvaluations = null;
  let draftRevision = 0, submittingDraft = null, acceptedDraftRun = null;
  let editedDraft = false;
  let draftRequests = new Map();
  const submissions = createTrainingSubmissions();
  let view = "active", listedView = null, listedOffset = 0, listedQuery = "", renderedRows = null;
  const search = createListSearch("training", () => {
    offset = 0;
    void list();
  });
  const filtersChanged = () => listedView !== view || listedQuery !== search.query;
  let listed = new Map(), preselectedRun = null;
  const form = createTrainingForm({session, eachPage, navigate, duration, onEdit: draftEdited,
    onError: error => submissionStatus(error.message, true), preparationPath(path) {
    const url = new URL(path, location.href);
    return runPath("new", view, [], url.searchParams.get("preparation"));
  }});
  let preparationId = null;
  const names = createRunNameEditor({session, getRun: () => run, applyName});
  const metrics = createTrainingAttempts(session, createTrainingMetrics());
  const progress = createTrainingProgress(session, metrics);
  const benchmark = createFinalBenchmark({session, action, refresh: refreshDetail});
  let comparedIds = [];
  const archive = createRunArchive({session, apply: setArchived, renderRows,
    compare: ids => navigate(runPath("compare", view, ids))});
  const runsToggle = $("training-runs-toggle");
  // Keep the search field and the current row available when a resize
  // switches to the collapsible history layout.
  $("training-history").addEventListener("focusin", () => runsToggle.setAttribute("aria-expanded", "true"));
  const newRun = $("training-new");
  function runPath(id, filter = view, ids = comparedIds, preparation = null) {
    const query = new URLSearchParams();
    if (filter !== "active") query.set("view", filter);
    if (id === "compare" && ids.length === 2) {
      query.set("left", ids[0]);
      query.set("right", ids[1]);
    }
    if (id === "new" && preparation) query.set("preparation", preparation);
    const subpath = id?.startsWith("groups/") ? id : encodeURIComponent(id);
    return "/training" + (id ? "/" + subpath : "") + (query.size ? "?" + query : "");
  }
  const comparison = createTrainingComparison({readRun, session, runPath, duration, onStateChange: list});
  const groupLink = $("training-group-link");
  const group = $("training-group") && createTrainingGroup({readRecords, runPath, duration, onStateChange: list});
  const pending = new Map();
  const isAdmin = () => session.value?.principal.role === "admin";
  const current = (stamp) => opened && stamp === epoch && isAdmin();
  const selected = (stamp) => opened && stamp === selection && isAdmin();

  async function readRecords(path, options) {
    const account = session.epoch;
    const response = await session.request(path, options);
    const text = await response.text();
    if (session.epoch !== account) throw new Error("The workspace changed. Refresh the page to continue.");
    return readTrainingRuns(text);
  }

  async function readRun(id, options) {
    const row = await readRecords(route(id), options);
    if (row.run_id !== id) throw new Error("The service returned a different training run. Refresh to try again.");
    return row;
  }

  function message(value = "", error = false, panel = $("training-notice")) {
    panel.textContent = value;
    panel.classList.toggle("error", error);
    panel.hidden = !value;
  }

  function submissionStatus(value = "", error = false) {
    const status = $("training-submit-status");
    message(value, error, status);
    if (error && $("training-json").getAttribute("aria-errormessage") === status.id)
      status.scrollIntoView({block: "start"});
  }

  function markCurrent(id) {
    for (const link of $("training-runs").querySelectorAll("[data-run-id]"))
      link.setAttribute("aria-current", link.dataset.runId === id ? "page" : "false");
  }

  function deselect() {
    selection++;
    clearTimeout(timer);
    submissionStatus();
    form.close();
    names.close();
    retryDelay = 2500;
    $("training-sync").hidden = true;
    $("training-metric-error").hidden = true;
    $("training-publish").hidden = $("training-delete-weights").hidden = true;
    $("training-deletion-receipt").hidden = true;
    $("training-run-details").open = false;
    markCurrent(null);
    run = evaluation = null;
    archive.showRun(null);
    activeModel = undefined;
    pendingDownstream = false;
    verifyMetricsAfter = null;
    stopCompletedMetrics();
    progress.stop();
    metrics.reset();
    comparison.close();
    group?.close();
    if (groupLink) {
      groupLink.hidden = true;
      groupLink.removeAttribute("href");
    }
    $("training-downstream").hidden = $("training-detail").hidden = true;
    for (const id of ["training-state", "training-stage", "training-settings",
      "training-publication"]) $(id).textContent = "";
    $("training-detail-title").textContent = "Run";
    hideMetricDownload();
    $("training-facts").replaceChildren();
    renderedFacts = null;
    renderedEvaluations = null;
    benchmark.reset();
    $("training-external-evaluations").hidden = true;
    $("training-imported-results").replaceChildren();
    $("training-import-data").removeAttribute("href");
    $("training-import-data").removeAttribute("download");
    $("training-import-data").hidden = true;
    showTiming(null);
    showTrainingActions($("training-actions"), [], session);
    showTrainingActions($("training-publications"), [], session);
  }

  function close() {
    epoch++;
    opened = false;
    target = null;
    listed.clear();
    preselectedRun = null;
    listedView = renderedRows = null;
    listedQuery = "";
    search.reset({keepQuery: true});
    archive.reset();
    busy = false;
    deselect();
    $("training").hidden = true;
    $("training-config").hidden = true;
    $("training-runs").replaceChildren();
    $("training-runs").setAttribute("aria-busy", "false");
    markStale($("training-runs"), false);
    message();
  }

  function reset() {
    close();
    search.reset();
    submittingDraft = acceptedDraftRun = null;
    discardDraft();
    pending.clear();
    $("training-unconfirmed").hidden = true;
    $("training-unconfirmed").replaceChildren();
    $("training-created").replaceChildren();
    $("open-training").hidden = true;
  }

  function reportIfCurrent(stamp, error) {
    if (current(stamp)) message(error.message, true);
  }

  function renderRows(reuse = false) {
    const focused = document.activeElement?.dataset;
    const page = [...listed.values()];
    const rows = page.map(row => historyEntry(row, listedView));
    archive.showPage(page, filtersChanged());
    const content = JSON.stringify([archive.selecting, rows]);
    if (reuse && renderedRows === content) return;
    renderedRows = content;
    $("training-runs").replaceChildren(...rows.map(row => {
      const item = document.createElement("li");
      const link = element("a", "", "button quiet training-run-link");
      link.href = runPath(row.id);
      link.dataset.workspaceLink = "";
      link.dataset.runId = row.id;
      link.setAttribute("aria-current", row.id === target ? "page" : "false");
      const time = element("time", row.date);
      time.dateTime = row.created;
      const namesakes = rows.filter(other => other !== row && other.name === row.name);
      const sameTime = namesakes.filter(other => other.date === row.date);
      link.append(historyTitle(row));
      const state = element("span", row.state === "imported" ? "Imported" : analysisStateLabel(row.state));
      state.dataset.state = row.state;
      const meta = element("span", "", "training-run-meta");
      meta.append(time, state);
      const suffix = sameTime.length ? "#" + shortRecordId(row.id, sameTime.map(other => other.id)) : "";
      if (suffix) meta.append(element("span", suffix, "training-run-id"));
      link.append(meta);
      link.addEventListener("click", event => {
        if (row.id === target && isPlainLinkClick(event)) {
          event.preventDefault();
          chooseFromHistory(row.id);
        }
      });
      const label = [row.name, namesakes.length ? row.date : "", suffix].filter(Boolean).join(" ");
      const check = archive.checkbox(listed.get(row.id), label);
      if (check) item.append(check);
      item.append(link);
      appendRunInfo(item, link, row, label);
      return item;
    }));
    if (focused?.runId || focused?.selectRun || focused?.runInfo)
      for (const control of $("training-runs").querySelectorAll("a, button, input"))
        if ((focused.runId && control.dataset.runId === focused.runId) ||
            (focused.selectRun && control.dataset.selectRun === focused.selectRun) ||
            (focused.runInfo && control.dataset.runInfo === focused.runInfo)) control.focus({preventScroll: true});
  }

  async function list(preselect = false, {fallback = Math.max(0, offset - pageSize), fromPager = false} = {}) {
    const stamp = epoch, request = ++listRequest;
    const valid = () => current(stamp) && request === listRequest;
    const history = $("training-runs"), empty = $("training-empty");
    const prev = $("training-prev"), next = $("training-next");
    history.setAttribute("aria-busy", "true");
    markStale(history, filtersChanged());
    prev.disabled = next.disabled = true;
    archive.showPage([...listed.values()], history.inert);
    if (history.inert) {
      empty.hidden = listed.size > 0;
      if (!listed.size) {
        empty.classList.remove("error");
        empty.textContent = "Loading run history…";
      }
    }
    let page;
    try {
      page = await readRecords(api + "training-runs?archive=" + view +
        "&limit=" + (pageSize + 1) + "&offset=" + offset + search.parameter);
      if (!validPage(page, pageSize + 1, offset, "run_id") ||
          page.items.some(row => !uuid.test(row.run_id) || row.job?.kind !== "training" || !row.training))
        throw new Error("The service returned an inconsistent run history page. Refresh to try again.");
    } catch (error) {
      if (valid()) {
        search.failed();
        history.setAttribute("aria-busy", "false");
        prev.disabled = next.disabled = history.inert;
        if (!history.inert) offset = listedOffset;
        // On a phone the pager can be several screens below the search field.
        if (fromPager) history.after(empty);
        else if (empty.previousElementSibling === history) history.before(empty);
        empty.textContent = (history.inert && listed.size ? "Showing previous results. " : "") + error.message;
        empty.classList.add("error");
        empty.hidden = false;
      }
      return;
    }
    if (!valid()) return;
    if (!page.items.length && offset > 0) {
      offset = fallback;
      return list(preselect, {fallback: 0, fromPager});
    }
    const rows = page.items.slice(0, pageSize).map(row =>
      withSavedChanges(row, run?.run_id === row.run_id ? run : listed.get(row.run_id)));
    listedView = view;
    listedOffset = offset;
    listedQuery = search.query;
    listed = new Map(rows.map(row => [row.run_id, row]));
    markStale(history, false);
    renderRows(true);
    history.setAttribute("aria-busy", "false");
    if (run && listed.has(run.run_id)) {
      const item = listed.get(run.run_id);
      const updated = withSavedChanges(run, item);
      if (updated !== run) {
        run = updated;
        showTitle();
        if (run.weights_deletion_id) showRemovedWeights();
      }
      if ((item.archived_at ?? null) !== (run.archived_at ?? null)) void refreshDetail();
    }
    empty.hidden = page.items.length !== 0;
    empty.classList.remove("error");
    empty.textContent = search.query ? "No matching runs."
      : {active: "No current runs.", archived: "No archived runs.", all: "No training runs yet."}[view];
    search.showPage(offset, rows.length, page.items.length > pageSize);
    prev.disabled = next.disabled = false;
    prev.hidden = offset === 0;
    next.hidden = page.items.length <= pageSize;
    if (preselect && target === null && rows.length && document.activeElement === $("training-title")) {
      // The list already returned the full record for the run it opens on entry.
      preselectedRun = rows[0];
      try { await navigate(runPath(rows[0].run_id), true); }
      finally { if (preselectedRun === rows[0]) preselectedRun = null; }
    }
  }

  // A network error can arrive after the server committed. Reuse that exact request's key.
  async function post(path, body, kind) {
    const request = JSON.stringify([path, trainingRequestKey(body)]);
    const key = pending.get(request) || crypto.randomUUID();
    pending.set(request, key);
    const result = await session.json(path, {method: "POST", body, headers: {"Idempotency-Key": key}});
    if (!confirmsRun(result, kind))
      throw new Error("The service did not confirm the " + kind + " request. Refresh this run before retrying.");
    if (pending.get(request) === key) pending.delete(request);
    return result;
  }

  function updateSubmissionControls() {
    // Navigation resets the page lock, but the same draft can still be awaiting a response.
    const locked = busy || submittingDraft === draftRevision;
    form.setBusy(locked);
    for (const button of $("training-unconfirmed").querySelectorAll("button"))
      button.disabled = locked;
  }

  function showUnconfirmed() {
    const container = $("training-unconfirmed");
    container.replaceChildren();
    const owner = session.value.principal.owner_id;
    const inFlight = submissions.inFlight(session.value);
    const records = submissions.entries(owner).filter(item => !inFlight.has(item.key));
    container.hidden = records.length === 0;
    if (records.length) {
      let hint = "A training request has no confirmation. Resume to open the run or submit it if the service never received it.";
      if (!submissions.persistsOnReload(owner)) hint += " Tab storage is unavailable. Resume before reloading.";
      container.append(element("p", hint));
    }
    const rows = labelSubmissions(records, request => request.runs ?
      "Group of " + request.runs.length + " runs" : request.display_name || request.architecture_id);
    for (const {record, label} of rows) {
      const button = element("button", "Resume submission · " + label, "quiet");
      button.type = "button";
      button.addEventListener("click", () => submitDraft(record));
      container.append(button);
      if (rows.length > 1 || JSON.parse(record.body).runs) {
        const review = element("details");
        const summary = element("summary", "Review settings");
        summary.setAttribute("aria-label", "Review settings for " + label);
        // The stored JSON retains numeric literals that a parse/serialize round trip can change.
        review.append(summary, element("pre", record.body));
        container.append(review);
      }
    }
    updateSubmissionControls();
  }

  async function eachPage(path, isCurrent, onFirstPage) {
    const rows = [], seen = new Set();
    const join = path.includes("?") ? "&" : "?";
    for (let offset = 0; isCurrent(); offset += 100) {
      const page = await session.json(path + join + "limit=100&offset=" + offset);
      if (!isCurrent()) break;
      if (!Array.isArray(page.items) || page.items.length > 100 || (page.offset != null && page.offset !== offset))
        throw new Error("The service returned an incomplete catalog page. Refresh to try again.");
      if (!offset) onFirstPage?.(page);
      const previousSize = seen.size;
      for (const row of page.items) {
        const id = row.run_id ?? row.reference_set_id ?? row.dataset_id ?? row.architecture_id;
        if (!id) throw new Error("A catalog entry is missing its identifier. Refresh to try again.");
        if (!seen.has(id)) rows.push(row);
        seen.add(id);
      }
      if (page.items.length < 100) break;
      if (seen.size === previousSize) throw new Error("The service repeated a catalog page. Refresh to try again.");
    }
    return rows;
  }

  function showTitle() {
    const context = runContext(run);
    const title = run.display_name || context;
    setText($("training-detail-title"), title);
    if (opened && target === run.run_id) document.title = title + " · Training · Regimex";
    const caption = $("training-created");
    const prefix = run.display_name ? context : "";
    const date = (isImported(run) ? "Imported " : "Created ") + shortDate(run.job.created_at);
    if (caption.lastElementChild?.dateTime !== run.job.created_at || caption.textContent !== prefix + date) {
      const created = element("time", date);
      created.dateTime = run.job.created_at;
      caption.replaceChildren(prefix, created);
    }
    $("training-archived").hidden = !run.archived_at;
    archive.showRun(run);
  }

  function applyName(id, name, revision) {
    const saved = {display_name: name, name_revision: revision};
    if (run?.run_id === id) {
      run = withSavedChanges(run, saved);
      showTitle();
      setText($("training-settings"), run.configuration);
    }
    if (listed.has(id)) {
      listed.set(id, withSavedChanges(listed.get(id), saved));
      renderRows();
    }
    if (opened && search.query) void list();
  }

  function showRemovedWeights() {
    $("training-downstream").hidden = false;
    $("training-evaluate").hidden = $("training-publish").hidden = $("training-delete-weights").hidden = true;
    $("training-final-next").hidden = true;
    $("training-deletion-receipt").hidden = false;
    $("training-publication").textContent = "Model weights removed. This version can no longer be evaluated or published.";
    $("training-publication").hidden = false;
  }

  function weightsRemoved(runId, deletionId) {
    const saved = {weights_deletion_id: deletionId};
    if (listed.has(runId)) listed.set(runId, withSavedChanges(listed.get(runId), saved));
    if (run?.run_id === runId) {
      run = withSavedChanges(run, saved);
      showRemovedWeights();
    }
    if (opened) void reloadArchivedRuns([runId]);
  }

  async function reloadArchivedRuns(ids) {
    const detail = ids.includes(target) ? refreshDetail() : null;
    await Promise.all([detail, list()]);
  }

  function refreshDetail({forceMetrics = false} = {}) {
    benchmark.invalidate();
    if (target === "compare") return comparison.refresh();
    if (target?.startsWith("groups/")) return group?.refresh();
    if (run) {
      // Check for new evidence on return, but let a pending history finish.
      if (forceMetrics || chartRead?.done) stopCompletedMetrics();
      return refresh(selection);
    }
    if (target && target !== "new") {
      // Supersede a detail request started before the mutation was acknowledged.
      return loadRun(target, ++selection);
    }
  }

  async function setArchived(ids, archived) {
    const account = session.epoch, workspace = epoch;
    let saved = false;
    try {
      const response = await session.request(api + "training-runs/archive", {method: "PATCH", body: {run_ids: ids, archived}});
      if (response.status !== 204) throw new Error("The service did not confirm the archive update. Refresh the run history.");
      saved = true;
      if (current(workspace))
        message(ids.length + (ids.length === 1 ? " run " : " runs ") + (archived ? "archived." : "restored."));
    } catch (error) {
      reportIfCurrent(workspace, error);
    }
    // A lost confirmation can follow a committed change. Read the current
    // view rather than guessing which rows still belong in it.
    if (opened && session.epoch === account) await reloadArchivedRuns(ids);
    return saved;
  }

  function facts() {
    const spec = run.training;
    if (groupLink) groupLink.hidden = !spec.group;
    if (spec.group && groupLink) {
      groupLink.href = runPath(groupPath(spec.group.group_id));
      setText(groupLink, "View group · Run " + spec.group.position + " of " + spec.group.size);
    }
    $("training-selection-protocol").hidden = !spec.selection_protocol || run.job.state === "succeeded";
    const stats = run.statistics;
    showTitle();
    const imported = isImported(run);
    setText($("training-actions-title"), imported ? "Default model" : "Model evaluation");
    $("training-validation-results").hidden = imported;
    if (run.weights_deletion_id) showRemovedWeights();
    setText($("training-state"), imported ? "Imported" : analysisStateLabel(run.job.state));
    $("training-state").dataset.state = imported ? "imported" : run.job.state;
    $("training-copy-run").hidden = imported;
    setText($("training-details-label"), imported ? "Bundle, weights and settings" : "Run details and settings");
    showTiming(imported ? null : stats);
    const entries = imported ? importedFacts(run) : [["Run", run.run_id], ["Dataset", spec.dataset_id],
      ["Analysis profile", spec.analysis_profile_id],
      ["Selection benchmark", spec.benchmark_selection_id], ["Model version", spec.model_version_id],
      ...versionFacts([run])];
    entries.unshift([imported ? "Imported via" : "Started via", launchSourceLabel(run.job.launch_source)]);
    if (!imported && run.job.attempt > 0) entries.push(["Attempts", String(run.job.attempt)]);
    if (stats?.restored_steps) {
      const step = spec.policy?.budget === "updates" ? "update" : "epoch";
      entries.push(["Restored progress", `${stats.restored_steps.toLocaleString()} ${step}${stats.restored_steps === 1 ? "" : "s"}`]);
    }
    if (stats?.fit_seconds != null)
      entries.push([stats.restored_steps ? "Final attempt fit time" : "Model fit time", duration(stats.fit_seconds)]);
    if (stats?.train_rows != null) entries.push(["Training rows", stats.train_rows.toLocaleString()]);
    if (stats?.validation_rows != null) entries.push(["Validation rows", stats.validation_rows.toLocaleString()]);
    if (predictionLabel(stats))
      entries.push(["Prediction per 1,000 validation steps", predictionLabel(stats)]);
    const warm = !imported && warmPredictionLabel(stats);
    if (warm) entries.push(["Warm inference", warm]);
    if (stats?.peak_rss_bytes) entries.push(["Peak worker memory", peakMemory(stats)]);
    if (run.archived_at) entries.push(["Archived", shortDate(run.archived_at)]);
    const content = JSON.stringify(entries);
    if (content !== renderedFacts) {
      $("training-facts").replaceChildren(...entries.flatMap(([key, value]) => [element("dt", key), element("dd", value || "—")]));
      renderedFacts = content;
    }
    setText($("training-settings"), run.configuration || "");
    $("training-settings").hidden = !run.configuration;
    const record = $("training-import-data");
    record.hidden = !imported;
    if (imported) {
      record.href = route(run.run_id);
      record.download = "import-" + run.run_id + ".json";
    }
    const evidence = imported ? spec : run;
    const results = evidence.external_evaluations || [], latency = evidence.external_latency;
    const currentResults = JSON.stringify([results, latency]);
    if (currentResults !== renderedEvaluations) {
      showImportedResults($("training-imported-results"), results, latency);
      $("training-external-evaluations").hidden = !results.length && !latency;
      renderedEvaluations = currentResults;
    }
    const stages = {
      starting: "Preparing training.", loading: "Loading training data.",
      "administrative-computation": "Training the model.", committing: "Saving the model and metrics.",
    };
    let status = run.job.failure?.message || "";
    if (run.job.state === "cancel_requested") status = "Cancellation requested.";
    else if (run.job.state === "queued") status = queuedStageLabel(run.job.stage, "Waiting for a worker") + ".";
    else if (run.job.state === "running") {
      status = stages[run.job.stage] || "Training the model.";
      if (run.job.attempt > 1) status += " Attempt " + run.job.attempt + " of " + run.job.max_attempts + ".";
    }
    if ($("training-stage").textContent !== status) $("training-stage").textContent = status;
    $("training-stage").hidden = !status;
    $("training-cancel").hidden = !["running", "queued"].includes(run.job.state);
    $("training-cancel").disabled = busy;
    $("training-detail").hidden = false;
  }

  async function downstream(valid) {
    const imported = isImported(run);
    const path = route(run.run_id) + "/actions" + (imported ? "" : "?include_final=true");
    const rows = await eachPage(path, valid);
    if (!valid()) return false;
    // The run and its actions have confirmed access. A slow benchmark is independent.
    if (verifyMetricsAfter !== null && pollRevision > verifyMetricsAfter) {
      verifyMetricsAfter = null;
      chartRead?.resume?.();
    }
    const attempts = rows.filter(row => row.job.kind === "evaluation");
    const validation = currentEvaluation(attempts.filter(row => !row.final_benchmark_id));
    const final = currentEvaluation(attempts.filter(row => row.final_benchmark_id &&
      row.final_benchmark_id === run.training.benchmark_selection_id));
    const publications = rows.filter(row => row.job.kind === "publication");
    evaluation = validation?.job.state === "succeeded" ? validation : null;
    showTrainingActions($("training-actions"), validation && !imported ? [validation] : [], session);
    showTrainingActions($("training-publications"), publications, session);
    $("training-downstream").hidden = false;
    pendingDownstream = !run.weights_deletion_id &&
      [validation, final, ...publications].some(row => row && inProgress(row.job));
    const finalView = benchmark.show(run, final, valid, {pending: pendingDownstream});
    if (run.weights_deletion_id) {
      showRemovedWeights();
      await finalView;
      return false;
    }
    const evaluate = $("training-evaluate");
    evaluate.hidden = Boolean(validation && (validation.job.state === "succeeded" || inProgress(validation.job)));
    evaluate.textContent = validation ? "Retry evaluation" : "Evaluate model";
    evaluate.disabled = busy || pendingDownstream;
    // The catalog controls only publication and removal. Neither is available
    // while an evaluation or publication is pending.
    $("training-publish").disabled = $("training-delete-weights").disabled = true;
    $("training-deletion-receipt").hidden = true;
    $("training-final-next").disabled = busy || pendingDownstream;
    if (pendingDownstream) {
      $("training-delete-weights").hidden = $("training-publication").hidden = true;
      await finalView;
      return true;
    }
    // A duplicate evaluation can still hold the weights after the selected
    // evaluation succeeds. Keep publication usable while waiting for release.
    const pendingDuplicate = attempts.some(row => inProgress(row.job));
    const published = publications.some(row => row.job.state === "succeeded");
    await Promise.all([finalView, publicationControls(valid, validation, pendingDuplicate || published)]);
    return pendingDuplicate && !published;
  }

  async function publicationControls(valid, validation, retained) {
    const models = await session.json(api + "models?published_only=true&limit=1");
    if (!valid() || run.weights_deletion_id) return;
    const current = models?.active_model_version_id;
    if (current !== null && (typeof current !== "string" || !current)) {
      activeModel = undefined;
      $("training-publish").hidden = $("training-delete-weights").hidden = $("training-publication").hidden = true;
      throw new Error("The service did not identify the current default model. Refresh this run.");
    }
    const newlyActive = activeModel !== undefined && activeModel !== current && current === run.training.model_version_id;
    activeModel = current;
    if (newlyActive) void onPublication();
    const imported = isImported(run);
    const eligible = imported ? run.training.weights && run.output?.bundle_sha256 : evaluation;
    $("training-publish").hidden = !eligible || activeModel === run.training.model_version_id;
    $("training-delete-weights").hidden = activeModel === run.training.model_version_id || retained;
    $("training-publish").disabled = $("training-delete-weights").disabled = busy;
    let nextStep = "";
    if (activeModel === run.training.model_version_id) nextStep = "New analyses use this model by default.";
    else if (imported) nextStep = "Use the weights registered with this run for new analyses.";
    else if (!validation) nextStep = "Evaluate the saved model before making it the default for new analyses.";
    $("training-publication").textContent = nextStep;
    $("training-publication").hidden = !nextStep;
  }

  function lostRunAccess(error) {
    deselect();
    // An action on the previous selection will skip its usual unlock.
    if (busy) lock(false);
    message(error.message, true);
    void list();
  }

  function hideMetricDownload() {
    const link = $("training-metric-data");
    link.removeAttribute("href");
    link.removeAttribute("download");
    link.hidden = true;
  }

  function stopCompletedMetrics() {
    if (!chartRead) return;
    clearTimeout(chartRead.timer);
    chartRead.request.abort();
    chartRead.resume?.();
    chartRead = null;
  }

  // Hold a late response even during the short delay before the return refresh.
  function pauseCompletedMetrics() {
    if (run) verifyMetricsAfter = pollRevision;
  }
  window.addEventListener("focus", pauseCompletedMetrics);
  document.addEventListener("visibilitychange", pauseCompletedMetrics);

  // A verified history can take longer than several evaluation or publication polls.
  // Keep one read (including retries) for this selection until an explicit refresh.
  function completedMetrics(stamp) {
    const id = run.run_id, model = run.training.model_version_id;
    if (chartRead?.id === id && chartRead.model === model) return;
    stopCompletedMetrics();
    const account = session.epoch, path = route(id) + "/metrics";
    const state = {id, model, request: new AbortController(), timer: null, done: false, resume: null};
    chartRead = state;
    const valid = () => chartRead === state && selected(stamp) && session.epoch === account &&
      run?.run_id === id && run.job.state === "succeeded" &&
      run.training.model_version_id === model;
    let delay = 2500;

    async function waitForAccess() {
      while (valid() && (document.hidden || verifyMetricsAfter !== null))
        await new Promise(resolve => { state.resume = resolve; });
    }

    async function load() {
      // Fetch alongside the actions, but do not start a background retry while away.
      if (state.timer !== null) await waitForAccess();
      if (!valid()) return;
      try {
        const result = await session.json(path, {signal: state.request.signal});
        await waitForAccess();
        if (!valid()) return;
        if (result.model_version_id != null && result.model_version_id !== model)
          throw new Error("The returned training metrics belong to a different model. Refresh this run.");
        const policy = isImported(run) ? run.training.configuration?.training_policy : run.training.policy;
        metrics.show(result.history, result, policy, run.training.architecture_id);
        const link = $("training-metric-data");
        link.href = path;
        link.download = "training-" + id + "-metrics.json";
        link.hidden = false;
        $("training-metric-error").hidden = true;
        state.done = true;
      } catch (error) {
        if (!valid()) return;
        if (error.status === 403) return lostRunAccess(error);
        await waitForAccess();
        if (!valid()) return;
        // An older run can outlive its metrics. Keep the rest of the run usable.
        if (error.status === 404) {
          metrics.clear();
          hideMetricDownload();
        }
        const retry = isTransientRequestError(error);
        state.done = !retry;
        const detail = retry ? automaticRetryMessage(error) : error.message;
        message("Could not load training metrics. " + detail, !retry, $("training-metric-error"));
        if (retry) {
          state.timer = setTimeout(load, Math.max(delay, error.retryAfter || 0));
          delay = Math.min(delay * 2, 30000);
        }
      }
    }
    void load();
  }

  function handleRunReadError(error, retry) {
    if (!isTransientRequestError(error)) {
      $("training-sync").hidden = true;
      message(error.message, true);
      return;
    }
    $("training-sync").textContent = automaticRetryMessage(error);
    $("training-sync").hidden = false;
    timer = setTimeout(retry, Math.max(retryDelay, error.retryAfter || 0));
    retryDelay = Math.min(retryDelay * 2, 30000);
  }

  async function refresh(stamp, fetchRun = true) {
    if (document.hidden || !selected(stamp) || !run || busy) return;
    clearTimeout(timer);
    const revision = ++pollRevision;
    const valid = () => !document.hidden && selected(stamp) && pollRevision === revision;
    const before = run.job.state;
    try {
      if (fetchRun) {
        const next = await readRun(run.run_id);
        if (!valid()) return;
        if (next.name_revision > run.name_revision) applyName(run.run_id, next.display_name, next.name_revision);
        run = withSavedChanges(next, run);
      }
      facts();
      if (run.job.state !== before) void list();
      let waiting = inProgress(run.job);
      metrics.follow(route(run.run_id) + "/attempts", run.job, run.training.policy);
      if (["running", "cancel_requested"].includes(run.job.state)) {
        // A slow history page must not delay cancellation or completion updates.
        void progress.poll(route(run.run_id) + "/progress", run.job.attempt, run.training.policy);
      } else {
        progress.stop();
        if (run.job.state !== "succeeded") metrics.clear();
      }
      if (run.job.state === "succeeded") {
        completedMetrics(stamp);
        waiting = await downstream(valid);
      } else stopCompletedMetrics();
      if (!valid()) return;
      $("training-sync").hidden = true;
      retryDelay = 2500;
      if (waiting) timer = setTimeout(() => refresh(stamp), 2500);
    } catch (error) {
      if (!valid()) return;
      if (error.status === 403 || error.status === 404) return lostRunAccess(error);
      handleRunReadError(error, () => refresh(stamp));
    }
  }

  async function show(id = null, filter = "active", ids = [], preparation = null) {
    if (!isAdmin()) return;
    if (id === "new" && acceptedDraftRun) {
      const accepted = acceptedDraftRun;
      acceptedDraftRun = null;
      return navigate(runPath(accepted, filter), true);
    }
    const entering = !opened;
    const viewChanged = filter !== view;
    const preparationChanged = id === "new" && preparation !== preparationId;
    preparationId = preparation;
    newRun.hidden = id === "new" && !preparationId && submittingDraft !== draftRevision;
    if (!entering && id === target && preparationChanged) form.selectPreparation(preparation);
    const pairChanged = id === "compare" && ids.join() !== comparedIds.join();
    comparedIds = id === "compare" ? ids : [];
    const filterFocused = document.activeElement === $("training-history-view");
    if (entering) {
      opened = true;
      epoch++;
      $("training").hidden = false;
    } else if (id === target && !viewChanged && !pairChanged) return;
    if (entering || viewChanged) {
      view = filter;
      updateNewRunLink();
      // The same rows can remain mounted when switching between Current and All.
      for (const link of $("training-runs").querySelectorAll("[data-run-id]"))
        link.href = runPath(link.dataset.runId);
      $("training-history-view").value = view;
      offset = 0;
      archive.reset();
      if (entering) $("training-empty").hidden = $("training-prev").hidden = $("training-next").hidden = true;
    }
    if (!entering && id === target && !pairChanged) {
      if (id === "compare") comparison.updateHeadings();
      if (id?.startsWith("groups/")) group?.updateLinks();
      if (run?.training.group && groupLink) groupLink.href = runPath(groupPath(run.training.group.group_id));
      if (id === "new") form.updatePreparationLinks();
      void list();
      return;
    }
    if (!entering) deletion.close();
    target = id;
    runsToggle.setAttribute("aria-expanded", String(id === null));
    deselect();
    lock(false);
    message();
    if (entering || viewChanged || id === null) void list(entering && id === null);
    if (id === null) {
      if (!filterFocused) $("training-title").focus();
      return;
    }
    if (id === "new") {
      if (submittingDraft === draftRevision) submissionStatus(submittingMessage);
      void form.open(preparationId);
      $("training-config-title").focus();
      return;
    }
    if (id === "compare") return comparison.show(comparedIds);
    if (id.startsWith("groups/")) {
      if (!group) return window.location.assign(runPath(id));
      return group.show(id.slice(7));
    }
    markCurrent(id);
    return loadRun(id, selection, listed.get(id), !filterFocused);
  }

  async function loadRun(id, stamp, cached, focus = false) {
    if (document.hidden || !selected(stamp)) return;
    clearTimeout(timer);
    const opening = {stamp, previousFocus: focus ? document.activeElement : null};
    if (!cached) {
      openingRun = opening;
      message(openingMessage);
    }
    try {
      const row = cached || await readRun(id);
      if (!selected(stamp)) return;
      $("training-sync").hidden = true;
      retryDelay = 2500;
      const entry = listed.get(id);
      run = withSavedChanges(row, entry);
      if (entry && row.name_revision > entry.name_revision) {
        listed.set(id, withSavedChanges(entry, row));
        renderRows(true);
      }
      const recheckRun = Boolean(cached && cached !== preselectedRun && finished(row.job));
      if (recheckRun) facts();
      void refresh(stamp, recheckRun);
      if (opening.previousFocus && document.activeElement === opening.previousFocus)
        $("training-detail-title").focus();
    } catch (error) {
      if (selected(stamp)) handleRunReadError(error, () => loadRun(id, stamp));
    } finally {
      if (openingRun === opening) {
        openingRun = null;
        if (selected(stamp) && $("training-notice").textContent === openingMessage) message();
      }
    }
  }

  function updateNewRunLink() {
    if (busy) {
      newRun.removeAttribute("href");
      newRun.setAttribute("aria-disabled", "true");
    } else {
      newRun.href = runPath("new");
      newRun.removeAttribute("aria-disabled");
    }
  }

  function lock(locked) {
    busy = locked;
    if (locked) {
      clearTimeout(timer);
      pollRevision++;
    }
    updateNewRunLink();
    for (const id of ["training-refresh", "training-cancel", "training-copy-run"])
      $(id).disabled = locked;
    $("training-evaluate").disabled = $("training-publish").disabled =
      $("training-final-next").disabled = $("training-delete-weights").disabled = locked || pendingDownstream;
    if (opened && target === "new") showUnconfirmed();
    else updateSubmissionControls();
  }

  async function action(work, onError) {
    if (!opened || busy) return;
    const stamp = selection;
    lock(true);
    message();
    try { await work(stamp); }
    catch (error) {
      if (onError) onError(error);
      else if (selected(stamp)) message(error.message, true);
    }
    finally { if (selected(stamp)) { lock(false); if (run) void refresh(selection); } }
  }

  function chooseFromHistory(id) {
    if (id !== target) return navigate(runPath(id));
    runsToggle.setAttribute("aria-expanded", "false");
    // A failed bookmark still matches this link. Verify access again before showing the run.
    if (id !== "new" && !run) {
      $("training-title").focus();
      if (openingRun?.stamp === selection) {
        openingRun.previousFocus = document.activeElement;
        return;
      }
      return loadRun(id, selection, null, true);
    }
    $(id === "new" ? "training-config-title" : "training-detail-title").focus();
  }
  runsToggle.addEventListener("click", () => {
    runsToggle.setAttribute("aria-expanded", String(runsToggle.getAttribute("aria-expanded") !== "true"));
  });
  $("training-history-view").addEventListener("change", event => {
    void navigate(runPath(target, event.target.value, comparedIds, preparationId));
  });
  function discardDraft() {
    submissionStatus();
    draftRequests = new Map();
    draftRevision++;
    editedDraft = false;
    form.discard();
  }
  newRun.addEventListener("click", event => {
    if (!isPlainLinkClick(event)) return;
    event.preventDefault();
    if (busy) return;
    if (submittingDraft === draftRevision) {
      discardDraft();
      if (target === "new") {
        newRun.hidden = !preparationId;
        updateSubmissionControls();
        void form.open();
      }
    }
    acceptedDraftRun = null;
    if (target === "new" && preparationId) {
      $("training-config-title").focus();
      return navigate(runPath("new"));
    }
    chooseFromHistory("new");
  });
  $("training-copy-run").addEventListener("click", () => {
    if (!run || busy || isImported(run)) return;
    if (editedDraft && !window.confirm("Replace your unfinished training draft with settings from this run?")) return;
    discardDraft();
    acceptedDraftRun = null;
    form.useSavedRun(run.configuration);
    chooseFromHistory("new");
  });
  function draftEdited() {
    submissionStatus();
    draftRevision++;
    if (target === "new" && !preparationId) newRun.hidden = true;
    editedDraft = true;
    updateSubmissionControls();
  }
  $("training-form").addEventListener("input", draftEdited);
  $("training-form").addEventListener("change", draftEdited);
  function submitDraft(saved) {
    const revision = draftRevision;
    if (submittingDraft === revision) return;
    const draftIsOpen = () => opened && target === "new" && draftRevision === revision;
    return action(async () => {
      const account = session.value, owner = account.principal.owner_id;
      const inFlight = submissions.inFlight(account);
      const body = saved?.body ?? form.payload(), fingerprint = trainingRequestKey(body);
      const submission = submissions.begin(owner, body, saved?.key ?? draftRequests.get(fingerprint), inFlight);
      // Resuming an earlier request must not claim the key of the draft currently in the editor.
      if (!saved) draftRequests.set(fingerprint, submission.key);
      checkSubmissionReady(submission);
      inFlight.add(submission.key);
      submittingDraft = revision;
      submissionStatus(submittingMessage);
      const members = JSON.parse(submission.body).runs;
      const destination = members ? groupPath(submission.key) : null;
      let record;
      try {
        if (members) {
          record = await readRecords(groupRoute(submission.key), {method: "PUT", body: submission.body});
          verifyGroup(record, submission.key, members.length);
        } else {
          record = await readRecords(api + "training-runs", {
            method: "POST", body: submission.body, headers: {"Idempotency-Key": submission.key},
          });
          if (!confirmsRun(record, "training"))
            throw new Error("The service did not confirm the training run.");
        }
        submissions.confirm(owner, submission.key);
        if (saved && draftRequests.get(fingerprint) === submission.key) draftRequests.delete(fingerprint);
      } catch (error) {
        recordSubmissionError(submissions, owner, submission, error);
        throw error;
      } finally {
        inFlight.delete(submission.key);
        if (draftIsOpen()) submissionStatus();
        if (submittingDraft === revision) {
          submittingDraft = null;
          if (target === "new" && !preparationId) newRun.hidden = true;
        }
        if (opened && target === "new" && session.value === account) showUnconfirmed();
      }
      if (revision !== draftRevision) {
        if (opened) void list();
        return;
      }
      if (!saved || !editedDraft) discardDraft();
      if (!opened || target !== "new") {
        // Back to the submitted form should open the accepted run. A new draft starts separately.
        if (!saved || !editedDraft) acceptedDraftRun = destination || record.run_id;
        if (opened) void list();
        return;
      }
      offset = 0;
      search.reset();
      for (const row of members ? record.items : [record]) listed.set(row.run_id, row);
      const path = runPath(destination || record.run_id, "active");
      if (destination && !group) return window.location.assign(path);
      navigate(path, true);
      void list();
    }, error => {
      if (!draftIsOpen()) return;
      submissionStatus(error.message, true);
      if ([document.body, $("training-submit")].includes(document.activeElement))
        $("training-submit-status").focus();
    });
  }
  $("training-form").addEventListener("submit", event => {
    event.preventDefault();
    if (!$("training-submit").disabled) void submitDraft();
  });
  $("training-cancel").addEventListener("click", () => action(async stamp => {
    const id = run.run_id;
    const job = await session.json(api + "jobs/" + encodeURIComponent(id) + "/cancel", {method: "POST"});
    if ((job.operation_id != null && job.operation_id !== id) || (job.resource_id != null && job.resource_id !== id) ||
        job.kind !== "training" || !["cancel_requested", "succeeded", "failed", "cancelled"].includes(job.state))
      throw new Error("The service did not confirm the cancellation state for this run. Refresh its status.");
    if (selected(stamp)) {
      run = {...run, job};
      facts();
      void list();
    }
  }));
  $("training-evaluate").addEventListener("click", () => action(async stamp => {
    if (!run || isImported(run) || run.weights_deletion_id) return;
    const spec = run.training;
    await post(api + "evaluations", {model_version_id: spec.model_version_id, dataset_id: spec.dataset_id,
      reference_set_id: spec.validation_reference_set_id, partition: "validation"}, "evaluation");
    if (selected(stamp)) pendingDownstream = true;
  }));
  $("training-publish").addEventListener("click", () => {
    if (!opened || busy || !run || run.weights_deletion_id || activeModel === undefined || pendingDownstream) return;
    const imported = isImported(run), id = run.training.model_version_id;
    if (imported ? !run.training.weights || !run.output?.bundle_sha256 : !evaluation) return;
    const confirmation = "Use " + (imported ? "imported model " : "") + id + " as the default for new analyses?" +
      (activeModel ? "\nThis replaces " + activeModel + "." : "");
    if (!window.confirm(confirmation)) return;
    return action(async stamp => {
      const evidence = imported ? {imported_training_run_id: run.run_id} : {evaluation_run_id: evaluation.run_id};
      await post(api + "models/publish?" + new URLSearchParams({model_version_id: id}),
        {...evidence, expected_previous: activeModel}, "publication");
      if (selected(stamp)) {
        pendingDownstream = true;
        message("Publication queued.");
      }
    });
  });
  $("training-delete-weights").addEventListener("click", () => {
    if (run && !run.weights_deletion_id)
      void deletion.open("model_weights", run.run_id, run.display_name || run.training.model_version_id,
        {archived: Boolean(run.archived_at)});
  });
  $("training-deletion-receipt").addEventListener("click", () => {
    if (run?.weights_deletion_id)
      void deletion.showReceipt("model_weights", run.run_id, run.weights_deletion_id, run.display_name || run.training.model_version_id);
  });
  for (const [id, delta] of [["training-prev", -pageSize], ["training-next", pageSize], ["training-refresh", 0]])
    $(id).addEventListener("click", () => {
      offset = Math.max(0, offset + delta);
      message();
      void list(false, {fromPager: true});
      if (!delta) void refreshDetail({forceMetrics: true});
    });

  function refreshAfterReturn() {
    if (!opened) return;
    void list();
    if (target && target !== "new") void refreshDetail();
  }

  return {close, reset, show, weightsRemoved, refreshAfterReturn};
}
