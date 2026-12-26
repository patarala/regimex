import {$, analysisStateLabel, element} from "./ui.js";
import {setText} from "./elements.js";
import {confirmsRun} from "./training-submission.js";
import {automaticRetryMessage, createBackoff, InvalidResponse, isTransientRequestError} from "./request-retry.js";
import {finished} from "./training-archive.js";
import {architectureName} from "./training-architectures.js";
import {datasetName} from "./training-data.js";
import {createPerformancePlot, duration, peakMemory, predictionLabel} from "./training-performance.js";

export const groupPath = id => "groups/" + encodeURIComponent(id);
export const groupRoute = id => "/api/v1/training-groups/" + encodeURIComponent(id);

export function verifyGroup(data, id, size) {
  const members = data?.items;
  if (data?.group_id !== id || !Array.isArray(members) || members.length < 2 ||
      (size && members.length !== size) || new Set(members.map(r => r?.run_id)).size !== members.length ||
      members.some((run, index) => {
        const membership = run?.training?.group;
        return !confirmsRun(run, "training") ||
          membership?.group_id !== id || membership.size !== members.length || membership.position !== index + 1;
      })) throw new InvalidResponse("The service did not confirm every run in the group.");
}

function createRow(run, selectable, updateLinks) {
  const row = element("tr"), name = element("th"), link = element("a");
  name.scope = "row";
  const identity = element("div");
  name.append(identity);
  link.dataset.workspaceLink = "";
  const number = run.training.group.position;
  const checkbox = element("input");
  if (selectable) {
    checkbox.type = "checkbox";
    checkbox.setAttribute("aria-label", "Compare run " + number);
    checkbox.addEventListener("change", updateLinks);
    identity.append(checkbox);
  }
  const description = element("div"), note = element("span", "", "hint");
  description.append(link, note);
  identity.append(description);
  row.append(name);
  function cell(label) {
    const node = element("td");
    node.dataset.label = label;
    row.append(node);
    return node;
  }
  const state = cell("Status"), score = cell("F1"), fit = cell("Fit time");
  const time = cell("Per 1k steps"), memory = cell("Peak memory");
  function refresh(item) {
    const model = architectureName(item.training.architecture_id, true);
    const threads = item.training.inference_runtime?.threads;
    setText(link, number + ". " + (item.display_name || model));
    setText(note, [item.display_name && model, threads && (threads + (threads === 1 ? " thread" : " threads"))]
      .filter(Boolean).join(" · "));
    setText(state, analysisStateLabel(item.job.state));
    const measured = item.output?.validation_segment_macro_f1;
    setText(score, Number.isFinite(measured) ? measured.toFixed(4) : "—");
    const stats = item.statistics;
    setText(fit, stats?.fit_seconds == null ? "—" : duration(stats.fit_seconds));
    setText(time, predictionLabel(stats) ?? "—");
    setText(memory, peakMemory(stats) ?? "—");
  }
  return {row, link, checkbox, id: run.run_id, refresh};
}

function groupTable(rows) {
  const table = element("table");
  table.append(element("caption", "Training group results", "visually-hidden"));
  const head = table.createTHead().insertRow();
  for (const label of ["Run", "Status", "F1", "Fit time", "Per 1k steps", "Peak memory"]) {
    const th = element("th", label);
    th.scope = "col";
    head.append(th);
  }
  table.createTBody().append(...rows.map(item => item.row));
  return table;
}

export function createTrainingGroup({readRecords, runPath, onStateChange}) {
  const panel = $("training-group"), context = $("training-group-context");
  const compare = $("training-group-compare"), results = $("training-group-runs");
  const status = $("training-group-error"), retry = $("training-group-retry");
  const plot = createPerformancePlot($("training-group-plot"));
  const pollInterval = 2500;
  const backoff = createBackoff(pollInterval);
  let id = null, rows = [], request = 0, states = null, timer = null;

  function updateLinks() {
    for (const item of rows) item.link.href = runPath(item.id);
    const pair = rows.length === 2 ? rows : rows.filter(item => item.checkbox.checked);
    for (const {checkbox} of rows) checkbox.disabled = pair.length === 2 && !checkbox.checked;
    compare.hidden = !rows.length;
    if (pair.length === 2) {
      compare.href = runPath("compare", undefined, pair.map(item => item.id));
      compare.removeAttribute("aria-disabled");
      setText(compare, "Compare runs");
    } else {
      compare.removeAttribute("href");
      compare.setAttribute("aria-disabled", "true");
      setText(compare, "Select two to compare");
    }
  }

  function render(items) {
    if (!rows.length) {
      rows = items.map(run => createRow(run, items.length > 2, updateLinks));
      results.replaceChildren(groupTable(rows));
      updateLinks();
    }
    if (rows.length !== items.length || rows.some((row, i) => row.id !== items[i].run_id))
      throw new InvalidResponse("The group changed unexpectedly. Reload the page to check it.");
    items.forEach((item, index) => rows[index].refresh(item));
    const done = items.filter(item => finished(item.job)).length;
    const hint = [datasetName(items[0].training.dataset_id), done + " of " + items.length + " finished"];
    if (items.some(item => item.statistics?.restored_steps)) hint.push("Fit time covers the last attempt");
    setText(context, hint.join(" · "));
    plot.show(items);
    const next = items.map(item => item.job.state).join(",");
    if (states && next !== states) void onStateChange();
    states = next;
    return done < items.length;
  }

  async function refresh() {
    clearTimeout(timer);
    if (!id) return;
    const stamp = ++request;
    retry.disabled = true;
    try {
      const data = await readRecords(groupRoute(id));
      if (stamp !== request) return;
      verifyGroup(data, id);
      const active = render(data.items);
      status.hidden = retry.hidden = true;
      backoff.reset();
      if (active && !document.hidden) timer = setTimeout(refresh, pollInterval);
    } catch (error) {
      if (stamp !== request) return;
      const again = isTransientRequestError(error);
      if ([401, 403, 404].includes(error.status)) clearResults();
      if (!rows.length) setText(context, "");
      status.hidden = false;
      setText(status, again ? automaticRetryMessage(error) : error.message);
      retry.hidden = again;
      if (again && !document.hidden) timer = setTimeout(refresh, backoff.next(error));
    } finally {
      if (stamp === request) retry.disabled = false;
    }
  }
  retry.addEventListener("click", refresh);
  function clearResults() {
    states = null;
    rows = [];
    plot.close();
    context.textContent = "";
    results.replaceChildren();
    compare.removeAttribute("href");
    compare.hidden = true;
  }
  function close() {
    request++;
    clearTimeout(timer);
    id = null;
    backoff.reset();
    clearResults();
    status.textContent = "";
    panel.hidden = retry.hidden = status.hidden = true;
  }
  function show(groupId) {
    id = groupId;
    panel.hidden = false;
    $("training-group-title").focus();
    setText(context, "Loading runs…");
    return refresh();
  }
  return {show, close, refresh, updateLinks};
}
