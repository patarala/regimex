import {jobStateLabel} from "./job-state.js";
import {$, bindTooltip, element, isPlainLinkClick, shortDate} from "./ui.js";
import {syncRows} from "./list-page.js";
import {shortId} from "./choices.js";
import {shortRecordId} from "./record-id.js";
import {architectureName} from "./training-architectures.js";
import {datasetName} from "./training-data.js";
import {isImported} from "./training-import.js";
import {parameterCountLabel} from "./training-size.js";
import {setAttribute, setText} from "./elements.js";

function historyEntry(run, view) {
  const {job, training, display_name, archived_at} = run;
  const {architecture_id, dataset_id} = training;
  const model = architectureName(architecture_id, true);
  const version = isImported(run) ? training.model_version_id : null;
  const datasetKey = version ? null : shortId(dataset_id);
  const name = display_name || version || model + " · " + datasetName(dataset_id);
  return {
    id: run.run_id,
    name,
    compactTitle: !display_name && datasetKey && datasetKey !== dataset_id
      ? {model, key: datasetKey} : null,
    created: job.created_at,
    date: shortDate(job.created_at, {compact: true}),
    state: version ? "imported" : job.state,
    archivedAt: archived_at,
    showArchiveIcon: view === "all" && Boolean(archived_at),
    architecture: architectureName(architecture_id),
    dataset: dataset_id,
    parameters: run.trainable_parameters,
    version,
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

function createRunInfo(item, link, id) {
  const button = element("button", "", "field-help-toggle training-run-info");
  button.type = "button";
  button.dataset.runInfo = id;
  const icon = element("span", "i");
  icon.setAttribute("aria-hidden", "true");
  button.append(icon);

  const note = element("div", "", "field-help run-info");
  note.id = "run-info-" + id;
  const model = element("div", "", "run-info-line");
  const architecture = element("strong");
  const size = element("span", "", "run-info-size");
  model.append(architecture, " ", size);
  const dataset = element("div", "", "run-info-line");
  const caption = element("span"), key = element("span", "", "run-info-dataset");
  dataset.append(caption, " ", key);
  const created = element("div"), archived = element("div");
  note.append(model, dataset, created, archived);
  item.append(button, note);
  bindTooltip(button, note, {trigger: link, beside: $("training-runs")});

  return (row, label) => {
    setAttribute(button, "aria-label", "Details for " + label);
    setText(architecture, row.architecture);
    setText(size, row.parameters == null ? "" : parameterCountLabel(row.parameters));
    setText(caption, row.version ? "Model version:" : "Dataset:");
    setText(key, row.version || row.dataset);
    setText(created, (row.version ? "Imported " : "Created ") + shortDate(row.created));
    setText(archived, row.archivedAt ? "Archived " + shortDate(row.archivedAt) : "");
  };
}

function rowLabels(row, rows) {
  const namesakes = rows.filter(other => other !== row && other.name === row.name);
  const sameTime = namesakes.filter(other => other.date === row.date);
  const suffix = sameTime.length ? "#" + shortRecordId(row.id, sameTime.map(other => other.id)) : "";
  const label = [row.name, namesakes.length ? row.date : "", suffix].filter(Boolean).join(" ");
  return {label, suffix};
}

export function createTrainingHistory({archive, runPath, chooseFromHistory}) {
  const list = $("training-runs");
  let records = new Map();

  function createRow(id) {
    const node = document.createElement("li");
    const link = element("a", "", "button quiet training-run-link");
    link.dataset.workspaceLink = "";
    link.dataset.runId = id;
    link.addEventListener("click", event => {
      if (!isPlainLinkClick(event)) return;
      event.preventDefault();
      // An access error can clear the highlight while the URL still points to this run.
      return chooseFromHistory(id);
    });
    const time = element("time"), state = element("span");
    const meta = element("span", "", "training-run-meta");
    const identifier = element("span", "", "training-run-id");
    meta.append(time, state);
    link.append(meta);
    node.append(link);
    const showInfo = createRunInfo(node, link, id);
    const check = archive.checkbox(id);
    let previous;

    function update(row, source, labels) {
      setAttribute(link, "href", runPath(id));
      if (!previous || previous.name !== row.name || previous.showArchiveIcon !== row.showArchiveIcon ||
          previous.compactTitle?.key !== row.compactTitle?.key) {
        if (previous) link.firstElementChild.replaceWith(historyTitle(row));
        else link.prepend(historyTitle(row));
      }
      previous = row;
      setText(time, row.date);
      setAttribute(time, "datetime", row.created);
      setText(state, row.state === "imported" ? "Imported" : jobStateLabel(row.state));
      setAttribute(state, "data-state", row.state);
      if (labels.suffix) {
        setText(identifier, labels.suffix);
        if (!identifier.parentNode) meta.append(identifier);
      } else identifier.remove();
      showInfo(row, labels.label);
      if (archive.selecting) {
        if (!check.node.parentNode) node.prepend(check.node);
        check.update(source, labels.label);
      } else check.node.remove();
    }
    return {node, link, update};
  }

  function markCurrent(id) {
    for (const [key, {link}] of records)
      setAttribute(link, "aria-current", key === id ? "page" : "false");
  }

  function render(listed, view, target) {
    const rows = Array.from(listed.values(), row => historyEntry(row, view));
    const next = new Map();
    for (const row of rows) {
      const record = records.get(row.id) ?? createRow(row.id);
      record.update(row, listed.get(row.id), rowLabels(row, rows));
      next.set(row.id, record);
    }
    records = next;
    syncRows(list, Array.from(records.values(), record => record.node));
    markCurrent(target);
  }

  function clear() {
    records.clear();
    list.replaceChildren();
  }

  return {render, markCurrent, clear};
}
