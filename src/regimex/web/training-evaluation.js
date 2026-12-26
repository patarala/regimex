import {analysisStateLabel, element, launchSourceLabel, shortDate} from "./ui.js";
import * as trainingJSON from "./training-json.js";
import {confirmsRun} from "./training-submission.js";
import {InvalidResponse} from "./request-retry.js";
import {validationExample} from "./training-validation-example.js";
import {calibrationDetails, reviewExplorer} from "./training-interval-review.js";

const number = new Intl.NumberFormat(undefined, {maximumFractionDigits: 5});
const small = new Intl.NumberFormat(undefined, {notation: "scientific", maximumSignificantDigits: 3});
const percent = new Intl.NumberFormat(undefined, {style: "percent", maximumFractionDigits: 1});

export const inProgress = job => ["queued", "running", "cancel_requested"].includes(job.state);

function currentEvaluation(rows) {
  // Publication uses the earliest success. The API lists actions newest first.
  return rows.findLast(row => row.job.state === "succeeded") ||
    rows.findLast(row => inProgress(row.job)) || rows[0];
}

export function selectTrainingActions(rows, run) {
  const {model_version_id: model, benchmark_selection_id: benchmark} = run.training;
  const validation = [], final = [], publications = [];
  for (const row of rows) {
    const kind = row.job?.kind;
    if ((kind !== "evaluation" && kind !== "publication") || !confirmsRun(row, kind) ||
        (row.job.model && row.job.model.model_version_id !== model) ||
        (row.output?.model_version_id != null && row.output.model_version_id !== model))
      throw new InvalidResponse("The service returned a mismatched evaluation or publication.");
    if (kind === "publication") publications.push(row);
    else if (!row.final_benchmark_id) validation.push(row);
    else if (row.final_benchmark_id === benchmark) final.push(row);
    else throw new InvalidResponse("The service returned a result for a different benchmark.");
  }
  return {
    validation: currentEvaluation(validation), final: currentEvaluation(final), publications,
    pendingEvaluation: [...validation, ...final].some(row => inProgress(row.job)),
  };
}

function quantity(value, singular, plural) {
  if (!Number.isInteger(value)) return null;
  return number.format(value) + " " + (value === 1 ? singular : plural);
}

function reading(value) {
  if (!Number.isFinite(value)) return "Unavailable";
  if (value < 1 && value >= 0.999995) return value.toLocaleString(undefined, {maximumFractionDigits: 20});
  return (value !== 0 && Math.abs(value) < 0.00001 ? small : number).format(value);
}

function scoreEntry(label, score, bounds, level, missing = "Unavailable") {
  const entry = element("div");
  const value = element("dd", Number.isFinite(score) ? reading(score) : missing);
  entry.append(element("dt", label), value);
  if (Number.isFinite(score) && Number.isFinite(level) && level > 0 && level < 1 &&
      Array.isArray(bounds) && bounds.length === 2 && bounds.every(Number.isFinite)) {
    const [lower, upper] = bounds;
    if (lower >= 0 && lower <= upper && upper <= 1) {
      const interval = element("small", "", "evaluation-score-interval");
      const abbreviation = element("abbr", percent.format(level) + " CI");
      abbreviation.title = percent.format(level) + " confidence interval across experiments";
      const rounded = [reading(lower), reading(upper)];
      const limits = lower !== upper && rounded[0] === rounded[1] ? [lower, upper] : rounded;
      interval.append(abbreviation, " · " + limits.join("–"));
      value.append(interval);
    }
  }
  return entry;
}

function showReport(content, report) {
  const split = {controlled_final_benchmark: "held-out ", fixed_model_validation: "validation "}[report.scope] || "";
  const cohort = [
    quantity(report.experiment_count, split + "experiment", split + "experiments"),
    quantity(report.instrument_sequence_count, "instrument series", "instrument series"),
    [{automatic: "Automatic references", human: "Human references"}[report.reference_kind],
      report.reference_policy].filter(Boolean).join(" · "),
  ].filter(Boolean);
  const scores = element("dl", undefined, "evaluation-summary");
  const enoughExperiments = (report.confidence_intervals?.experiment_count ?? report.experiment_count) > 1;
  const uncertainty = enoughExperiments ? report.confidence_intervals : null;
  const hasPointScore = report.point_metrics?.defined !== false && report.coverage?.reference_classified_step_count !== 0;
  const intervals = report.segment_metrics;
  const strict = report.strict_segment_metrics;
  const hasStrictScore = Number.isFinite(strict?.macro_f1) && Number.isFinite(intervals?.iou_threshold) &&
    strict.iou_threshold > intervals.iou_threshold && strict.iou_threshold <= 1;
  const intervalLabel = threshold => "Interval macro-F1 · " + percent.format(threshold) + " overlap";
  const mixed = report.mixed_interval_scores;
  if (mixed) {
    const equal = scoreEntry("Equal-source interval macro-F1", mixed.equal_source_macro_f1,
      uncertainty?.equal_source_macro_f1_percentile_interval, uncertainty?.confidence_level,
      "Requires labeled intervals from both sources");
    if (Number.isFinite(mixed.equal_source_macro_f1) && uncertainty?.equal_source_macro_f1_percentile_interval === null) {
      const sparse = [mixed.simulator, mixed.known_direction].some(item => item?.group_count < 2);
      equal.lastElementChild.append(element("small", sparse
        ? "A confidence interval needs two experiments per source."
        : "Some samples lacked labeled intervals from one source.", "evaluation-score-interval"));
    }
    scores.append(equal);
    for (const [source, label] of [["simulator", "Exchange"], ["known_direction", "Controlled drift"]]) {
      const sample = mixed[source];
      if (!sample) continue;
      const entry = scoreEntry(label + " interval macro-F1", sample.interval_macro_f1, null, null, "No reference intervals");
      entry.lastElementChild.append(element("small", quantity(sample.group_count, "experiment", "experiments"),
        "evaluation-score-interval"));
      scores.append(entry);
    }
  }
  scores.append(scoreEntry(mixed ? "Pooled interval macro-F1" : hasStrictScore ? intervalLabel(intervals.iou_threshold) : "Interval macro-F1",
    report.segment_macro_f1, uncertainty?.segment_macro_f1_percentile_interval, uncertainty?.confidence_level));
  if (hasStrictScore) scores.append(scoreEntry(intervalLabel(strict.iou_threshold), strict.macro_f1));
  const agreement = report.interval_agreement;
  if (Number.isFinite(agreement?.macro)) {
    const entry = scoreEntry("Interval agreement", agreement.defined === false ? null : agreement.macro,
      null, null, "No classified intervals");
    entry.lastElementChild.append(element("small", "Partial credit for overlap. Missed and extra intervals score zero.",
      "evaluation-score-interval"));
    scores.append(entry);
  }
  scores.append(scoreEntry("Per-step macro-F1", hasPointScore ? report.point_macro_f1 : null,
    uncertainty?.point_macro_f1_percentile_interval, uncertainty?.confidence_level,
    hasPointScore ? "Unavailable" : "No labeled steps"));
  content.replaceChildren();
  if (cohort.length) content.append(element("p", cohort.join(" · "), "hint"));
  content.append(scores);

  if (!Array.isArray(intervals?.class_names) || !intervals.per_class) return;
  const table = element("table", undefined, "evaluation-directions");
  table.createCaption().textContent = "Intervals by direction";
  const header = table.createTHead().insertRow();
  const directions = intervals.class_names;
  for (const label of ["Metric", ...directions.map(name => name.charAt(0).toUpperCase() + name.slice(1))]) {
    const th = element("th", label);
    th.scope = "col";
    header.append(th);
  }
  const body = table.createTBody();
  const directionRows = [
    ["F1", direction => intervals.per_class[direction]?.f1],
    ...(agreement?.per_class ? [["Interval agreement", direction => agreement.per_class[direction]]] : []),
    ["Reference", direction => intervals.per_class[direction]?.support],
    ["Predicted", direction => intervals.per_class[direction]?.predicted],
    ["Matched", direction => intervals.per_class[direction]?.matched],
  ];
  for (const [label, getValue] of directionRows) {
    const row = body.insertRow();
    const name = element("th", label);
    name.scope = "row";
    row.append(name);
    for (const direction of directions) {
      row.insertCell().textContent = reading(getValue(direction));
    }
  }
  const wrapper = element("div", undefined, "training-values");
  wrapper.append(table);
  content.append(wrapper);
  if (report.scope === "fixed_model_validation" && report.validation_examples) {
    const panel = element("div");
    const buttons = [];
    const row = body.insertRow();
    const title = element("th", "Missed");
    title.scope = "row";
    row.append(title);
    for (const direction of directions) {
      const stats = intervals.per_class[direction];
      const count = stats.support - stats.matched;
      const cell = row.insertCell();
      const example = report.validation_examples[direction];
      if (!count || !example) {
        cell.textContent = reading(count);
        continue;
      }
      const button = element("button", reading(count), "validation-example-button");
      button.type = "button";
      button.setAttribute("aria-label", `Inspect a missed ${direction} interval (${count} missed)`);
      button.setAttribute("aria-expanded", "false");
      button.addEventListener("click", () => {
        const opening = button.getAttribute("aria-expanded") === "false";
        for (const item of buttons) item.setAttribute("aria-expanded", String(opening && item === button));
        if (opening) panel.replaceChildren(validationExample(direction, example, report.reference_kind));
        else panel.replaceChildren();
      });
      buttons.push(button);
      cell.append(button);
    }
    content.append(panel);
  }
  if (Number.isFinite(intervals.iou_threshold)) {
    const threshold = percent.format(intervals.iou_threshold);
    content.append(element("p", "The table counts same-direction intervals with at least " + threshold +
      " overlap (intersection over union).", "hint"));
  }
  const review = report.validation_examples?.review;
  if (report.scope === "fixed_model_validation" && review) {
    content.append(reviewExplorer(report.reference_kind, review));
    if (review.calibration) content.append(calibrationDetails(review.calibration));
  }
}

const pendingReports = new WeakMap();

function completedEvaluation(session, row, item) {
  const id = row.run_id;
  const url = "/api/v1/evaluations/" + encodeURIComponent(id) + "/result";
  const result = element("div", "", "evaluation-result");
  const content = element("div");
  const status = element("p", "", "evaluation-status");
  status.setAttribute("role", "status");
  const retry = element("button", "Retry loading", "quiet");
  retry.type = "button";
  retry.hidden = true;
  const download = element("a", "Download JSON");
  download.href = url;
  download.download = "evaluation-" + id + ".json";
  result.append(status, retry, content, download);
  async function load() {
    if (pendingReports.has(item)) return;
    const retryFocused = document.activeElement === retry;
    const controller = new AbortController();
    pendingReports.set(item, controller);
    retry.hidden = true;
    status.textContent = "Loading evaluation…";
    try {
      const text = await (await session.request(url, {signal: controller.signal})).text();
      if (!result.isConnected) return;
      const report = JSON.parse(text);
      const model = row.job.model;
      if ((model && (model.model_version_id !== report.model_version_id || model.bundle_sha256 !== report.bundle_sha256)) ||
          (row.final_benchmark_id ? report.scope !== "controlled_final_benchmark" : report.scope !== "fixed_model_validation"))
        throw new Error("The returned evaluation does not match this run.");
      const prepared = element("div");
      showReport(prepared, report);
      const fields = element("details", "", "evaluation-fields");
      const json = element("pre");
      fields.append(element("summary", "All fields"), json);
      fields.addEventListener("toggle", () => {
        if (fields.open && !json.textContent) json.textContent = trainingJSON.prettyJSON?.(text) ?? text;
      });
      content.replaceChildren(...prepared.childNodes, fields);
      status.hidden = true;
    } catch (error) {
      if (!result.isConnected) return;
      status.textContent = error.message;
      retry.hidden = false;
      if (retryFocused && document.activeElement === document.body) retry.focus();
    } finally {
      pendingReports.delete(item);
    }
  }
  retry.addEventListener("click", load);
  void load();
  return result;
}

function actionRow(session, row) {
  const item = element("li");
  item.dataset.id = row.run_id;
  item.dataset.state = row.job.state;
  item.dataset.failure = row.job.failure?.message || "";
  if (row.job.kind === "evaluation" && row.job.state === "succeeded") {
    item.append(completedEvaluation(session, row, item));
  } else {
    const date = row.job.created_at;
    const time = element("time", shortDate(date), "evaluation-history-time");
    time.dateTime = date;
    const action = row.job.kind === "evaluation" ? "Evaluation" : "Publication";
    item.append(element("span", action + " · " + analysisStateLabel(row.job.state)), " ", time);
    if (row.job.failure?.message) item.append(element("p", row.job.failure.message));
  }
  if (row.job.launch_source) {
    item.append(element("p", "Launch source: " + launchSourceLabel(row.job.launch_source), "hint"));
  }
  return item;
}

export function showTrainingActions(list, rows, session) {
  // Polling a publication must preserve the loaded report and its keyboard focus.
  const existing = new Map(Array.from(list.children, item => [item.dataset.id, item]));
  for (const [index, row] of rows.entries()) {
    let item = existing.get(row.run_id);
    if (!item || item.dataset.state !== row.job.state || item.dataset.failure !== (row.job.failure?.message || ""))
      item = actionRow(session, row);
    if (list.children[index] !== item) list.insertBefore(item, list.children[index] || null);
  }
  while (list.children.length > rows.length) {
    const item = list.lastElementChild;
    pendingReports.get(item)?.abort();
    item.remove();
  }
}
