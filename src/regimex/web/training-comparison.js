import {peakMemory, predictionLabel} from "./training-performance.js";
import {$, analysisStateLabel, element, shortDate} from "./ui.js";
import {setText} from "./training-elements.js";
import {finished} from "./training-archive.js";
import {isTransientRequestError} from "./request-retry.js";
import {architectureName} from "./training-architectures.js";
import {hasTrainingRepeats, repeatLabel, repeatSummary, scoreLabels} from "./training-repeats.js";
import {differentSettings} from "./training-json.js";
import {isImported, versionFacts} from "./training-import.js";
import {shortRecordId} from "./record-id.js";
import {pairedReview} from "./training-interval-review.js";
import {uuid} from "./workspace-location.js";

function sameValidation(left, right) {
  if (left.analysis_profile_id !== right.analysis_profile_id || !left.analysis_profile_id) return false;
  if (left.origin === "external" || right.origin === "external") {
    if (left.origin !== right.origin) return false;
    const a = left.evidence, b = right.evidence;
    const aValidation = a.validation_dataset_sha256 || a.dataset_sha256;
    const bValidation = b.validation_dataset_sha256 || b.dataset_sha256;
    // The split manifest describes the primary corpus. A separate validation dataset
    // binds its own partitions in its content digest.
    const bothUsePrimary = aValidation === a.dataset_sha256 && bValidation === b.dataset_sha256;
    return aValidation === bValidation
      && (!bothUsePrimary || a.split_manifest_sha256 === b.split_manifest_sha256)
      && a.validation_references.content_sha256 === b.validation_references.content_sha256
      && a.validation_references.direction_semantics_sha256 === b.validation_references.direction_semantics_sha256;
  }
  return ["dataset_id", "validation_reference_set_id"].every(key => left[key] && left[key] === right[key]);
}

function table(caption, headings) {
  const result = element("table");
  result.append(element("caption", caption, "visually-hidden"));
  const header = result.createTHead().insertRow();
  for (const heading of [null, ...headings]) {
    const cell = element("th");
    cell.scope = "col";
    if (heading) {
      const link = element("a", heading.name);
      link.href = heading.href;
      link.dataset.workspaceLink = "";
      cell.append(link);
    }
    header.append(cell);
  }
  result.createTBody();
  return result;
}

function updateRows(result, rows) {
  const body = result.tBodies[0];
  rows.forEach(([label, left, right], index) => {
    let row = body.rows[index];
    if (!row) {
      row = body.insertRow();
      const name = element("th");
      name.scope = "row";
      row.append(name, element("td"), element("td"));
    }
    [label, left, right].forEach((value, column) => setText(row.cells[column], value));
  });
  while (body.rows.length > rows.length) body.deleteRow(-1);
}

const pollInterval = 2500;

function signed(value) {
  const magnitude = Math.abs(value);
  const text = magnitude > 0 && magnitude < 0.00005 ? value.toPrecision(2) : value.toFixed(4);
  return value > 0 ? "+" + text : text;
}

export function createTrainingComparison({readRun, session, runPath, duration, onStateChange}) {
  const panel = $("training-comparison"), status = $("training-comparison-status");
  const content = $("training-comparison-results"), retry = $("training-comparison-retry");
  let current = null, timer;

  function close() {
    clearTimeout(timer);
    current?.request?.abort();
    current?.review?.dispose();
    current = null;
    panel.hidden = true;
    content.replaceChildren();
    status.textContent = "";
    retry.hidden = true;
  }

  function runHeadings(runs) {
    const names = runs.map(run => run.display_name || (isImported(run) ? run.training.model_version_id
      : architectureName(run.training.architecture_id, true)));
    const ids = runs.map(run => run.run_id);
    return runs.map((run, index) => ({
      name: (index === 0 ? "A · " : "B · ") + names[index] +
        (names[0] === names[1] ? " #" + shortRecordId(run.run_id, ids) : ""),
      href: runPath(run.run_id),
    }));
  }

  function updateHeadings() {
    if (!current?.overview) return;
    const headings = runHeadings(current.runs);
    current.review?.updateHeadings(headings);
    for (const result of [current.overview, current.settings]) {
      if (!result) continue;
      result.tHead.querySelectorAll("a").forEach((link, index) => {
        const {name, href} = headings[index];
        setText(link, name);
        if (link.getAttribute("href") !== href) link.setAttribute("href", href);
      });
    }
  }

  function scoreLabel(view, runs) {
    const protocols = view.protocols ?? runs.map(run => run.training.selection_protocol);
    const paired = view.pair?.status === "available";
    const equalSource = paired ? view.pair.selection_protocol : protocols.every(Boolean);
    const metric = equalSource ? "Equal-source validation interval macro-F1" : protocols.some(Boolean)
      ? "Pooled validation interval macro-F1" : "Validation interval macro-F1";
    return metric + (paired ? " (fixed weights)" : " (checkpoint selection)");
  }

  function render(view, runs) {
    const row = (name, select) => [name, ...runs.map(select)];
    const rows = [
      row("Status", r => isImported(r) ? "Imported" : analysisStateLabel(r.job.state)),
      row(runs.some(isImported) ? "Recorded" : "Created", r => shortDate(r.job.created_at)),
      row("Dataset", r => isImported(r) ? r.training.evidence.dataset_sha256 : r.training.dataset_id),
      row("Architecture", r => architectureName(r.training.architecture_id, true)),
      ...versionFacts(runs),
      row("Analysis profile", r => r.training.analysis_profile_id),
      row("Trainable parameters", r => r.trainable_parameters?.toLocaleString()),
      row("Prediction per 1,000 validation steps", r => predictionLabel(r.statistics)),
      row("Peak worker memory", r => peakMemory(r.statistics)),
      row("Restored steps", r => r.statistics?.restored_steps?.toLocaleString()),
      ...[["Elapsed", "elapsed_seconds"], ["In queue", "queued_seconds"],
        ["With worker", "running_seconds"],
        [runs.some(r => r.statistics?.restored_steps) ? "Final attempt fit time" : "Model fit time", "fit_seconds"]].map(([name, key]) =>
        row(name, r => r.statistics?.[key] == null || (isImported(r) && key !== "fit_seconds")
          ? null : duration(r.statistics[key]))),
    ];
    if (view.scores) {
      if (view.repeats) rows.unshift(view.repeats);
      rows.unshift([scoreLabel(view, runs), ...scoreLabels(view.scores)]);
    }
    if (!view.overview) {
      const headings = runHeadings(runs);
      view.overview = table("Run results", headings);
      content.append(view.overview);
      if (isImported(runs[0]) === isImported(runs[1]) && runs.every(run => run.configuration)) {
        const differences = differentSettings(runs[0].configuration, runs[1].configuration);
        content.append(element("h3", "Settings that differ"));
        if (differences.length) {
          view.settings = table("Settings that differ", headings);
          content.append(view.settings);
          updateRows(view.settings, differences);
        } else content.append(element("p", "The submitted settings match.", "hint"));
      }
    } else updateHeadings();
    view.overview.classList.toggle("has-scores", Boolean(view.scores));
    updateRows(view.overview, rows.filter(([, left, right]) => left != null || right != null)
      .map(([label, left, right]) => [label, left ?? "—", right ?? "—"]));
  }

  function pairedSummary(view, runs) {
    const pair = view.pair;
    const difference = scoreDifference(scoreLabel(view, runs), pair.delta, runs);
    if (!pair.percentile_interval) return difference + (pair.selection_protocol
      ? " · Insufficient experiments with labeled intervals for a sampling interval."
      : " · One validation experiment; no sampling interval.");
    const [low, high] = pair.percentile_interval;
    const rounded = pair.percentile_interval.map(signed);
    const bounds = low !== high && rounded[0] === rounded[1]
      ? pair.percentile_interval.map(value => (value > 0 ? "+" : "") + value)
      : rounded;
    return difference + ` · 95% paired interval [${bounds.join(", ")}] across ${pair.experiment_count} experiments.`;
  }

  function scoreDifference(metric, delta, runs) {
    if (delta === 0) return metric + " is equal for both runs (B − A = 0)";
    const [left, right] = runHeadings(runs);
    return metric + ": " + right.name + " scores " + (delta > 0 ? "higher" : "lower") +
      " than " + left.name + " (" + signed(delta) + ")";
  }

  async function requestPair(runs, signal) {
    const query = new URLSearchParams({other_run_id: runs[1].run_id});
    const url = `/api/v1/training-runs/${encodeURIComponent(runs[0].run_id)}/validation-comparison?${query}`;
    const pair = await session.json(url, {signal});
    if (!["available", "missing_evaluation", "different_population", "insufficient_evidence"].includes(pair?.status) ||
        (pair.status === "available" && !completePair(pair)))
      throw new Error("The service returned an incomplete paired comparison. Refresh to try again.");
    return pair;
  }

  function clearEvidence(view) {
    view.scores = view.pair = view.protocols = view.repeats = null;
    view.review?.dispose();
    view.review = null;
  }

  async function readScore(view, run, index, signal) {
    const saved = view.scoreCache[index];
    if (saved && saved.model_version_id === run.training.model_version_id) return saved;
    const path = "/api/v1/training-runs/" + encodeURIComponent(run.run_id) + "/validation-score";
    const measurement = await session.json(path, {signal});
    if (!measurement?.model_version_id || measurement.model_version_id !== run.training.model_version_id)
      throw new Error("The returned validation score belongs to a different model. Refresh the comparison.");
    const value = measurement.validation_segment_macro_f1;
    if (!Number.isFinite(value) || value < 0 || value > 1)
      throw new Error("The service returned an invalid checkpoint score. Refresh the comparison.");
    if (!signal.aborted) view.scoreCache[index] = measurement;
    return measurement;
  }

  async function showRepeats(view, runs, signal) {
    // Paired evaluations can agree on a population even when the checkpoint searches did not.
    if (!sameValidation(runs[0].training, runs[1].training)) return;
    const protocols = view.protocols ?? runs.map(run => run.training.selection_protocol ?? null);
    if (protocols[0] !== protocols[1]) return;
    view.readingRepeats = true;
    const summaries = await Promise.all(runs.map(async (run, i) => {
      const spec = run.training;
      const policy = isImported(run) ? spec.configuration?.training_policy : spec.policy;
      if (!hasTrainingRepeats(policy, spec.architecture_id)) return null;
      let measurement;
      try {
        measurement = await readScore(view, run, i, signal);
      } catch (error) {
        if ([401, 403, 404].includes(error.status) || error.invalidSession) throw error;
        // A missing summary must not replace the independently verified comparison.
        return null;
      }
      if (current !== view || signal.aborted) return null;
      const selected = view.pair.status === "available"
        ? run.output?.validation_segment_macro_f1 ?? spec.evidence?.validation_segment_macro_f1 : view.scores[i];
      if (selected != null && selected !== measurement.validation_segment_macro_f1) return null;
      const protocol = measurement.selection_protocol ?? null;
      if ((!isImported(run) || view.protocols) && protocol !== protocols[i]) return null;
      const summary = repeatSummary(measurement, policy, spec.architecture_id);
      // Even an import without a range can establish a different selection protocol.
      return {protocol, label: summary && repeatLabel(summary)};
    }));
    if (current !== view || signal.aborted || document.hidden) return;
    const first = summaries.find(item => item?.label);
    if (first && summaries.every(item => !item || item.protocol === first.protocol)) {
      const label = first.protocol ? "Best equal-source validation interval macro-F1" : "Best validation interval macro-F1";
      view.repeats = [label + " per training seed", ...summaries.map(item => item?.label)];
      render(view, runs);
    }
  }

  async function refresh(poll = false) {
    clearTimeout(timer);
    const view = current;
    if (!view || document.hidden || (view.request && !view.readingRepeats)) return;
    // A slow optional summary must not block a refresh of the comparison itself.
    view.request?.abort();
    view.readingRepeats = false;
    const request = new AbortController();
    view.request = request;
    const timeout = setTimeout(() => request.abort(), 30000);
    let delay = null;
    try {
      const runs = await Promise.all(view.ids.map((id, i) =>
        poll && view.runs && finished(view.runs[i].job) ? view.runs[i] : readRun(id, {signal: request.signal})));
      if (current !== view || document.hidden) return;
      if (poll && view.runs?.some((run, i) => run.job.state !== runs[i].job.state)) onStateChange();
      view.runs = runs;
      // Imports can gain verified selection evidence between refreshes.
      runs.forEach((run, i) => { if (isImported(run)) view.scoreCache[i] = null; });
      retry.hidden = true;
      const succeeded = runs.every(run => run.job.state === "succeeded");
      if (!succeeded) clearEvidence(view);
      render(view, runs);
      if (!succeeded) {
        setText(status, "Both runs must succeed to compare their validation scores.");
        if (runs.some(run => !finished(run.job))) delay = pollInterval;
      } else {
        setText(status, "Comparing validation evaluations…");
        const pair = await requestPair(runs, request.signal);
        if (current !== view || document.hidden) return;
        if (pair.status !== "available" ||
            view.pair?.evaluation_ids?.some((id, i) => id !== pair.evaluation_ids?.[i]))
          clearEvidence(view);
        view.pair = pair;
        view.retryDelay = pollInterval;
        if (view.pair.status === "available") {
          view.protocols = view.repeats = null;
          view.scores = view.pair.scores;
          render(view, runs);
          setText(status, pairedSummary(view, runs));
          if (!view.review && view.pair.evaluation_ids?.length === 2) {
            view.review = pairedReview(session, view.pair.evaluation_ids, runs, runHeadings(runs));
            view.overview.after(view.review.panel);
          }
          await showRepeats(view, runs, request.signal);
          return;
        }
        if (!sameValidation(runs[0].training, runs[1].training)) {
          view.scores = null;
          render(view, runs);
          setText(status, "Comparing validation scores requires the same dataset, validation labels and analysis profile.");
          return;
        }
        // A later import can attach verified selection evidence to either completed fit.
        if (!view.scores || !poll) {
          setText(status, "Loading validation scores…");
          const measurements = await Promise.all(runs.map((run, i) => {
            if (!isImported(run) && run.output?.validation_segment_macro_f1 != null) {
              return {validation_segment_macro_f1: run.output.validation_segment_macro_f1,
                selection_protocol: run.training.selection_protocol};
            }
            return readScore(view, run, i, request.signal);
          }));
          if (current !== view || document.hidden) return;
          if (measurements.some(item => !Number.isFinite(item.validation_segment_macro_f1) ||
              item.validation_segment_macro_f1 < 0 || item.validation_segment_macro_f1 > 1))
            throw new Error("The service returned an invalid checkpoint score. Refresh the comparison.");
          view.protocols = measurements.map(item => item.selection_protocol ?? null);
          if (view.protocols[0] !== view.protocols[1]) {
            view.scores = null;
            render(view, runs);
            setText(status, "These checkpoints used different validation scores. Evaluate both models to compare their pooled interval macro-F1.");
            return;
          }
          view.scores = measurements.map(item => item.validation_segment_macro_f1);
          render(view, runs);
        }
        const change = view.scores[1] - view.scores[0];
        const point = scoreDifference(scoreLabel(view, runs), change, runs);
        const reasons = {missing_evaluation: "A paired interval needs a saved validation evaluation for each model.",
          different_population: "The saved evaluations use different validation data or scoring rules.",
          insufficient_evidence: "The saved evaluations lack comparable per-experiment counts."};
        setText(status, point + " · " + reasons[view.pair.status]);
        await showRepeats(view, runs, request.signal);
      }
      view.retryDelay = pollInterval;
    } catch (error) {
      request.abort();
      if (current !== view || view.request !== request || document.hidden) return;
      const transient = isTransientRequestError(error);
      // The selected step belongs to a pair of immutable evaluations. Keep it
      // through an outage, but never across an access change or a new pair.
      if (!transient) clearEvidence(view);
      if ([401, 403, 404].includes(error.status) || error.invalidSession) {
        view.runs = view.overview = view.settings = null;
        view.scoreCache = [];
        content.replaceChildren();
      } else if (view.runs) render(view, view.runs);
      setText(status, error.message);
      retry.hidden = false;
      if (transient) {
        delay = Math.max(view.retryDelay, error.retryAfter || 0);
        view.retryDelay = Math.min(view.retryDelay * 2, 30000);
      }
    } finally {
      clearTimeout(timeout);
      if (view.request === request) view.request = null;
      if (current === view && !document.hidden && delay !== null) timer = setTimeout(() => refresh(true), delay);
    }
  }

  function show(ids) {
    close();
    panel.hidden = false;
    $("training-comparison-title").focus();
    if (ids.length !== 2 || ids[0] === ids[1]) {
      status.textContent = "Select two different runs in the history and choose Compare.";
      return;
    }
    current = {ids, retryDelay: pollInterval, scoreCache: []};
    status.textContent = "Loading runs…";
    return refresh();
  }
  retry.addEventListener("click", () => refresh());
  return {close, show, refresh, updateHeadings};
}

function completePair(pair) {
  const {scores, delta, experiment_count: count, percentile_interval: interval} = pair;
  const ids = pair.evaluation_ids;
  if (ids != null && (!Array.isArray(ids) || ids.length !== 2 ||
      !ids.every(id => typeof id === "string" && uuid.test(id)))) return false;
  return Array.isArray(scores) && scores.length === 2 &&
    scores.every(value => Number.isFinite(value) && value >= 0 && value <= 1) &&
    Number.isFinite(delta) && Math.abs(delta - (scores[1] - scores[0])) <= Number.EPSILON &&
    Number.isSafeInteger(count) && count > 0 &&
    (interval == null || (Array.isArray(interval) && interval.length === 2 &&
      interval.every(value => Number.isFinite(value) && Math.abs(value) <= 1) && interval[0] <= interval[1]));
}
