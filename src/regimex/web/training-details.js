import {jobStateLabel, launchSourceLabel} from "./job-state.js";
import {$, element, shortDate} from "./ui.js";
import {syncRows} from "./list-page.js";
import {architectureName} from "./training-architectures.js";
import {datasetName} from "./training-data.js";
import {setAttribute, setText} from "./elements.js";
import {importedFacts, isImported, versionFacts} from "./training-import.js";
import {duration, peakMemory, predictionLabel, warmPredictionLabel} from "./training-performance.js";
import {parameterCountLabel} from "./training-size.js";
import {queuedStageLabel} from "./queue-status.js";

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

export function showRunTitle(run) {
  const context = runContext(run);
  const title = run.display_name || context;
  setText($("training-detail-title"), title);
  const caption = $("training-created");
  const prefix = run.display_name ? context + " · " : "";
  const date = (isImported(run) ? "Imported " : "Created ") + shortDate(run.job.created_at);
  if (caption.lastElementChild?.dateTime !== run.job.created_at || caption.textContent !== prefix + date) {
    const created = element("time", date);
    created.dateTime = run.job.created_at;
    caption.replaceChildren(prefix, created);
  }
  $("training-archived").hidden = !run.archived_at;
  return title;
}

function runFacts(run) {
  const {job, training: spec, statistics: stats} = run;
  const imported = isImported(run);
  const fields = [[imported ? "Imported via" : "Started via", launchSourceLabel(job.launch_source)]];
  if (imported) {
    fields.push(...importedFacts(run));
  } else {
    fields.push(
      ["Run", run.run_id],
      ["Dataset", spec.dataset_id],
      ["Analysis profile", spec.analysis_profile_id],
      ["Selection benchmark", spec.benchmark_selection_id],
      ["Model version", spec.model_version_id],
      ...versionFacts([run]),
    );
    if (job.attempt > 0) fields.push(["Attempts", String(job.attempt)]);
  }
  if (stats?.restored_steps) {
    const unit = spec.policy?.budget === "updates" ? "update" : "epoch";
    const count = stats.restored_steps;
    fields.push(["Restored progress", count.toLocaleString() + " " + unit + (count === 1 ? "" : "s")]);
  }
  if (stats?.fit_seconds != null) {
    const label = stats.restored_steps ? "Final attempt fit time" : "Model fit time";
    fields.push([label, duration(stats.fit_seconds)]);
  }
  if (stats?.train_rows != null) fields.push(["Training rows", stats.train_rows.toLocaleString()]);
  if (stats?.validation_rows != null) fields.push(["Validation rows", stats.validation_rows.toLocaleString()]);
  const prediction = predictionLabel(stats);
  if (prediction) fields.push(["Prediction per 1,000 validation steps", prediction]);
  const warm = !imported && warmPredictionLabel(stats);
  if (warm) fields.push(["Warm inference", warm]);
  if (stats?.peak_rss_bytes) fields.push(["Peak worker memory", peakMemory(stats)]);
  if (run.archived_at) fields.push(["Archived", shortDate(run.archived_at)]);
  return fields;
}

function showFacts(fields) {
  const list = $("training-facts");
  const nodes = [];
  for (const [label, value] of fields) {
    const term = list.children[nodes.length] ?? element("dt");
    const description = list.children[nodes.length + 1] ?? element("dd");
    setText(term, label);
    setText(description, value || "—");
    nodes.push(term, description);
  }
  syncRows(list, nodes);
}

const stages = {
  starting: "Preparing training.",
  loading: "Loading training data.",
  "administrative-computation": "Training the model.",
  committing: "Saving the model and metrics.",
};

function stageMessage(job) {
  if (job.state === "cancel_requested") return "Cancellation requested.";
  if (job.state === "queued") return queuedStageLabel(job.stage, "Waiting for a worker") + ".";
  if (job.state !== "running") return job.failure?.message || "";
  const stage = stages[job.stage] || "Training the model.";
  return job.attempt > 1 ? stage + " Attempt " + job.attempt + " of " + job.max_attempts + "." : stage;
}

export function showRunDetails(run) {
  const imported = isImported(run);
  const {job} = run;
  const status = stageMessage(job);
  setText($("training-stage"), status);
  $("training-stage").hidden = !status;
  setText($("training-state"), imported ? "Imported" : jobStateLabel(job.state));
  setAttribute($("training-state"), "data-state", imported ? "imported" : job.state);
  $("training-cancel").hidden = !["running", "queued"].includes(job.state);
  $("training-copy-run").hidden = imported;
  $("training-selection-protocol").hidden = !run.training.selection_protocol || job.state === "succeeded";
  $("training-validation-results").hidden = imported;
  setText($("training-actions-title"), imported ? "Default model" : "Model evaluation");
  setText($("training-details-label"), imported ? "Bundle, weights and settings" : "Run details and settings");
  showTiming(imported ? null : run.statistics);
  showFacts(runFacts(run));
  setText($("training-settings"), run.configuration || "");
  $("training-settings").hidden = !run.configuration;
}
