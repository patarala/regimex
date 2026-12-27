import {checkedAnalysisJob} from "./analysis-status.js";
import {finished, inProgress, jobStateLabel, launchSourceLabel} from "./job-state.js";
import {shortId} from "./choices.js";
import {$, element, notice, shortDate} from "./ui.js";
import {createQueueStatus} from "./queue-status.js";
import {automaticRetryMessage, createBackoff, InvalidResponse, isTransientRequestError, submissionRejected} from "./request-retry.js";
import {createBatch} from "./uploads.js";
import {checkExportReceipt, describeExport, readExportInput} from "./export-input.js";
import {createAnalysisSubmissions} from "./analysis-submissions.js";

const stages = {
  queued: "Waiting to start.",
  loading: "Loading the experiment.",
  predicting: "Analyzing prices.",
  rendering: "Preparing the report.",
  verifying: "Verifying the analysis and report.",
  committing: "Saving the analysis.",
  retry_wait: "Waiting to retry.",
};
const failureActions = {
  invalid_data: "Check the export and upload a corrected file.",
  unsupported_configuration: "Ask your administrator to check the model and worker configuration.",
  incompatible_artifact: "Ask your administrator to verify or replace the saved model and data.",
  capacity_limit: "Ask your administrator to check worker and storage capacity before running again.",
  source_failure: "Check that the source is available before starting a new analysis.",
  infrastructure_failure: "Try a new analysis once the service is available. Contact your administrator if this continues.",
  attempts_exhausted: "Ask your administrator to check worker availability before starting a new analysis.",
};
const POLL_MS = 1500;
const QUEUED_POLL_MS = 5000;

function jobMessage({job, result_available, report_available}) {
  if (job.failure?.message) return job.failure.message;
  switch (job.state) {
    case "failed":
      return "The analysis failed before a result could be saved.";
    case "succeeded":
      if (!result_available) return "The analysis finished, but its saved result is unavailable.";
      return report_available ? "" : "The HTML report is unavailable. You can download the JSON result.";
    case "cancelled":
      return "This analysis was cancelled.";
    case "cancel_requested":
      return "Cancelling the analysis.";
    default:
      return stages[job.stage] || "Processing the analysis.";
  }
}

function validInstruments(ids) {
  // API identifiers preserve whitespace and count Unicode code points. Exclude lone surrogates.
  return Array.isArray(ids) && ids.length > 0 && ids.length <= 2 &&
    ids.every(id => typeof id === "string" && /^\P{Cs}{1,128}$/u.test(id)) &&
    new Set(ids).size === ids.length;
}

function validStepCount(steps) {
  return Number.isSafeInteger(steps) && steps >= 1 && steps <= 4096;
}

function checkGrid(previous, status) {
  const ids = status.instrument_ids ?? [];
  const steps = status.step_count;
  // Older snapshots can lack display metadata until a result is available.
  if (!status.result_available && !status.report_available &&
      Array.isArray(ids) && !ids.length && steps == null && previous?.step_count == null) return;
  if (!validInstruments(ids) || !validStepCount(steps))
    throw new InvalidResponse("The selected analysis has an inconsistent observation grid.");
  if (previous?.step_count != null && (previous.step_count !== steps ||
      previous.instrument_ids.length !== ids.length || previous.instrument_ids.some((id, i) => ids[i] !== id)))
    throw new InvalidResponse("The observation grid changed while checking this analysis. Refresh to try again.");
}

export function createAnalysis({session, models, history, comparison, onStorageChange,
  onSelectionChange, onResultReady, rememberAnalysis, showSetup, deleteAnalysis}) {
  let exportInput = null;
  let snapshot = null;
  let current = null;
  let result = null;
  let timer = null;
  let read = null;
  let visible = true;
  let retryAction = null;
  let busy = false;
  let validation = null;
  let validationRetry = null;
  const submissions = createAnalysisSubmissions({session, resume: submitRequest, isBusy: () => busy,
    onForget(key) {
      if (current?.submission?.key === key) {
        clearSelection();
        rememberAnalysis(null);
      }
    },
    belongsToBatch: key => batch.ownsRequest(key)});
  const queue = createQueueStatus({session, getSelection: () => current});
  const batch = createBatch({session, openAnalysis, submissions, updateActions: models.updateActions,
    refreshHistory: () => { void history.load(); onStorageChange(); }});

  function stopPolling() {
    clearTimeout(timer);
    read?.abort();
    read = null;
  }

  function setVisible(next, id = current?.id) {
    if (next) submissions.render();
    if (visible === next) return;
    visible = next;
    batch.setVisible(next);
    if (!visible) stopPolling();
    else if (current?.id && current.id === id && current.follow && !current.cancelling)
      return poll(current);
  }

  function clearReport() {
    $("download-report").hidden = true;
    $("download-report").removeAttribute("href");
    comparison.reset();
  }
  function reset() {
    onSelectionChange();
    busy = false;
    clearInput();
    batch.clear();
    clearSelection();
  }

  function clearFailure() {
    $("job-detail").classList.remove("failed");
    $("job-guidance").textContent = "";
    $("job-guidance").hidden = true;
  }

  function clearCancellation() {
    $("cancel").hidden = true;
    $("cancel").disabled = true;
  }

  function clearInput(nextFiles = null) {
    validation?.abort();
    validation = null;
    validationRetry = null;
    $("retry-validation").hidden = true;
    exportInput = snapshot = null;
    const picker = $("export-file");
    if (picker.files !== nextFiles) picker.value = "";
    $("file-details").hidden = true;
    $("file-name").textContent = "";
    $("file-summary").textContent = "";
    $("file-summary").classList.remove("error");
  }

  function prepareInput(nextFiles) {
    if (busy || batch.locked) {
      notice(batch.locked ? "Close the current batch before choosing another experiment."
        : "Wait for the current request to be accepted before choosing another experiment.", true);
      return false;
    }
    if (current) {
      onSelectionChange();
      clearSelection();
      showSetup();
    }
    clearInput(nextFiles);
    batch.clear();
    notice();
    return true;
  }

  function showInput(name, message, grid) {
    const details = [];
    if (grid?.step_count != null) details.push(`${grid.step_count.toLocaleString()} steps`);
    if (grid) details.push(...grid.instrument_ids);
    $("file-summary").classList.remove("error");
    $("file-name").textContent = name;
    $("file-summary").textContent = details.length ? message + "\n" + details.join(", ") : message;
    $("file-details").hidden = false;
    models.updateActions();
  }

  function chooseExperiment(experiment, snapshotLabel) {
    if (!prepareInput()) return;
    snapshot = experiment;
    const label = ["Saved experiment", experiment.display_name && experiment.run_id, snapshotLabel];
    showInput(experiment.display_name || experiment.run_id, label.filter(Boolean).join(" "), experiment);
    $("file-name").focus();
  }

  async function validateInput(name, readContents) {
    const request = new AbortController();
    validation = request;
    const {signal} = request;
    showInput(name, "Checking export…");
    let input;
    try {
      input = await readContents(signal);
      if (signal.aborted) return;
      const validated = await session.json("/api/v1/validate", {method: "POST", body: input.text, signal});
      if (signal.aborted) return;
      if (!validStepCount(validated?.step_count) || !validInstruments(validated.instrument_ids))
        throw new Error("The service did not confirm the export grid. Retry the check.");
      checkExportReceipt(input, validated, true);
      exportInput = input;
      const message = validated.run_id ? `Ready to analyze ${validated.run_id}` : "Ready to analyze";
      showInput(name, message, validated);
    } catch (error) {
      if (signal.aborted) return;
      showInput(name, error.message);
      $("file-summary").classList.add("error");
      $("export-file").value = "";
      if (isTransientRequestError(error) && (input || readContents === readExample)) {
        validationRetry = {name, read: input ? () => input : readContents};
        $("retry-validation").hidden = false;
      }
    } finally {
      if (validation === request) validation = null;
    }
  }

  async function chooseFiles(files) {
    if (!files.length || !prepareInput(files)) return;
    if (files.length > 1) batch.choose(Array.from(files));
    else {
      const file = files[0];
      await validateInput(file.name, () => readExportInput(file));
    }
  }

  async function readExample(signal) {
    const response = await session.request("/examples/mixed-market.json", {signal});
    return describeExport(await response.text());
  }

  async function chooseExample() {
    if (!prepareInput()) return;
    await validateInput("Mixed market", readExample);
  }

  function retry(action) {
    retryAction = action;
    $("retry").hidden = !action;
  }

  async function submit() {
    if (busy || !models.ready || !$("upload-model").value) return;
    if (batch.selected) return batch.start(models.selected("upload-model"));
    if (!exportInput && !snapshot) return;
    return submitRequest({
      snapshotId: snapshot?.snapshot_id || null,
      exportInput,
      model: models.selected("upload-model"),
      key: crypto.randomUUID(),
      label: $("file-name").textContent,
      workspace: session.epoch,
    });
  }

  async function rerun() {
    const saved = current?.metadata;
    if (busy || !saved?.snapshot_id || !models.ready || !$("rerun-model").value
      || !finished(saved.job)) return;
    return submitRequest({
      snapshotId: saved.snapshot_id,
      sourceId: current.id,
      exportInput: null,
      model: models.selected("rerun-model"),
      key: crypto.randomUUID(),
      label: saved.run_id || saved.snapshot_id,
      workspace: session.epoch,
    });
  }

  async function submitRequest(submission) {
    if (busy || !session.value || submission.workspace !== session.epoch) return;
    busy = true;
    submissions.render();
    onSelectionChange();
    $("delete-analysis").hidden = true;
    const workspace = session.epoch;
    const selection = { id: null, job: null, cancelling: false, submission, submittedFrom: location.href };
    current = selection;
    result = null;
    stopPolling();
    clearCancellation();
    clearFailure();
    models.updateActions();
    $("analysis-panel").hidden = false;
    $("analysis-title").textContent = "Analysis";
    $("analysis-identity").textContent = "";
    $("job-state").textContent = "";
    $("job-detail").textContent = submission.snapshotId
      ? "Starting a new analysis of the saved experiment." : "Uploading the experiment.";
    $("progress").hidden = false;
    $("result").hidden = true;
    $("analysis-title").focus();
    retry(null);
    clearReport();
    notice();
    let historyChanged = false;
    try {
      if (!submission.snapshotId) {
        const uploaded = await session.json("/api/v1/snapshots", {method: "POST", body: submission.exportInput.text});
        checkExportReceipt(submission.exportInput, uploaded);
        submission.snapshotId = uploaded.snapshot_id;
        historyChanged = true;
        if (workspace === session.epoch && exportInput === submission.exportInput) snapshot = uploaded;
      }
      if (workspace !== session.epoch) return;
      const analysis = await submissions.request(submission);
      historyChanged = true;
      if (current !== selection) return;
      // Opening the result also closes the shared deletion dialog. Another section may own it now.
      if ($("workspace").hidden) {
        selection.acceptedId = analysis.analysis_id;
        rememberAnalysis(selection.acceptedId, selection.submittedFrom);
      } else await openAnalysis(analysis.analysis_id, {focus: false, accepted: analysis});
    } catch (error) {
      if (current !== selection || workspace !== session.epoch) return;
      const recoverable = !submissionRejected(error);
      if (!recoverable && submission.sourceId) {
        selection.rejection = error.message;
        if (!$("workspace").hidden) void restoreRejectedRerun(selection);
        return;
      }
      $("progress").hidden = true;
      const status = error.status === 429 || error.busy || error.retryAfter
        ? "Retry to continue with the same request."
        : recoverable ? "The request was not confirmed. Retry to check or continue it."
        : "The service rejected the request.";
      $("job-detail").textContent = submission.snapshotId && submission.exportInput
        ? `The experiment was saved. ${status}` : status;
      $("job-guidance").textContent = error.message;
      $("job-guidance").hidden = false;
      retry(recoverable ? () => submitRequest(submission) : null);
    } finally {
      if (workspace === session.epoch) {
        if (historyChanged) void history.load();
        onStorageChange();
        busy = false;
        submissions.render();
        models.updateActions();
      }
    }
  }

  function restoreRejectedRerun(selection) {
    const opening = openAnalysis(selection.submission.sourceId, {restore: true});
    notice(selection.rejection, true);
    return opening;
  }

  async function openAnalysis(id, {restore = false, focus = !restore, accepted = null} = {}) {
    onSelectionChange();
    $("delete-analysis").hidden = true;
    stopPolling();
    clearReport();
    clearCancellation();
    clearFailure();
    // Object identity also rejects an old response after selecting A, B, then A again.
    const selection = { id, job: null, cancelling: false, follow: true, retry: createBackoff(POLL_MS) };
    current = selection;
    $("rerun-model").value = "";
    models.updateActions();
    result = null;
    retry(null);
    $("result").hidden = true;
    $("analysis-panel").hidden = false;
    $("analysis-title").textContent = "Analysis";
    history.markSelected();
    $("analysis-identity").textContent = id;
    $("job-state").textContent = "";
    $("job-detail").textContent = "Loading the selected analysis.";
    $("progress").hidden = false;
    if (focus) $("analysis-title").focus();
    notice();
    if (!restore) rememberAnalysis(id);
    selection.loading = poll(selection, accepted);
    await selection.loading;
    selection.loading = null;
    return selection;
  }

  async function poll(selection, accepted = null) {
    if (current !== selection || !session.value || !visible) return;
    stopPolling();
    const remaining = (selection.readAfter || 0) - Date.now();
    if (remaining > 0) {
      timer = setTimeout(() => poll(selection), remaining);
      return;
    }
    const controller = new AbortController();
    read = controller;
    selection.follow = true;
    const id = selection.id;
    const active = () => current === selection && !controller.signal.aborted;
    try {
      const value = accepted?.job ? accepted
        : await session.json(`/api/v1/analyses/${id}`, {signal: controller.signal});
      if (!active()) return;
      const job = checkedAnalysisJob(value, id, selection.metadata);
      checkGrid(selection.metadata, value);
      if (!selection.metadata && models.ready)
        models.fillSelect("rerun-model", job.model?.model_version_id);
      const savedReport = result && selection.metadata?.report_available === value.report_available;
      setMetadata(selection, value);
      selection.lastRead = Date.now();
      models.updateActions();
      $("analysis-identity").textContent =
        `${id} · Model ${job.model?.model_version_id || "pending"}` +
        (value.run_id ? ` · Run ${value.run_id}` : "") +
        ` · Launch source: ${launchSourceLabel(job.launch_source)}`;
      $("job-state").textContent = jobStateLabel(job.state);
      $("job-state").dataset.state = job.state;
      const pending = inProgress(job);
      $("delete-analysis").hidden = pending;
      $("progress").hidden = !pending;
      selection.job = pending && job.state !== "cancel_requested" ? job.operation_id : null;
      $("cancel").hidden = selection.job === null;
      $("cancel").disabled = selection.cancelling || selection.job === null;
      $("job-detail").textContent = jobMessage(value);
      const failed = job.state === "failed";
      $("job-detail").classList.toggle("failed", failed);
      $("job-guidance").hidden = !failed;
      $("job-guidance").textContent = failed
        ? failureActions[job.failure?.code] || "Contact your administrator with the analysis ID under Details."
        : "";
      let pollDelay = POLL_MS;
      if (job.state === "queued") {
        selection.queueSeenAt ??= Date.now();
        const reported = Date.parse(job.updated_at || job.created_at);
        const queuedSince = Number.isFinite(reported) ? Math.min(reported, selection.queueSeenAt) : selection.queueSeenAt;
        const longWait = Date.now() - queuedSince >= QUEUED_POLL_MS;
        queue.check(selection, longWait);
        // Spread queued tabs over time while checking a newly submitted job promptly.
        const base = longWait ? QUEUED_POLL_MS : POLL_MS;
        pollDelay = base + Math.floor(Math.random() * base / 5);
      } else selection.queueSeenAt = null;
      if (failed) {
        const attempts = Number.isInteger(job.attempt) && Number.isInteger(job.max_attempts) ? ` · Attempts ${job.attempt}/${job.max_attempts}` : "";
        $("analysis-identity").textContent +=
          ` · Failure ${job.failure?.code || "unknown"}${attempts}`;
      }
      const previous = selection.state;
      selection.state = job.state;
      const listed = history.update({...value, analysis_id: id}, previous !== job.state);
      // On a deep link the first workspace read may already include the completed job.
      if (!pending && (previous ?? listed) !== job.state) onStorageChange();
      if (job.state === "succeeded" && value.result_available) {
        if (!savedReport) showResult(id, value);
        await onResultReady();
        if (!active()) return;
      }
      if (result && !value.result_available) {
        result = null;
        clearReport();
        $("result").hidden = true;
      }
      selection.retry.reset();
      selection.follow = pending;
      retry(null);
      if (pending) timer = setTimeout(() => poll(selection), pollDelay);
    } catch (error) {
      if (!active()) return;
      if (selection.metadata && (error.status === 403 || error.status === 404)) {
        clearSelection();
        rememberAnalysis(null);
        notice(error.message, true);
        void history.refresh();
        return;
      }
      $("progress").hidden = true;
      if (!selection.metadata) $("job-detail").textContent = "";
      selection.follow = isTransientRequestError(error);
      if (result && !selection.follow) {
        result = null;
        clearReport();
        $("result").hidden = true;
      }
      $("job-guidance").textContent = selection.follow ? automaticRetryMessage(error) : error.message;
      $("job-guidance").hidden = false;
      retry(() => poll(selection));
      if (selection.follow) {
        if (error.retryAfter) selection.readAfter = Date.now() + error.retryAfter;
        timer = setTimeout(() => poll(selection), selection.retry.next(error));
      }
    } finally {
      if (read === controller) read = null;
    }
  }

  function showResult(id, metadata) {
    result = metadata.result_available;
    const model = metadata.job.model?.model_version_id;
    const facts = [
      ["Model used", model ? shortId(model) : "Unavailable", model],
      ["Time steps", String(metadata.step_count)],
    ];
    if (metadata.job.created_at) facts.push(["Submitted", shortDate(metadata.job.created_at)]);
    $("result-summary").replaceChildren(...facts.map(([name, value, full]) => {
      const field = element("div");
      const description = element("dd", value);
      if (full && full !== value) description.title = full;
      field.append(element("dt", name), description);
      return field;
    }));
    $("result").hidden = false;
    clearReport();
    if (metadata.report_available) {
      $("download-report").href = `/api/v1/analyses/${id}/report`;
      $("download-report").download = `regimex-analysis-${id}.html`;
      $("download-report").hidden = false;
    }
    $("comparison-controls").hidden = !metadata.snapshot_id;
  }
  $("export-file").addEventListener("change", (event) =>
    chooseFiles(event.target.files).catch((error) => notice(error.message, true)),
  );
  $("clear-input")?.addEventListener("click", () => {
    if (busy || batch.locked || $("file-details").hidden) return;
    const pending = current?.submission;
    if (pending?.exportInput) {
      // Only a saved snapshot can be retried after the local file is gone.
      if (pending.snapshotId) pending.exportInput = null;
      else {
        clearSelection();
        rememberAnalysis(null);
      }
    }
    clearInput();
    models.updateActions();
    $("export-file").focus();
  });
  $("try-example").addEventListener("click", () =>
    chooseExample().catch(error => notice(error.message, true)),
  );
  $("retry-validation").addEventListener("click", () => {
    const failed = validationRetry;
    if (!failed || !prepareInput()) return;
    void validateInput(failed.name, failed.read);
    $("file-name").focus();
  });
  const dropZone = $("drop-zone");
  ["dragenter", "dragover"].forEach((name) =>
    dropZone.addEventListener(name, (event) => {
      if (!Array.from(event.dataTransfer?.types || []).includes("Files")) return;
      event.preventDefault();
      dropZone.classList.add("dragging");
    }),
  );
  dropZone.addEventListener("dragleave", event => {
    if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("dragging");
  });
  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
    chooseFiles(event.dataTransfer.files).catch((error) => notice(error.message, true));
  });
  $("classify").addEventListener("click", submit);
  $("rerun").addEventListener("click", rerun);
  $("retry").addEventListener("click", () => {
    notice();
    const action = retryAction;
    retry(null);
    if (action) action().catch((error) => notice(error.message, true));
  });
  $("cancel").addEventListener("click", async () => {
    const selection = current;
    if (!selection?.job || selection.cancelling || !session.value) return;
    const job = selection.job;
    selection.cancelling = true;
    stopPolling();
    $("cancel").disabled = true;
    try {
      await session.json(`/api/v1/jobs/${job}/cancel`, { method: "POST" });
      if (current === selection) await poll(selection);
    } catch (error) {
      if (current === selection) {
        notice(error.message, true);
        if (visible) timer = setTimeout(() => poll(selection), Math.max(POLL_MS, error.retryAfter || 0));
      }
    } finally {
      selection.cancelling = false;
      if (current === selection) $("cancel").disabled = selection.job === null;
    }
  });
  $("download-json").addEventListener("click", () => {
    if (!result) return;
    const link = document.createElement("a");
    link.href = `/api/v1/analyses/${current.id}/result`;
    link.download = `regimex-analysis-${current.id}.json`;
    link.click();
  });
  $("delete-analysis").addEventListener("click", () => {
    if (busy || !current?.metadata || !finished(current.metadata.job)) return;
    return deleteAnalysis(current.id, $("analysis-title").textContent);
  });
  function clearSelection() {
    stopPolling();
    clearReport();
    clearCancellation();
    clearFailure();
    queue.reset();
    current = result = null;
    retry(null);
    $("analysis-panel").hidden = true;
    if (!$("workspace").hidden) document.title = "Analyses · Regimex";
    $("delete-analysis").hidden = true;
    $("result-summary").replaceChildren();
    $("analysis-identity").textContent = "";
    $("job-detail").textContent = "";
    models.updateActions();
    history.markSelected();
  }

  function forgetDeleted(target) {
    batch.forgetDeleted(target);
    if (target.kind === "experiment" && snapshot?.snapshot_id === target.id) {
      snapshot = null;
      if (!exportInput) clearInput();
      models.updateActions();
    }
    const affected = current && (target.kind === "analysis" ? current.id === target.id
      : current.metadata?.snapshot_id === target.id);
    if (affected) {
      clearSelection();
      rememberAnalysis(null);
    } else if (target.kind === "analysis") comparison.forgetAnalysis(target.id);
  }
  function setMetadata(selection, metadata) {
    selection.metadata = metadata;
    $("analysis-title").textContent = metadata.instrument_ids?.join(", ") || "Analysis";
    if (visible) updateTitle();
  }

  function updateTitle() {
    document.title = (current?.metadata?.run_id || $("analysis-title").textContent) + " · Analyses · Regimex";
  }
  function refreshSaved(background = false) {
    if (background && current?.lastRead != null && Date.now() - current.lastRead < POLL_MS) return;
    if (!read && current?.metadata && !current.follow && !current.cancelling) return poll(current);
  }
  return {reset, refreshSaved, open: openAnalysis, restoreRejectedRerun, chooseExperiment, setVisible,
    clearSelection, forgetDeleted, updateTitle, get current() { return current; },
    get busy() { return busy; }, get uploadReady() { return Boolean(exportInput || snapshot) || batch.ready; },
    get batchLocked() { return batch.locked; }};
}
