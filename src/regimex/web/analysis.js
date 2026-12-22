import {$, analysisStateLabel, launchSourceLabel, notice} from "./ui.js";
import {createQueueStatus} from "./queue-status.js";
import {automaticRetryMessage, isTransientRequestError} from "./request-retry.js";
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

function validInstruments(ids) {
  // API identifiers preserve whitespace and count Unicode code points. Exclude lone surrogates.
  return Array.isArray(ids) && ids.length > 0 && ids.length <= 2 &&
    ids.every(id => typeof id === "string" && /^\P{Cs}{1,128}$/u.test(id)) &&
    new Set(ids).size === ids.length;
}

function validStepCount(steps) {
  return Number.isSafeInteger(steps) && steps >= 1 && steps <= 4096;
}

function sameModel(pinned, actual) {
  return ["model_version_id", "bundle_sha256", "inference_policy_sha256"].every(key =>
    pinned?.[key] == null || actual?.[key] === pinned[key]);
}

function consistentGrid(previous, instruments, steps) {
  const known = previous?.instrument_ids;
  return (previous?.step_count == null || previous.step_count === steps) &&
    (!known?.length || (known.length === instruments.length && known.every((id, i) => id === instruments[i])));
}

function statusWithGrid(previous, status) {
  // During a rolling upgrade, an older replica may omit known grid summaries.
  const ids = status.instrument_ids ?? [];
  const steps = status.step_count ?? previous?.step_count;
  if (!Array.isArray(ids) || (ids.length && !validInstruments(ids)) ||
      (steps != null && !validStepCount(steps)))
    throw new Error("The selected analysis has an inconsistent observation grid.");
  const instruments = ids.length ? ids : previous?.instrument_ids ?? [];
  if (!consistentGrid(previous, instruments, steps))
    throw new Error("The observation grid changed while checking this analysis. Refresh to try again.");
  return {...status, instrument_ids: instruments, step_count: steps};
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

  function sameAnalysisInputs(previous, next) {
    return ["snapshot_id", "snapshot_sha256", "source_id", "run_id", "source_snapshot_id"].every(key => previous[key] == null || next[key] === previous[key]) &&
      (previous.job.operation_id == null || next.job?.operation_id === previous.job.operation_id) &&
      sameModel(previous.job.model, next.job?.model);
  }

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
    clearValidation();
    stopPolling();
    clearReport();
    clearCancellation();
    clearFailure();
    queue.reset();
    current = snapshot = result = exportInput = retryAction = null;
    batch.clear();
    busy = false;
    $("export-file").value = "";
    $("file-details").hidden = true;
    $("analysis-panel").hidden = true;
    $("delete-analysis").hidden = true;
    $("result-summary").replaceChildren();
    $("analysis-identity").textContent = "";
    $("job-detail").textContent = "";
    $("file-name").textContent = "";
    $("file-summary").textContent = "";
    models.updateActions();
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

  function clearValidation() {
    validation?.abort();
    validation = null;
    validationRetry = null;
    $("retry-validation").hidden = true;
  }

  function prepareInput() {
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
    clearValidation();
    exportInput = snapshot = null;
    batch.clear();
    $("file-details").hidden = true;
    notice();
    return true;
  }

  function showInput(name, details) {
    $("file-summary").classList.remove("error");
    $("file-name").textContent = name;
    $("file-summary").textContent = details.filter(Boolean).join(" · ");
    $("file-details").hidden = false;
    models.updateActions();
  }

  function chooseExperiment(experiment, snapshotLabel) {
    if (!prepareInput()) return;
    snapshot = experiment;
    $("export-file").value = "";
    showInput(experiment.display_name || experiment.run_id, ["Saved experiment",
      experiment.display_name && experiment.run_id, snapshotLabel,
      experiment.step_count != null && `${experiment.step_count.toLocaleString()} steps`,
      experiment.instrument_ids.join(", ")]);
    $("file-name").focus();
  }

  async function validateInput(name, readContents) {
    const request = new AbortController();
    validation = request;
    const {signal} = request;
    showInput(name, ["Checking export…"]);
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
      showInput(name, ["Ready", validated.run_id, `${validated.step_count.toLocaleString()} steps`,
        validated.instrument_ids.join(", ")]);
    } catch (error) {
      if (signal.aborted) return;
      showInput(name, [error.message]);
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
    if (!files.length || !prepareInput()) return;
    const selected = Array.from(files);
    if (selected.length > 1) batch.choose(selected);
    else if (selected.length) await validateInput(selected[0].name, () => readExportInput(selected[0]));
  }

  async function readExample(signal) {
    const response = await session.request("/examples/mixed-market.json", {signal});
    return describeExport(await response.text());
  }

  async function chooseExample() {
    if (!prepareInput()) return;
    $("export-file").value = "";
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
      || !["succeeded", "failed", "cancelled"].includes(saved.job.state)) return;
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
      const recoverable = isTransientRequestError(error);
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
    const selection = { id, job: null, cancelling: false, follow: true, retryDelay: POLL_MS };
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
    let value;
    try {
      value = accepted?.job ? accepted
        : await session.json(`/api/v1/analyses/${id}`, {signal: controller.signal});
      if (!active()) return;
      if ((value.analysis_id != null && value.analysis_id !== id) ||
          (value.job?.resource_id != null && value.job.resource_id !== id) ||
          (value.job?.kind != null && value.job.kind !== "analysis") ||
          (selection.metadata && !sameAnalysisInputs(selection.metadata, value)))
        throw new Error("The service returned a different analysis. Refresh to try again.");
      const job = value.job;
      if (!job || !["queued", "running", "cancel_requested", "succeeded", "failed", "cancelled"].includes(job.state) ||
          (job.state !== "succeeded" && (value.result_available || value.report_available)))
        throw new Error("The service returned an inconsistent analysis status. Refresh to try again.");
      value = statusWithGrid(selection.metadata, value);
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
      $("job-state").textContent = analysisStateLabel(job.state);
      $("job-state").dataset.state = job.state;
      const pending = ["queued", "running", "cancel_requested"].includes(job.state);
      $("delete-analysis").hidden = pending;
      $("progress").hidden = !pending;
      selection.job = pending && job.state !== "cancel_requested" ? job.operation_id : null;
      $("cancel").hidden = selection.job === null;
      $("cancel").disabled = selection.cancelling || selection.job === null;
      $("job-detail").textContent =
        job.failure?.message ||
        (job.state === "failed"
          ? "The analysis failed before a result could be saved."
          : job.state === "succeeded"
          ? (!value.result_available ? "The analysis finished, but its saved result is unavailable."
            : !value.report_available ? "The HTML report is unavailable. You can download the JSON result." : "")
          : job.state === "cancelled"
            ? "This analysis was cancelled."
            : job.state === "cancel_requested"
              ? "Cancelling the analysis."
              : stages[job.stage] || "Processing the analysis.");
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
        if (!savedReport) await showResult(selection, value, active, controller.signal);
        if (!active()) return;
        await onResultReady();
        if (!active()) return;
      }
      if (result && !value.result_available) {
        result = null;
        clearReport();
        $("result").hidden = true;
      }
      selection.retryDelay = POLL_MS;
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
      $("job-guidance").textContent = selection.follow ? automaticRetryMessage(error) : error.message;
      $("job-guidance").hidden = false;
      retry(() => poll(selection));
      if (selection.follow) {
        if (error.retryAfter) selection.readAfter = Date.now() + error.retryAfter;
        timer = setTimeout(() => poll(selection), Math.max(selection.retryDelay, error.retryAfter || 0));
        selection.retryDelay = Math.min(selection.retryDelay * 2, 30000);
      }
    } finally {
      if (read === controller) read = null;
    }
  }

  async function showResult(selection, metadata, active, signal) {
    const id = selection.id;
    let instruments = metadata.instrument_ids;
    let steps = metadata.step_count;
    if (!instruments?.length || steps == null) {
      // Snapshots created before grid summaries were stored only carry this in the result.
      const data = await session.json(`/api/v1/analyses/${id}/result`, {signal});
      if (!active()) return;
      if (data?.result_version !== "2.0" || data.analysis_id !== id ||
          (metadata.snapshot_id != null && data.snapshot_id !== metadata.snapshot_id) ||
          (metadata.snapshot_sha256 != null && data.snapshot_sha256 !== metadata.snapshot_sha256) ||
          (metadata.source_id != null && data.source?.source_id !== metadata.source_id) ||
          (metadata.run_id != null && data.source?.run_id !== metadata.run_id) ||
          (metadata.source_snapshot_id != null && data.source?.snapshot_id !== metadata.source_snapshot_id) ||
          !sameModel(metadata.job.model, data.model))
        throw new Error("The result belongs to a different analysis or experiment. Refresh to try again.");
      const version = data.analysis?.version;
      if (!["2.0", "2.1", "2.2", "2.3"].includes(version) ||
          data.decoder_version !== (version === "2.3" ? "duration-viterbi/1.1" : "duration-viterbi/1.0"))
        throw new Error("The saved decoder does not match the analysis profile.");
      instruments = Array.isArray(data.instruments) ? data.instruments.map(item => item?.instrument_id) : [];
      steps = data.time_grid?.step_count;
      if (!validStepCount(steps) || !validInstruments(instruments) || !consistentGrid(metadata, instruments, steps))
        throw new Error("The saved result has an inconsistent observation grid.");
      setMetadata(selection, {...metadata, instrument_ids: instruments, step_count: steps});
    }
    result = metadata.result_available;
    $("result-summary").replaceChildren();
    [
      ["Instruments", instruments.join(", ")],
      ["Time steps", steps],
    ].forEach(([name, value]) => {
      const item = document.createElement("div");
      const term = document.createElement("dt");
      term.textContent = name;
      const description = document.createElement("dd");
      description.textContent = String(value);
      item.append(term, description);
      $("result-summary").append(item);
    });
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
    if (busy || !current?.metadata || !["succeeded", "failed", "cancelled"].includes(current.metadata.job.state)) return;
    return deleteAnalysis(current.id, $("analysis-title").textContent);
  });
  function clearSelection() {
    stopPolling();
    clearReport();
    clearCancellation();
    clearFailure();
    queue.reset();
    current = result = retryAction = null;
    $("analysis-panel").hidden = true;
    if (!$("workspace").hidden) document.title = "Analyses · Regimex";
    $("delete-analysis").hidden = true;
    $("result-summary").replaceChildren();
    $("analysis-identity").textContent = "";
    models.updateActions();
    history.markSelected();
  }

  function forgetDeleted(target) {
    batch.forgetDeleted(target);
    if (target.kind === "experiment" && snapshot?.snapshot_id === target.id) {
      snapshot = null;
      if (!exportInput) $("file-details").hidden = true;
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
