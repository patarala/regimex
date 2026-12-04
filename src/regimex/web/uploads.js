import {$, analysisStateLabel} from "./ui.js";
import {automaticRetryMessage, isTransientRequestError} from "./session.js";

const MAX_BYTES = 16 * 1024 * 1024;
const ACTIVE_LIMIT = 2;
const POLL_MS = 2000;

export async function readExportInput(file) {
  if (file.size > MAX_BYTES)
    throw new Error("The export exceeds 16 MiB. Choose an export within the supported limit.");
  if (!file.size) throw new Error("The selected file is empty.");
  const bytes = await file.arrayBuffer();
  let text;
  try {
    text = new TextDecoder("utf-8", {fatal: true}).decode(bytes);
  } catch {
    throw new Error("Save the export as UTF-8 and choose it again.");
  }
  return describeExport(text);
}

// An open tab may still have the upload form that consumes the original text directly.
export async function readExport(file) {
  return (await readExportInput(file)).text;
}

export function describeExport(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error("Choose a valid JSON export.");
  }
  if (data?.schema_version !== "2.1")
    throw new Error("This file is not a supported experiment export.");
  if (data.instruments != null && !Array.isArray(data.instruments))
    throw new Error("The instruments field must be a list of instruments.");
  return {text, digest: data.content_sha256, source: data.source, steps: data.time_grid?.step_count,
    instruments: data.instruments?.map(item => item?.instrument_id)};
}

// Keep the original text for upload. Re-encoding JSON in the browser can change digest-bound numbers.
export function checkExportReceipt(input, receipt, grid = false) {
  if ((input.digest != null && receipt?.content_sha256 !== input.digest) ||
      (input.source && (receipt?.source_id !== input.source.source_id || receipt?.run_id !== input.source.run_id ||
        receipt?.source_snapshot_id !== input.source.snapshot_id)))
    throw new Error("The service confirmed a different experiment. Retry before continuing.");
  if (grid && ((input.steps != null && receipt.step_count !== input.steps) || (input.instruments &&
      (!Array.isArray(receipt.instrument_ids) || receipt.instrument_ids.length !== input.instruments.length ||
       input.instruments.some((id, i) => receipt.instrument_ids[i] !== id)))))
    throw new Error("The confirmed grid differs from the selected export. Retry before continuing.");
}

function fileRow(file, openAnalysis, retryFailed) {
  const row = document.createElement("li");
  const name = document.createElement("strong");
  name.textContent = file.name;
  name.setAttribute("dir", "auto");
  const detail = document.createElement("span");
  detail.textContent = "Ready";
  const open = document.createElement("button");
  open.type = "button";
  open.className = "quiet";
  open.textContent = "Open analysis";
  open.setAttribute("aria-label", `Open analysis for ${file.name}`);
  open.hidden = true;
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "quiet";
  retry.textContent = "Retry analysis";
  retry.setAttribute("aria-label", `Retry analysis for ${file.name}`);
  retry.hidden = true;
  const entry = {file, phase: "pending", snapshotId: null, analysisId: null,
    key: crypto.randomUUID(), detail, open, retry};
  open.addEventListener("click", () => openAnalysis(entry.analysisId));
  retry.addEventListener("click", () => retryFailed(entry));
  row.append(name, detail, open, retry);
  $("batch-files").append(row);
  return entry;
}

export function createBatch({session, openAnalysis, updateActions, refreshHistory, submissions}) {
  let current = null;
  let timer = null;
  let read = null;
  let visible = true;

  function needsPolling(batch) {
    // While files still await submission, the batch needs to see when a slot is free.
    return visible || ((!batch.paused || batch.resumeAfterCompletion) &&
      batch.rows.some(row => row.phase === "pending"));
  }
  function setVisible(next) {
    if (visible === next) return;
    visible = next;
    if (!current?.model) return;
    if (!needsPolling(current)) {
      clearTimeout(timer);
      read?.abort();
    } else if (next && !current.processing) {
      void advance(current);
    }
  }

  function clear() {
    read?.abort();
    current = null;
    clearTimeout(timer);
    $("batch-panel").hidden = true;
    $("batch-files").replaceChildren();
    $("batch-status").textContent = "";
    $("classify").hidden = false;
    $("classify").textContent = "Analyze";
    updateActions();
    submissions.render();
  }
  function choose(files) {
    current = {rows: files.map(file => fileRow(file, openAnalysis, retryFailed)), model: null, workspace: session.epoch,
      paused: "", processing: false, resumeAfterCompletion: false, readDelay: 0};
    $("batch-panel").hidden = false;
    $("classify").textContent = `Analyze ${files.length} files`;
    render(current);
  }
  function render(batch) {
    let pending = 0, active = 0, failed = 0;
    for (const row of batch.rows) {
      if (row.phase === "pending") pending++;
      else if (row.phase === "active") active++;
      else if (row.phase === "failed") failed++;
      row.retry.hidden = !["failed", "cancelled"].includes(row.phase);
      row.retry.disabled = Boolean(batch.paused);
    }
    $("classify").hidden = Boolean(batch.model);
    $("batch-retry").hidden = Boolean(batch.paused || pending || active)
      || !failed;
    $("batch-resume").hidden = !batch.paused;
    const progress = batch.model
      ? `${batch.rows.length - pending - active} of ${batch.rows.length} finished · ${batch.model}.`
      : `${batch.rows.length} files selected.`;
    const next = batch.paused || (batch.model && pending
      ? "Keep this batch open to submit the remaining files." : "");
    $("batch-status").textContent = [progress, next].filter(Boolean).join(" ");
    updateActions();
  }
  function pause(batch, error, mayResume = false) {
    batch.paused = error.message;
    batch.resumeAfterCompletion = mayResume;
    if (error.retryAfter) batch.readAfter = Math.max(batch.readAfter || 0, Date.now() + error.retryAfter);
  }
  async function submit(batch, row) {
    if (!row.snapshotId) {
      let input;
      try {
        input = await readExportInput(row.file);
      } catch (error) {
        row.phase = "invalid";
        row.detail.textContent = error.message;
        return;
      }
      if (current !== batch) return;
      row.detail.textContent = "Uploading";
      const uploaded = await session.json("/api/v1/snapshots", {method: "POST", body: input.text});
      checkExportReceipt(input, uploaded);
      row.snapshotId = uploaded.snapshot_id;
    }
    if (current !== batch) return;
    row.detail.textContent = "Submitting";
    const accepted = await submissions.request({snapshotId: row.snapshotId, model: batch.model,
      key: row.key, batch: true, label: row.file.name});
    if (batch.model === "active") batch.model = accepted.job.model.model_version_id;
    row.analysisId = accepted.analysis_id;
    row.phase = "active";
    row.detail.textContent = analysisStateLabel(accepted.job?.state || "queued");
    row.open.hidden = false;
  }
  async function submitPending(batch) {
    let changed = false;
    const active = batch.rows.filter(row => row.phase === "active").length;
    const ready = batch.rows.filter(row => row.phase === "pending").slice(0, ACTIVE_LIMIT - active);
    for (const row of ready) {
      try {
        await submit(batch, row);
        changed ||= Boolean(row.snapshotId);
      } catch (error) {
        row.detail.textContent = error.message;
        if (isTransientRequestError(error)) {
          // The server may already have accepted an unconfirmed request. Keep its key.
          pause(batch, error, error.status === 429 && Boolean(row.snapshotId));
        } else row.phase = "invalid";
        changed ||= Boolean(row.snapshotId);
      }
      if (current !== batch || batch.paused) break;
    }
    return changed;
  }
  async function pollAccepted(batch) {
    if (current !== batch || !needsPolling(batch)) return false;
    const controller = new AbortController();
    read = controller;
    let changed = false;
    let unavailable = false;
    let retryAfter = 0;
    const active = batch.rows.filter(row => row.phase === "active");
    function releaseSlot() {
      changed = true;
      if (batch.resumeAfterCompletion) {
        batch.paused = "";
        batch.resumeAfterCompletion = false;
      }
    }
    await Promise.all(active.map(async row => {
      try {
        const result = await session.json(`/api/v1/analyses/${row.analysisId}`, {signal: controller.signal});
        if (current !== batch || controller.signal.aborted || row.phase !== "active") return;
        if ((result.analysis_id != null && result.analysis_id !== row.analysisId) ||
            (result.snapshot_id != null && result.snapshot_id !== row.snapshotId) ||
            (result.job?.resource_id != null && result.job.resource_id !== row.analysisId) ||
            (result.job?.model?.model_version_id != null && result.job.model.model_version_id !== batch.model))
          throw new Error("The service returned a different analysis.");
        const {job} = result;
        if (!job || !["queued", "running", "cancel_requested", "succeeded", "failed", "cancelled"].includes(job.state))
          throw new Error("The service returned an unknown analysis status.");
        row.detail.textContent = job.failure?.message
          ? `${analysisStateLabel(job.state)} · ${job.failure.message}` : analysisStateLabel(job.state);
        if (["succeeded", "failed", "cancelled"].includes(job.state)) {
          row.phase = job.state;
          releaseSlot();
        }
      } catch (error) {
        if (current !== batch || controller.signal.aborted || row.phase !== "active") return;
        row.detail.textContent = error.message;
        if (isTransientRequestError(error)) {
          row.detail.textContent = automaticRetryMessage(error);
          unavailable = true;
          retryAfter = Math.max(retryAfter, error.retryAfter || 0);
        } else {
          row.phase = "unavailable";
          row.open.hidden = true;
          if (error.status === 404) releaseSlot();
        }
      }
    }));
    if (read === controller) read = null;
    if (!controller.signal.aborted) {
      batch.readDelay = unavailable ? Math.min(Math.max(POLL_MS, batch.readDelay * 2), 30000) : 0;
      batch.readAfter = retryAfter ? Date.now() + retryAfter : 0;
    }
    return changed;
  }
  async function advance(batch) {
    if (current !== batch || batch.processing || !needsPolling(batch)) return;
    clearTimeout(timer);
    batch.processing = true;
    const submitted = !batch.paused && !(batch.readAfter > Date.now()) && await submitPending(batch);
    if (current !== batch) {
      if (submitted && batch.workspace === session.epoch) refreshHistory();
      return;
    }
    const completed = batch.readAfter > Date.now() ? false : await pollAccepted(batch);
    if (current !== batch) return;
    batch.processing = false;
    render(batch);
    if (submitted || completed) refreshHistory();
    const active = batch.rows.filter(row => row.phase === "active").length;
    const pending = batch.rows.some(row => row.phase === "pending");
    if (!needsPolling(batch)) return;
    const canSubmit = !batch.paused && pending && active < ACTIVE_LIMIT;
    if (active || canSubmit)
      timer = setTimeout(() => advance(batch), Math.max(canSubmit ? 0 : batch.readDelay || POLL_MS,
        (batch.readAfter || 0) - Date.now()));
  }
  function start(model) {
    if (!current || current.model || !model) return;
    current.model = model;
    render(current);
    return advance(current);
  }
  $("batch-resume").addEventListener("click", () => {
    if (!current?.paused) return;
    current.paused = "";
    current.resumeAfterCompletion = false;
    render(current);
    return advance(current);
  });
  function retryFailed(only = null) {
    if (!current || current.paused) return;
    const rows = current.rows.filter(row => only ? row === only && ["failed", "cancelled"].includes(row.phase) : row.phase === "failed");
    if (!rows.length) return;
    for (const row of rows) {
      // A confirmed terminal failure needs a new analysis of the saved snapshot.
      row.key = crypto.randomUUID();
      row.analysisId = null;
      row.phase = "pending";
      row.open.hidden = true;
      row.detail.textContent = "Ready";
    }
    render(current);
    return advance(current);
  }
  $("batch-retry").addEventListener("click", () => retryFailed());
  $("batch-close").addEventListener("click", () => {
    $("export-file").value = "";
    clear();
  });
  function forgetDeleted(target) {
    if (!current) return;
    let released = false;
    for (const row of current.rows) {
      const matches = target.kind === "analysis" ? row.analysisId === target.id
        : row.snapshotId === target.id;
      if (matches) {
        released ||= row.phase === "active";
        row.phase = "deleted";
        row.open.hidden = true;
        row.detail.textContent = "Deleted";
      }
    }
    if (current.resumeAfterCompletion && released) {
      current.paused = "";
      current.resumeAfterCompletion = false;
      void advance(current);
    }
    render(current);
  }
  return {choose, clear, forgetDeleted, setVisible, start, ownsRequest: key => current?.rows.some(row => row.key === key),
    get selected() { return Boolean(current); },
    get ready() { return Boolean(current && !current.model); },
    get locked() { return Boolean(current?.model); }};
}
