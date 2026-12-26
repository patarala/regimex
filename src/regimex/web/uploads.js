import {checkedAnalysisJob} from "./analysis-status.js";
import {finished, jobStateLabel} from "./job-state.js";
import {$} from "./ui.js";
import {automaticRetryMessage, isTransientRequestError, submissionRejected} from "./request-retry.js";
import {checkExportReceipt, readExportInput} from "./export-input.js";

const ACTIVE_LIMIT = 2;
const POLL_MS = 2000;

// An accepted analysis with an unreadable status can still be running.
function holdsSlot(row) {
  return row.phase === "active" || row.phase === "unavailable";
}

function fileRow(file, openAnalysis, retryRow) {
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
  retry.hidden = true;
  const entry = {file, phase: "pending", snapshotId: null, analysis: null,
    key: crypto.randomUUID(), detail, open, retry};
  open.addEventListener("click", () => openAnalysis(entry.analysis.analysis_id));
  retry.addEventListener("click", () => retryRow(entry));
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
    current = {rows: files.map(file => fileRow(file, openAnalysis, retryRow)), model: null, workspace: session.epoch,
      paused: "", processing: false, resumeAfterCompletion: false, readDelay: 0};
    $("batch-panel").hidden = false;
    $("classify").textContent = `Analyze ${files.length} files`;
    render(current);
  }
  function render(batch) {
    let pending = 0, active = 0, failed = 0, unavailable = 0;
    for (const row of batch.rows) {
      if (row.phase === "pending") pending++;
      else if (row.phase === "active") active++;
      else if (row.phase === "failed") failed++;
      else if (row.phase === "unavailable") unavailable++;
      row.retry.hidden = !["failed", "cancelled", "unavailable"].includes(row.phase);
      if (!row.retry.hidden) {
        const check = row.phase === "unavailable";
        const label = check ? "Check status" : "Retry analysis";
        row.retry.textContent = label;
        row.retry.setAttribute("aria-label", label + " for " + row.file.name);
        row.retry.disabled = !check && Boolean(batch.paused);
      }
    }
    $("classify").hidden = Boolean(batch.model);
    $("batch-retry").hidden = Boolean(batch.paused || pending || active || unavailable || !failed);
    $("batch-resume").hidden = !batch.paused;
    const progress = batch.model
      ? `${batch.rows.length - pending - active - unavailable} of ${batch.rows.length} finished · ${batch.model}.`
      : `${batch.rows.length} files selected.`;
    const next = batch.paused || (batch.model && pending
      ? "Keep this batch open to submit the remaining files." : "");
    const unknown = unavailable ? unavailable + (unavailable === 1 ? " status unknown." : " statuses unknown.") : "";
    $("batch-status").textContent = [progress, unknown, next].filter(Boolean).join(" ");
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
    row.analysis = {...accepted, snapshot_id: row.snapshotId,
      job: {...accepted.job, model: accepted.job?.model ?? {model_version_id: batch.model}}};
    row.phase = "active";
    row.detail.textContent = jobStateLabel(accepted.job?.state || "queued");
    row.open.hidden = false;
  }
  async function submitPending(batch) {
    let changed = false;
    const slots = ACTIVE_LIMIT - batch.rows.filter(holdsSlot).length;
    const ready = batch.rows.filter(row => row.phase === "pending").slice(0, slots);
    for (const row of ready) {
      try {
        await submit(batch, row);
        changed ||= Boolean(row.snapshotId);
      } catch (error) {
        row.detail.textContent = error.message;
        if (!submissionRejected(error)) {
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
        const id = row.analysis.analysis_id;
        const result = await session.json(`/api/v1/analyses/${id}`, {signal: controller.signal});
        if (current !== batch || controller.signal.aborted || row.phase !== "active") return;
        const job = checkedAnalysisJob(result, id, row.analysis);
        row.open.hidden = false;
        row.detail.textContent = job.failure?.message
          ? `${jobStateLabel(job.state)} · ${job.failure.message}` : jobStateLabel(job.state);
        if (finished(job)) {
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
          row.open.hidden = true;
          if (error.status === 404) {
            row.phase = "missing";
            releaseSlot();
          } else row.phase = "unavailable";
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
    const active = batch.rows.some(row => row.phase === "active");
    const pending = batch.rows.some(row => row.phase === "pending");
    if (!needsPolling(batch)) return;
    const canSubmit = !batch.paused && pending && batch.rows.filter(holdsSlot).length < ACTIVE_LIMIT;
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
  function retryRow(row) {
    if (!current?.rows.includes(row)) return;
    if (row.phase !== "unavailable") return retryFailed(row);
    row.phase = "active";
    row.detail.textContent = "Checking status…";
    render(current);
    return advance(current);
  }
  function retryFailed(only = null) {
    if (!current || current.paused) return;
    const rows = current.rows.filter(row => only ? row === only && ["failed", "cancelled"].includes(row.phase) : row.phase === "failed");
    if (!rows.length) return;
    for (const row of rows) {
      // A confirmed terminal failure needs a new analysis of the saved snapshot.
      row.key = crypto.randomUUID();
      row.analysis = null;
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
      const matches = target.kind === "analysis" ? row.analysis?.analysis_id === target.id
        : row.snapshotId === target.id;
      if (matches) {
        released ||= holdsSlot(row);
        row.phase = "deleted";
        row.open.hidden = true;
        row.detail.textContent = "Deleted";
      }
    }
    if (released) {
      if (current.resumeAfterCompletion) {
        current.paused = "";
        current.resumeAfterCompletion = false;
      }
      void advance(current);
    }
    render(current);
  }
  return {choose, clear, forgetDeleted, setVisible, start, ownsRequest: key => current?.rows.some(row => row.key === key),
    get selected() { return Boolean(current); },
    get ready() { return Boolean(current && !current.model); },
    get locked() { return Boolean(current?.model); }};
}
