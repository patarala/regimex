import {$} from "./ui.js";

const QUEUE_CHECK_INTERVAL = 15000;
const queuedStages = {
  retry_pending: "Waiting to retry",
  retry_wait: "Waiting to retry",
  recovery_pending: "Waiting to restart after a worker interruption",
};

export function queuedStageLabel(stage, fallback) {
  return queuedStages[stage] || fallback;
}

export function createQueueStatus({session, getSelection}) {
  let queueStatus = null;
  let queueCheckPending = null;
  let nextCheck = -Infinity;
  function reset() {
    queueCheckPending?.abort();
    queueStatus = queueCheckPending = null;
    nextCheck = -Infinity;
  }

  function queueWait(job) {
    const since = Date.parse(job.updated_at || job.created_at);
    const seconds = Math.max(0, Math.floor((Date.now() - since) / 1000));
    if (!Number.isFinite(seconds)) return "";
    if (seconds < 60) return `${seconds}s`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
    return `${Math.floor(seconds / 3600)}h ${Math.floor(seconds % 3600 / 60)}m`;
  }

  function showQueueStatus(selection) {
    if (selection?.metadata?.job.state !== "queued") return;
    const job = selection.metadata.job;
    const duration = queueWait(job);
    const waiting = queuedStageLabel(job.stage, "Waiting to start");
    const message = queueCheckPending ? "Checking worker availability…"
      : Date.now() < nextCheck ? queueStatus?.message : null;
    $("job-detail").textContent = `${waiting}${duration ? ` · ${duration}` : ""}.`
      + (message ? " " + message : "");
  }

  function checkQueueStatus(selection, longWait) {
    if (!longWait || queueCheckPending || Date.now() < nextCheck) {
      showQueueStatus(selection);
      return;
    }
    const workspace = session.epoch;
    const check = new AbortController();
    queueCheckPending = check;
    nextCheck = Date.now() + QUEUE_CHECK_INTERVAL;
    showQueueStatus(selection);
    // Queue diagnostics are advisory; normal polling and result loading remain independent.
    void session.json("/api/v1/service-status", {signal: check.signal}).then((value) => {
      if (workspace === session.epoch && queueCheckPending === check) queueStatus = value;
    }).catch(error => {
      if (workspace === session.epoch && queueCheckPending === check) {
        if (error.retryAfter) nextCheck = Math.max(nextCheck, Date.now() + error.retryAfter);
        queueStatus = {message: "Worker availability could not be checked."};
      }
    }).finally(() => {
      if (queueCheckPending !== check) return;
      queueCheckPending = null;
      if (workspace === session.epoch) showQueueStatus(getSelection());
    });
  }
  return {reset, check: checkQueueStatus};
}
