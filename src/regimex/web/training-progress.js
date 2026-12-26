import {$} from "./ui.js";
import {automaticRetryMessage, createBackoff, InvalidResponse, isTransientRequestError} from "./request-retry.js";
import {isImported} from "./training-import.js";

const coordinates = {candidates: "regularization", epochs: "epoch", updates: "update", fits: "trees"};

export function createTrainingProgress(session, metrics) {
  const notice = $("training-progress-notice");
  let current = null;

  function stop() {
    current?.request?.abort();
    current = null;
    notice.hidden = true;
  }

  async function poll(path, attempt, policy) {
    if (!current || current.attempt !== attempt || current.path !== path) {
      stop();
      metrics.clear();
      current = {path, attempt, cursor: 0, history: Object.create(null), request: null, retryAt: 0};
    }
    const state = current;
    if (state.request || document.hidden || Date.now() < state.retryAt) return;
    const request = new AbortController();
    state.request = request;
    const timeout = setTimeout(() => request.abort(), 15000);
    let changed = false;
    try {
      do {
        const url = path + "?attempt=" + attempt + "&after=" + state.cursor;
        const page = await session.json(url, {signal: request.signal});
        if (state !== current || request.signal.aborted) return;
        notice.hidden = true;
        if (page.attempt !== attempt) {
          stop();
          metrics.clear();
          return;
        }
        if (!page.history || typeof page.history !== "object" || Array.isArray(page.history))
          throw new Error("Missing training progress history.");
        const groups = Object.entries(page.history);
        if (typeof page.has_more !== "boolean" || !Number.isSafeInteger(page.cursor) || page.cursor < state.cursor ||
            (page.has_more && page.cursor === state.cursor) ||
            groups.some(([series, rows]) => !Object.hasOwn(coordinates, series) || !Array.isArray(rows) ||
              rows.some(row => !Number.isFinite(row?.[coordinates[series]]) || row[coordinates[series]] <= 0)) ||
            groups.reduce((count, [, rows]) => count + rows.length, 0) !== page.cursor - state.cursor)
          throw new Error("Incomplete training progress page.");
        if (page.cursor === state.cursor) break;
        const firstPage = state.cursor === 0;
        for (const [key, rows] of groups) {
          (state.history[key] ??= []).push(...rows);
        }
        state.cursor = page.cursor;
        changed = true;
        if (!page.has_more || document.hidden) break;
        if (firstPage) {
          metrics.show(state.history, null, policy);
          changed = false;
        }
      } while (state === current);
    } catch (error) {
      if (state === current) {
        notice.hidden = false;
        if (isTransientRequestError(error)) {
          notice.textContent = automaticRetryMessage(error);
          if (error.retryAfter) state.retryAt = Date.now() + error.retryAfter;
        } else {
          state.retryAt = Infinity;
          if (error.status === 403 || error.status === 404) {
            changed = false;
            state.history = Object.create(null);
            metrics.clear();
          }
          notice.textContent = "Live charts are unavailable for this attempt. " + error.message;
        }
      }
    } finally {
      clearTimeout(timeout);
      state.request = null;
      if (changed && state === current) metrics.show(state.history, null, policy);
    }
  }
  return {stop, poll};
}

// Saved history is independent of evaluation polling. A slow chart read can
// span several polls and must not restart each time the run is refreshed.
export function createSavedMetrics({session, metrics, lostRunAccess}) {
  const link = $("training-metric-data");
  const notice = $("training-metric-error");
  let current = null, pausedAt = null;

  function hideDownload() {
    link.hidden = true;
    link.removeAttribute("href");
    link.removeAttribute("download");
  }

  function invalidate(force) {
    if (!current || (!force && !current.done)) return;
    clearTimeout(current.timer);
    current.request.abort();
    current.resume?.();
    current = null;
  }

  function reset() {
    invalidate(true);
    pausedAt = null;
    notice.hidden = true;
    hideDownload();
  }

  function pause(revision) {
    pausedAt = revision;
  }

  function confirmAccess(revision) {
    if (pausedAt === null || revision <= pausedAt) return;
    pausedAt = null;
    current?.resume?.();
  }

  function read(path, run) {
    const model = run.training.model_version_id;
    if (current?.path === path && current.model === model) return;
    invalidate(true);
    const account = session.epoch;
    const state = {path, model, request: new AbortController(), timer: null, done: false};
    current = state;
    const valid = () => current === state && session.epoch === account;
    const retry = createBackoff(2500);

    async function waitForAccess() {
      while (valid() && (document.hidden || pausedAt !== null))
        await new Promise(resolve => { state.resume = resolve; });
    }

    async function load() {
      if (state.timer !== null) await waitForAccess();
      if (!valid()) return;
      try {
        const result = await session.json(path, {signal: state.request.signal});
        await waitForAccess();
        if (!valid()) return;
        if (!result?.model_version_id || result.model_version_id !== model)
          throw new InvalidResponse("The metrics do not identify this model. Refresh the run.");
        const policy = isImported(run) ? run.training.configuration?.training_policy : run.training.policy;
        metrics.show(result.history, result, policy, run.training.architecture_id);
        link.href = path;
        link.download = "training-" + run.run_id + "-metrics.json";
        link.hidden = false;
        notice.hidden = true;
        state.done = true;
      } catch (error) {
        if (!valid()) return;
        if (error.status === 403) return lostRunAccess(error);
        await waitForAccess();
        if (!valid()) return;
        // A temporary outage leaves a verified chart usable. Missing or
        // conflicting evidence invalidates both the chart and its download.
        if (error.status === 404 || error instanceof InvalidResponse) {
          metrics.clear();
          hideDownload();
        }
        const again = isTransientRequestError(error);
        state.done = !again;
        notice.textContent = "Could not load training metrics. " + (again ? automaticRetryMessage(error) : error.message);
        notice.classList.toggle("error", !again);
        notice.hidden = false;
        if (again) state.timer = setTimeout(load, retry.next(error));
      }
    }
    void load();
  }

  return {read, pause, confirmAccess, invalidate, reset};
}
