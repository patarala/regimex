import {$} from "./ui.js";
import {automaticRetryMessage, isTransientRequestError} from "./request-retry.js";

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
