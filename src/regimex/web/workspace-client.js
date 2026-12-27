import {uuid} from "./workspace-location.js";
import {retryWait} from "./request-retry.js";

// Allow uploads extra time for the request body and object storage confirmation.
const readTimeout = 60_000;
const writeTimeout = 120_000;
const isSession = path => path === "/api/v1/session" || path.startsWith("/api/v1/session?");

function serverNow(response) {
  const sent = Date.parse(response.headers?.get("date"));
  return Number.isFinite(sent) ? sent : Date.now();
}

function sessionView(value, response) {
  const expires = typeof value?.expires_at === "string" ? Date.parse(value.expires_at) : NaN;
  const remaining = expires - serverNow(response);
  if (typeof value?.principal?.owner_id !== "string" || !value.principal.owner_id.trim() ||
      !["admin", "user"].includes(value.principal.role) ||
      typeof value.csrf_token !== "string" || !value.csrf_token.trim() ||
      !Number.isFinite(remaining) || remaining <= 0) {
    const error = new Error("The service returned an incomplete session. Sign in again.");
    error.invalidSession = true;
    throw error;
  }
  return {...value, localDeadline: Date.now() + remaining};
}

function timeoutError(method = "GET") {
  return new Error(["GET", "HEAD"].includes(method)
    ? "The service took too long to respond. Try again."
    : "The service did not confirm the change in time. Check its status before trying again.");
}

function retryError(error, wait) {
  return Object.assign(new Error(`${error.message} Retry in ${retryWait(wait)}.`), {
    status: error.status, busy: error.busy, retryReason: error.message, retryAfter: wait,
  });
}

function requestError(data, status) {
  const error = data?.error;
  if (status === 503 && error?.code === "capacity_limit")
    return "The service is busy handling other requests.";
  if (!error?.message && status === 503) return "The service is busy or temporarily unavailable.";
  if (!error?.message && status === 429) return "Too many requests. Please wait a moment.";
  const message = typeof error?.message === "string" && error.message.trim()
    ? error.message : `The service returned HTTP ${status}. Try again.`;
  if (error?.code !== "invalid_data" || !Array.isArray(error.details)) return message;
  const details = error.details.slice(0, 5).map((item) => {
    const location = Array.isArray(item?.location) ? item.location : [];
    const fields = location[0] === "body" ? location.slice(1) : location;
    const path = fields.filter(field => typeof field === "string" || Number.isInteger(field)).join(".").slice(0, 200);
    return `${path || "Request"}: ${typeof item?.message === "string" ? item.message.slice(0, 300) : "Invalid value"}`;
  });
  const total = Number.isSafeInteger(error.detail_count) ? error.detail_count : 0;
  const remaining = Math.max(total, error.details.length) - details.length;
  if (remaining > 0) details.push(`${remaining} more validation error${remaining === 1 ? "" : "s"}.`);
  return [message, ...details].join("\n");
}

export function createWorkspaceClient({getEpoch, getCsrf, expire}) {
  // Focus, navigation and poll timers can all retry the same read independently.
  const delayedReads = new Map();
  function delayRead(path, error, wait) {
    const now = Date.now();
    const until = Math.max(now + Math.min(wait, 2147483647), delayedReads.get(path)?.until || 0);
    delayedReads.set(path, {error, until});
    return retryError(error, until - now);
  }
  async function send(path, {method = "GET", body, headers = {}, signal} = {}) {
    const requestEpoch = getEpoch();
    if (method === "GET" && delayedReads.size) {
      const now = Date.now();
      for (const [key, read] of delayedReads) {
        if (read.until <= now) delayedReads.delete(key);
      }
      const pending = delayedReads.get(path);
      if (pending) throw retryError(pending.error, pending.until - now);
    }
    const options = {
      method,
      credentials: "same-origin",
      redirect: "error",
      cache: "no-store",
      headers: { ...headers },
      signal,
    };
    if (globalThis.AbortSignal?.timeout) {
      const timeout = AbortSignal.timeout(["GET", "HEAD"].includes(method) ? readTimeout : writeTimeout);
      if (!signal) options.signal = timeout;
      else if (AbortSignal.any) options.signal = AbortSignal.any([signal, timeout]);
    }
    if (body !== undefined) {
      options.body = typeof body === "string" ? body : JSON.stringify(body);
      options.headers["Content-Type"] = "application/json";
    }
    const csrf = getCsrf();
    if (!["GET", "HEAD"].includes(method) && csrf) options.headers["X-CSRF-Token"] = csrf;
    let response;
    try {
      response = await fetch(path, options);
    } catch {
      if (options.signal?.reason?.name === "TimeoutError") throw timeoutError(method);
      throw new Error("Could not connect to the service. Check your connection and try again.");
    }
    if (requestEpoch !== getEpoch())
      throw new Error("The workspace changed. Refresh the page to continue.");
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      if (requestEpoch !== getEpoch())
        throw new Error("The workspace changed. Refresh the page to continue.");
      const expired = response.status === 401 && !isSession(path);
      const error = new Error(expired ? "Your session has expired. Sign in to continue." : requestError(data, response.status));
      error.status = response.status;
      error.busy = response.status === 503 && data?.error?.code === "capacity_limit";
      if (response.status === 503 || response.status === 429) {
        const after = response.headers?.get("retry-after")?.trim();
        if (after) {
          const wait = /^\d+$/.test(after) ? Number(after) * 1000 : Date.parse(after) - serverNow(response);
          if (Number.isFinite(wait) && wait > 0) {
            if (method === "GET") throw delayRead(path, error, wait);
            throw retryError(error, Math.min(wait, 2147483647));
          }
        }
      }
      if (expired) expire(error.message);
      throw error;
    }
    return {response, signal: options.signal};
  }

  async function request(path, options) {
    return (await send(path, options)).response;
  }

  async function json(path, options) {
    const requestEpoch = getEpoch();
    const {response, signal} = await send(path, options);
    let value;
    try { value = await response.json(); }
    catch (cause) {
      if (signal?.reason?.name === "TimeoutError") throw timeoutError(options?.method);
      const error = new Error("The service returned an unreadable response. Try again.");
      // A complete response containing HTML or malformed JSON is a bad session
      // reply. A dropped connection while reading the body can still recover.
      if (isSession(path) && cause?.name === "SyntaxError")
        error.invalidSession = true;
      throw error;
    }
    if (requestEpoch !== getEpoch())
      throw new Error("The workspace changed. Refresh the page to continue.");
    if (options?.method === "POST") {
      if (path === "/api/v1/snapshots" && !uuid.test(value?.snapshot_id))
        throw new Error("The service did not confirm the saved experiment.");
      if (path === "/api/v1/analyses" && !uuid.test(value?.analysis_id))
        throw new Error("The service did not confirm the analysis.");
    }
    return isSession(path) ? sessionView(value, response) : value;
  }

  return {request, json, delayRead, reset: () => delayedReads.clear()};
}
