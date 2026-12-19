import {$, notice} from "./ui.js";
import {automaticRetryMessage, isTransientRequestError, retryWait} from "./request-retry.js";

// Open tabs can still import the retry helpers from this module after a deployment.
export {automaticRetryMessage, isTransientRequestError, retryWait};

const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;
const sessionPath = "/api/v1/session";
const workspaceSessionPath = sessionPath + "?include=workspace";
const isSession = path => path === sessionPath || path === workspaceSessionPath;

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

// The epoch invalidates every request started under an earlier session.
export function createSession({onActivate, onReset, includeWorkspace = () => false}) {
  let value = null;
  let epoch = 0;
  let restoreTimer;
  // Focus, navigation and poll timers can all retry the same read independently.
  const delayedReads = new Map();
  const changeKey = "regimex.session-change";
  function notifyOtherTabs() {
    try { window.localStorage.setItem(changeKey, crypto.randomUUID()); }
    catch { /* The session remains usable when browser storage is disabled. */ }
  }
  window.addEventListener("storage", event => {
    if (event.key !== changeKey) return;
    reset();
    void start();
  });
  function clearLoginError() {
    $("login-error").hidden = true;
    $("login-error").textContent = "";
    $("token").removeAttribute("aria-invalid");
    $("token").setAttribute("aria-describedby", "token-hint");
  }
  function setSigningIn(pending) {
    $("login-submit").disabled = pending;
    $("login-submit").textContent = pending ? "Signing in…" : "Sign in";
  }
  function reset() {
    clearTimeout(restoreTimer);
    delayedReads.clear();
    const wasSignedIn = Boolean(value);
    epoch++;
    value = null;
    setSigningIn(false);
    clearLoginError();
    $("token").value = "";
    $("owner").textContent = $("owner").title = "";
    $("workspace").hidden = true;
    $("account").hidden = true;
    $("logout").hidden = true;
    $("login-panel").hidden = false;
    onReset();
    const heading = $("login-title");
    document.title = heading.textContent + " · Regimex";
    if (wasSignedIn) heading.focus();
  }

  async function request(path, { method = "GET", body = undefined, headers = {}, signal } = {}) {
    const requestEpoch = epoch;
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
    if ((method === "GET" || method === "HEAD") && globalThis.AbortSignal?.timeout) {
      // A stalled proxy may leave a read open after a rolling restart.
      const timeout = AbortSignal.timeout(60000);
      if (!signal) options.signal = timeout;
      else if (AbortSignal.any) options.signal = AbortSignal.any([signal, timeout]);
    }
    if (body !== undefined) {
      options.body = typeof body === "string" ? body : JSON.stringify(body);
      options.headers["Content-Type"] = "application/json";
    }
    if (!["GET", "HEAD"].includes(method) && value)
      options.headers["X-CSRF-Token"] = value.csrf_token;
    let response;
    try {
      response = await fetch(path, options);
    } catch {
      if (options.signal?.reason?.name === "TimeoutError")
        throw new Error("The service took too long to respond. Try again.");
      throw new Error("Could not connect to the service. Check your connection and try again.");
    }
    if (requestEpoch !== epoch)
      throw new Error("The workspace changed. Refresh the page to continue.");
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      if (requestEpoch !== epoch)
        throw new Error("The workspace changed. Refresh the page to continue.");
      const expired = response.status === 401 && !isSession(path);
      const error = new Error(expired ? "Your session has expired. Sign in to continue." : requestError(data, response.status));
      error.status = response.status;
      error.busy = response.status === 503 && data?.error?.code === "capacity_limit";
      if (response.status === 503 || response.status === 429) {
        const after = response.headers?.get("retry-after")?.trim();
        if (after) {
          const wait = /^\d+$/.test(after) ? Number(after) * 1000 : Date.parse(after) - Date.now();
          if (Number.isFinite(wait) && wait > 0) {
            const delay = Math.min(wait, 2147483647);
            if (method === "GET") {
              const now = Date.now();
              const until = Math.max(now + delay, delayedReads.get(path)?.until || 0);
              delayedReads.set(path, {error, until});
              throw retryError(error, until - now);
            }
            throw retryError(error, delay);
          }
        }
      }
      if (expired) {
        reset();
        notice(error.message, true);
      }
      throw error;
    }
    return response;
  }

  async function json(path, options) {
    const requestEpoch = epoch;
    const response = await request(path, options);
    let value;
    try { value = await response.json(); }
    catch { throw new Error("The service returned an unreadable response. Try again."); }
    if (requestEpoch !== epoch)
      throw new Error("The workspace changed. Refresh the page to continue.");
    if (options?.method === "POST") {
      if (path === "/api/v1/snapshots" && !uuid.test(value?.snapshot_id))
        throw new Error("The service did not confirm the saved experiment.");
      if (path === "/api/v1/analyses" && !uuid.test(value?.analysis_id))
        throw new Error("The service did not confirm the analysis.");
    }
    if (isSession(path) && (typeof value?.principal?.owner_id !== "string" ||
        !value.principal.owner_id.trim() || !["admin", "user"].includes(value.principal.role) ||
        typeof value.csrf_token !== "string" || !value.csrf_token.trim())) {
      const error = new Error("The service returned an incomplete session. Sign in again.");
      error.invalidSession = true;
      throw error;
    }
    return value;
  }

  async function activate({workspace, ...account}, signedIn = false) {
    clearTimeout(restoreTimer);
    delayedReads.clear();
    epoch++;
    value = account;
    $("token").value = "";
    $("owner").textContent = $("owner").title = account.principal.owner_id;
    $("login-panel").hidden = true;
    $("workspace").hidden = false;
    $("account").hidden = false;
    $("logout").disabled = false;
    $("logout").hidden = false;
    notice();
    await onActivate(signedIn, workspace);
  }
  $("token").addEventListener("input", clearLoginError);
  $("login-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const workspace = epoch;
    if ($("login-submit").disabled) return;
    setSigningIn(true);
    clearLoginError();
    notice();
    const token = $("token").value.trim();
    $("token").value = "";
    if (!token) {
      setSigningIn(false);
      const description = $("login-error");
      description.hidden = false;
      description.textContent = "Enter your access token.";
      $("token").setAttribute("aria-invalid", "true");
      $("token").setAttribute("aria-describedby", "token-hint login-error");
      $("token").focus();
      return;
    }
    let next;
    try {
      next = await json(sessionPath, { method: "POST", body: { token } });
    } catch (error) {
      if (workspace !== epoch || value) return;
      const description = $("login-error");
      description.textContent = error.status === 401
        ? "This token was not accepted. Enter a valid access token to sign in." : error.message;
      description.hidden = false;
      $("token").setAttribute("aria-describedby", "token-hint login-error");
      if (isTransientRequestError(error) && !$("token").value) $("token").value = token;
      if (error.status === 401 && !$("token").value) {
        $("token").setAttribute("aria-invalid", "true");
        if (document.activeElement === document.body || $("login-panel").contains(document.activeElement))
          $("token").focus();
      }
      return;
    } finally {
      if (workspace === epoch) setSigningIn(false);
    }
    notifyOtherTabs();
    await activate(next, true);
  });
  $("logout").addEventListener("click", async () => {
    const workspace = epoch;
    const logout = $("logout");
    if (logout.disabled) return;
    // A second logout response could clear the cookie issued by a subsequent sign-in.
    logout.disabled = true;
    try {
      await request(sessionPath, { method: "DELETE" });
    } catch (error) {
      if (workspace !== epoch) return;
      if (error.status !== 401) {
        logout.disabled = false;
        notice(error.message, true);
        return;
      }
    }
    notifyOtherTabs();
    reset();
    window.history.replaceState(null, "", new URL("/", location.href));
    notice();
  });
  async function restore() {
    if (!includeWorkspace()) return json(sessionPath);
    const requestEpoch = epoch;
    try {
      return await json(workspaceSessionPath);
    } catch (error) {
      // An unavailable panel or an older API must not prevent sign-in.
      if (requestEpoch !== epoch || ![404, 409, 422, 500].includes(error.status)) throw error;
      return json(sessionPath);
    }
  }
  async function start(retryDelay = 1000, retriedSession = false) {
    clearTimeout(restoreTimer);
    const workspace = epoch;
    let next;
    try {
      next = await restore();
    } catch (error) {
      if (workspace !== epoch) return;
      if (isTransientRequestError(error) || (error.invalidSession && !retriedSession)) {
        $("login-panel").hidden = true;
        notice(error.status === 503 || error.status === 429
          ? automaticRetryMessage(error) : "Reconnecting to the service…");
        restoreTimer = setTimeout(() => void start(Math.min(30000, retryDelay * 2), Boolean(error.invalidSession)), Math.max(retryDelay, error.retryAfter || 0));
        return;
      }
      reset();
      if (error.status === 401) notice();
      else notice(error.message, true);
      return;
    } finally {
      $("workspace-startup")?.setAttribute("hidden", "");
    }
    await activate(next);
  }
  window.addEventListener("pagehide", (event) => { if (event.persisted) reset(); });
  window.addEventListener("pageshow", (event) => { if (event.persisted) void start(); });
  return {request, json, start, get value() { return value; }, get epoch() { return epoch; }};
}
