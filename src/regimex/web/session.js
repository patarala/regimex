import {$, notice} from "./ui.js";
import {createWorkspaceClient} from "./workspace-client.js";
import {automaticRetryMessage, createBackoff, isTransientRequestError} from "./request-retry.js";

// A response can disappear after the browser has accepted the session cookie.
// Check the resulting session once without replaying a token exchange or logout.
async function changeSession(client, options, current) {
  const path = "/api/v1/session";
  const login = options.method === "POST";
  try {
    if (login) return await client.json(path, options);
    await client.request(path, options);
  } catch (error) {
    if (!login && error.status === 401) return;
    if (!current() || error.retryAfter || (error.status && ![408, 502, 504].includes(error.status)))
      throw error;
    try {
      const restored = await client.json(path);
      if (login) return restored;
    } catch (readError) {
      if (!login && readError.status === 401) return;
    }
    throw error;
  }
}

function watchSessionChanges(refresh) {
  const key = "regimex.session-change";
  let channel;
  function listen() {
    if (!window.BroadcastChannel || channel) return;
    try {
      channel = new window.BroadcastChannel(key);
      channel.onmessage = refresh;
    } catch { /* Storage events remain available in some restricted contexts. */ }
  }
  listen();
  window.addEventListener("pagehide", () => {
    channel?.close();
    channel = null;
  });
  window.addEventListener("pageshow", listen);
  window.addEventListener("storage", event => {
    if (event.key === key) refresh();
  });
  return () => {
    try { window.localStorage.setItem(key, crypto.randomUUID()); }
    catch { channel?.postMessage(null); }
  };
}

// The epoch invalidates every request started under an earlier session.
export function createSession({onActivate, onReset, includeWorkspace = () => false}) {
  let value = null;
  let epoch = 0;
  let restoreTimer, expiryTimer;
  const client = createWorkspaceClient({
    getEpoch: () => epoch,
    getCsrf: () => value?.csrf_token,
    expire(message) {
      reset();
      notice(message, true);
    },
  });
  const {request, json} = client;
  const notifyOtherTabs = watchSessionChanges(() => {
    reset({restoring: true});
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
  function showStartup(visible) {
    const startup = $("workspace-startup");
    if (startup) startup.hidden = !visible;
  }
  function reset({restoring = false} = {}) {
    clearTimeout(restoreTimer);
    clearTimeout(expiryTimer);
    client.reset();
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
    // A replacement session may already exist in another tab. Wait for the
    // cookie check before offering a competing token exchange.
    $("login-panel").hidden = restoring;
    showStartup(restoring);
    onReset();
    if (restoring) {
      document.title = "Regimex";
      notice();
      return;
    }
    const heading = $("login-title");
    document.title = heading.textContent + " · Regimex";
    if (wasSignedIn) heading.focus();
  }

  function recheckSession() {
    // Hide private content first. Another tab may already have signed in.
    reset({restoring: true});
    void start({expired: true});
  }
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && value && Date.now() >= value.localDeadline) recheckSession();
  });

  async function activate({workspace, workspace_retry_after_seconds: retryAfter, ...next}, signedIn = false) {
    const receivedAt = Date.now();
    next.localDeadline ??= Date.parse(next.expires_at);
    const remaining = next.localDeadline - receivedAt;
    if (!Number.isFinite(remaining) || remaining <= 0) {
      reset();
      notice("Your session has expired. Sign in to continue.");
      return;
    }
    clearTimeout(restoreTimer);
    clearTimeout(expiryTimer);
    client.reset();
    epoch++;
    value = next;
    // The timer also fires when the wall clock has been moved back.
    expiryTimer = setTimeout(() => {
      if (value === next) recheckSession();
    }, Math.min(remaining, 2147483647));
    $("token").value = "";
    $("owner").textContent = $("owner").title = next.principal.owner_id;
    $("login-panel").hidden = true;
    $("workspace").hidden = false;
    $("account").hidden = false;
    $("logout").disabled = false;
    $("logout").hidden = false;
    notice();
    const retryAt = Number.isSafeInteger(retryAfter) && retryAfter > 0 ? receivedAt + retryAfter * 1000 : 0;
    await onActivate(signedIn, workspace === undefined ? undefined : {workspace, receivedAt, retryAt});
  }
  $("token").addEventListener("input", clearLoginError);
  $("login-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const workspace = epoch;
    if ($("login-panel").hidden || $("login-submit").disabled) return;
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
      next = await changeSession(client, {method: "POST", body: {token}}, () => workspace === epoch);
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
    if (workspace !== epoch) return;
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
      await changeSession(client, {method: "DELETE"}, () => workspace === epoch);
    } catch (error) {
      if (workspace !== epoch) return;
      logout.disabled = false;
      notice(error.message, true);
      return;
    }
    if (workspace !== epoch) return;
    notifyOtherTabs();
    reset();
    window.history.replaceState(null, "", new URL("/", location.href));
    notice();
  });
  async function start({backoff = createBackoff(1000), retriedSession = false, expired = false} = {}) {
    clearTimeout(restoreTimer);
    const workspace = epoch;
    let next;
    try {
      next = await json(includeWorkspace() ? "/api/v1/session?include=workspace" : "/api/v1/session");
    } catch (error) {
      if (workspace !== epoch) return;
      if (isTransientRequestError(error) || (error.invalidSession && !retriedSession)) {
        $("login-panel").hidden = true;
        notice(error.status === 503 || error.status === 429
          ? automaticRetryMessage(error) : "Reconnecting to the service…");
        const checkedInvalid = retriedSession || Boolean(error.invalidSession);
        restoreTimer = setTimeout(() => {
          void start({backoff, retriedSession: checkedInvalid, expired});
        }, backoff.next(error));
        return;
      }
      reset();
      if (error.status === 401 && expired) {
        notice("Your session has expired. Sign in to continue.");
        $("login-title").focus();
      } else if (error.status === 401) notice();
      else notice(error.message, true);
      return;
    } finally {
      if (workspace === epoch) showStartup(false);
    }
    if (workspace === epoch) await activate(next);
  }
  window.addEventListener("pagehide", (event) => {
    if (event.persisted) reset({restoring: true});
  });
  window.addEventListener("pageshow", (event) => { if (event.persisted) void start(); });
  return {request, json, start, delayRead: client.delayRead,
    get value() { return value; }, get epoch() { return epoch; }};
}
