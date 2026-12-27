"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const {
  initialSession, session, id, flush, Element, response, loadWorkspace, workspace, metadata,
} = require("./support/workspace.cjs");

test("short labels with the same prefix and suffix still submit the exact choice", async () => {
  const document = {createElement: () => new Element()};
  const {choiceOptions} = await loadWorkspace({document}, "choices.js");
  const {datasetChoice} = await loadWorkspace({}, "training-data.js");
  const ids = ["1", "2"].map(n => "dataset-" + "0".repeat(12) + n.repeat(8) + "f".repeat(12));
  const options = choiceOptions(ids.map(dataset_id => datasetChoice({
    dataset_id, partitions: {train: 64, validation: 24},
  })));
  assert.notEqual(options[0].textContent.slice(0, 10), options[1].textContent.slice(0, 10));
  for (const [index, item] of options.entries()) {
    assert.equal(item.value, ids[index]);
    assert.equal(item.title, "64 train · 24 validation\n" + ids[index]);
  }
});

test("disambiguating user choices preserves complete Unicode characters and input values", async () => {
  const document = {createElement: () => new Element()};
  const {choiceOptions} = await loadWorkspace({document}, "choices.js");
  const ids = ["😀", "😁", "👩‍🔬", "👨‍🔬"].map(mark => "dataset-group-" + mark + "1234567");
  const options = choiceOptions(ids.map(id => [id, id]));
  for (const [index, item] of options.entries()) {
    assert.ok(item.textContent.isWellFormed(), item.textContent);
    assert.equal(item.value, ids[index]);
    assert.equal(item.title, ids[index]);
  }
  const prefixes = options.map(item => item.textContent.split(" · ")[0]);
  assert.equal(new Set(prefixes).size, ids.length);
  assert.deepEqual([...prefixes], ids.map(id => "#" + id.slice("dataset-group-".length)));
});

test("a workspace outage leaves the saved analysis open and refresh recovers the list", async () => {
  const ui = await workspace(1, {href: `http://localhost/?analysis=${id(1)}`, holdWorkspace: true});
  await flush();
  const selected = ui.pending(`/api/v1/analyses/${id(1)}`);
  ui.pending("/api/v1/workspace").reply({error: {message: "History unavailable."}}, 503);
  await flush();
  selected.reply(metadata("finished", "failed"));
  await flush();
  assert.equal(ui.get("login-panel").hidden, true);
  assert.equal(ui.get("analysis-panel").hidden, false);
  assert.equal(ui.get("job-state").textContent, "Failed");
  assert.equal(ui.get("history-empty").hidden, true);
  assert.equal(ui.get("history-error").textContent, "History unavailable.");
  await ui.get("refresh-analyses").click();
  assert.equal(ui.get("history-error").hidden, true);
  assert.equal(ui.get("history-list").children.length, 1);
});

test("the first visit checks all four panels in one request and subsequent pages use the list API", async () => {
  const ui = await workspace(32);
  await flush();
  assert.deepEqual(ui.calls.map(call => call.url), [initialSession]);
  assert.equal(ui.calls[0].options.cache, "no-store");
  assert.equal(ui.rows().length, 20);
  assert.ok(ui.get("upload-model").children.length > 1);
  assert.match(ui.get("storage-usage").textContent, /1 KiB/);
  assert.equal(ui.get("pending-deletions-next").disabled, true);
  await ui.get("history-next").click();
  await flush();
  assert.equal(ui.calls.at(-1).url, "/api/v1/experiments?limit=21&offset=20");
  assert.equal(ui.rows().length, 12);
});

test("a failed optional read keeps the account open and respects the panel retry delay", async () => {
  const ui = await workspace(1, {holdSession: true});
  ui.pending(initialSession).reply({...session, workspace: null, workspace_retry_after_seconds: 7});
  await flush();
  assert.equal(ui.get("owner").textContent, "test-owner");
  assert.equal(ui.get("login-panel").hidden, true);
  assert.equal(ui.get("workspace").hidden, false);
  assert.match(ui.get("history-error").textContent, /Retry in 7 seconds/);
  await ui.get("refresh-analyses").click();
  await flush();
  assert.deepEqual(ui.calls.map(call => call.url), [initialSession]);
  ui.state.now += 7000;
  await ui.get("refresh-analyses").click();
  await flush();
  assert.equal(ui.rows().length, 1);
  assert.equal(ui.get("history-error").hidden, true);
  assert.equal(ui.calls.length, 5);
});

test("reopening a saved result refreshes storage only if the job finished after the snapshot", async () => {
  for (const state of ["succeeded", "running"]) {
    const ui = await workspace(1, {holdSession: true, href: `http://localhost/?analysis=${id(1)}`});
    ui.items[0].job.state = state;
    ui.items[0].result_available = state === "succeeded";
    ui.pending(initialSession).reply({...session, workspace: ui.firstPage()});
    await flush();
    const path = "/api/v1/analyses/" + id(1);
    ui.pending(path).reply(metadata("finished", "succeeded"));
    await flush();
    assert.equal(ui.calls.some(call => call.url.endsWith("/result")), false);
    assert.equal(ui.get("report-preview").hidden, false);
    const storage = ui.calls.filter(call => call.url === "/api/v1/storage");
    assert.equal(storage.length, state === "running" ? 1 : 0);
  }
});

test("a permanent session error keeps the original response and does not retry another route", async () => {
  for (const status of [404, 422]) {
    const ui = await workspace(1, {holdSession: true});
    ui.pending(initialSession).reply({error: {message: "Session endpoint unavailable."}}, status);
    await flush();
    assert.deepEqual(ui.calls.map(call => call.url), [initialSession]);
    assert.equal(ui.get("notice").textContent, "Session endpoint unavailable.");
    assert.equal(ui.get("login-panel").hidden, false);
  }
});

test("a busy or expired session never triggers a parallel fallback", async () => {
  for (const status of [401, 429, 503]) {
    const ui = await workspace(1, {holdSession: true});
    ui.pending(initialSession).reply({}, status, {"retry-after": "9"});
    await flush();
    assert.deepEqual(ui.calls.map(call => call.url), [initialSession]);
    assert.equal(ui.get("workspace").hidden, true);
    assert.equal(ui.get("login-panel").hidden, status !== 401);
    if (status !== 401) {
      const retry = ui.timers.values().next().value;
      assert.equal(retry.delay, 9000);
      ui.state.now += retry.delay;
      retry();
      assert.deepEqual(ui.calls.map(call => call.url), [initialSession, initialSession]);
    }
  }
});

test("an idle tab clears private data before checking for a replacement session", async () => {
  const ui = await workspace(1, {holdSession: true});
  ui.pending(initialSession).reply({...session, workspace: ui.firstPage()});
  await flush();
  ui.assertOnlySessionDeadline();
  assert.equal(ui.get("owner").textContent, "test-owner");
  ui.document.hidden = true;
  await ui.document.emit("visibilitychange");
  ui.state.now = Date.parse(session.expires_at) + 1;
  ui.document.hidden = false;
  await ui.document.emit("visibilitychange");
  assert.equal(ui.get("owner").textContent, "");
  assert.equal(ui.get("workspace").hidden, true);
  assert.equal(ui.get("login-panel").hidden, true);
  assert.deepEqual(ui.rows(), []);
  assert.equal(ui.timers.size, 0);
  ui.pending(initialSession).reply({}, 401);
  await flush();
  assert.equal(ui.get("login-panel").hidden, false);
  assert.match(ui.get("notice").textContent, /session has expired/);
  assert.ok(ui.calls.every(call => call.options.method === "GET"));
});

test("moving the device clock back cannot extend an idle session", async () => {
  const ui = await workspace(1, {holdSession: true});
  ui.pending(initialSession).reply({...session, workspace: ui.firstPage()});
  await flush();
  const [expires] = ui.timers.values();
  ui.state.now -= 8 * 60 * 60 * 1000;
  expires();
  assert.equal(ui.get("workspace").hidden, true);
  assert.equal(ui.get("owner").textContent, "");
  const renewal = ui.pending(initialSession);
  renewal.reply({...session, principal: {owner_id: "new", role: "user"}, workspace: ui.firstPage()});
  await flush();
  assert.equal(ui.get("owner").textContent, "new");
});

test("a superseded expiry timer cannot remove the next account or its timer", async () => {
  const ui = await workspace(1, {holdSession: true});
  ui.pending(initialSession).reply({...session, workspace: ui.firstPage(),
    expires_at: "2026-01-01T00:01:30Z"});
  await flush();
  const [first] = ui.timers.values();
  assert.equal(first.delay, 60000);
  await ui.window.emit("storage", {key: "regimex.session-change"});
  ui.pending(initialSession).reply({...session, principal: {owner_id: "new", role: "user"},
    workspace: ui.firstPage()});
  await flush();
  ui.state.now += first.delay;
  first();
  assert.equal(ui.get("owner").textContent, "new");
  ui.assertOnlySessionDeadline();
  assert.equal(ui.calls.length, 2);
});

test("an invalid expiry never opens the workspace, even if the rest of the session is valid", async () => {
  for (const expires_at of [undefined, "unknown", "2026-01-01T00:00:00Z"]) {
    const ui = await workspace(1, {holdSession: true});
    ui.pending(initialSession).reply({...session, expires_at, workspace: ui.firstPage()});
    await flush();
    assert.equal(ui.get("workspace").hidden, true);
    assert.equal(ui.get("owner").textContent, "");
    assert.equal(ui.calls.length, 1);
    assert.equal(ui.timers.size, 1);
    assert.equal(ui.timers.values().next().value.delay, 1000);
  }
});

test("an HTTP-date retry uses the service clock, including on a skewed device", async () => {
  const ui = await workspace(1, {holdSession: true});
  ui.pending(initialSession).reply({}, 503, {
    date: "Wed, 01 Jan 2025 00:00:00 GMT",
    "retry-after": "Wed, 01 Jan 2025 00:00:19 GMT",
  });
  await flush();
  const [retry] = ui.timers.values();
  assert.equal(retry.delay, 19000);
  ui.state.now += retry.delay;
  retry();
  assert.equal(ui.calls.length, 2);
});

test("a late session response cannot replace another tab's account or history", async () => {
  const ui = await workspace(1, {holdSession: true});
  const old = ui.pending(initialSession);
  await ui.window.emit("storage", {key: "regimex.session-change"});
  const current = ui.calls.at(-1);
  assert.equal(current.url, initialSession);
  current.reply({...session, principal: {owner_id: "new", role: "user"},
    workspace: {...ui.firstPage(), experiments: {items: []}}});
  await flush();
  old.reply({...session, workspace: ui.firstPage()});
  await flush();
  assert.equal(ui.get("owner").textContent, "new");
  assert.deepEqual(ui.rows(), []);
  assert.equal(ui.calls.length, 2);
});

test("a late first page cannot displace fresher history or storage values", async () => {
  const ui = await workspace(1, {holdWorkspace: true});
  await flush();
  const snapshot = ui.pending("/api/v1/workspace");
  const older = ui.firstPage();
  older.storage = {...older.storage, used_bytes: 0, available_bytes: older.storage.limit_bytes};
  older.experiments.items = [];
  await ui.get("refresh-analyses").click();
  await flush();
  snapshot.reply(older);
  await flush();
  assert.equal(ui.rows().length, 1);
  assert.match(ui.get("storage-usage").textContent, /1 KiB/);
  assert.ok(ui.get("upload-model").children.length > 1);
});

test("a workspace failure does not start four more panel reads", async () => {
  for (const [status, code] of [[500, "internal_error"], [503, "capacity_limit"]]) {
    const ui = await workspace(1, {holdWorkspace: true});
    await flush();
    ui.pending("/api/v1/workspace").reply({error: {message: "Try later.", code}}, status);
    await flush();
    assert.deepEqual(ui.calls.map(call => call.url), [initialSession, "/api/v1/workspace"]);
    assert.equal(ui.get("history-error").hidden, false);
    await ui.get("refresh-analyses").click();
    await flush();
    assert.equal(ui.rows().length, 1);
  }
});

test("a workspace read that loses access returns to sign-in without requesting panels", async () => {
  const ui = await workspace(1, {holdWorkspace: true});
  await flush();
  ui.pending("/api/v1/workspace").reply({}, 401);
  await flush();
  assert.deepEqual(ui.calls.map(call => call.url), [initialSession, "/api/v1/workspace"]);
  assert.equal(ui.get("workspace").hidden, true);
  assert.equal(ui.get("login-panel").hidden, false);
  assert.match(ui.get("notice").textContent, /session has expired/);
  assert.equal(ui.get("owner").textContent, "");
  assert.deepEqual(ui.rows(), []);
});

test("a missing workspace route leaves recovery to Refresh and the panels recover independently", async () => {
  const ui = await workspace(1, {holdWorkspace: true});
  await flush();
  ui.state.holdHistory = ui.state.holdModels = ui.state.holdStorage = ui.state.holdDeletions = true;
  const history = "/api/v1/experiments?limit=21&offset=0";
  const models = "/api/v1/models?published_only=true&limit=51&offset=0";
  const storage = "/api/v1/storage";
  const deletions = "/api/v1/deletions?limit=21&offset=0";
  assert.deepEqual(ui.calls.slice(0, 2).map(call => call.url), [initialSession, "/api/v1/workspace"]);
  const calls = () => ui.calls.slice(2).map(call => call.url);
  assert.deepEqual(calls(), []);
  await ui.window.emit("focus");
  [...ui.timers.values()].find(callback => callback.delay === 80)();
  assert.deepEqual(calls(), []);
  ui.pending("/api/v1/workspace").reply({error: {message: "Unknown route."}}, 404);
  await flush();
  assert.deepEqual(calls(), []);
  assert.equal(ui.get("login-panel").hidden, true);
  assert.match(ui.get("history-error").textContent, /Use Refresh/);
  void ui.get("refresh-analyses").click();
  await flush();
  assert.deepEqual(calls().sort(), [history, models, storage, deletions].sort());
  ui.pending(models).reply({items: ui.models, active_model_version_id: "tcn-1"});
  await flush();
  assert.ok(ui.get("upload-model").children.length > 1);
  ui.pending(history).reply({error: {message: "History unavailable."}}, 503);
  ui.pending(storage).reply({error: {message: "Storage unavailable."}}, 503);
  ui.pending(deletions).reply({items: []});
  await flush();
  assert.equal(ui.get("pending-deletions").hidden, true);
  assert.equal(ui.get("history-error").textContent, "History unavailable.");
  assert.equal(ui.get("storage-usage").textContent, "Storage usage unavailable.");
});

test("a separate workspace read shares its retry delay with panel refreshes", async () => {
  const ui = await workspace(1, {holdWorkspace: true});
  await flush();
  ui.pending("/api/v1/workspace").reply({error: {message: "Busy."}}, 503, {"retry-after": "9"});
  await flush();
  assert.equal(ui.get("history-error").textContent, "Busy. Retry in 9 seconds.");
  ui.state.now += 4000;
  await ui.get("refresh-analyses").click();
  await flush();
  assert.equal(ui.get("history-error").textContent, "Busy. Retry in 5 seconds.");
  assert.deepEqual(ui.calls.map(call => call.url), [initialSession, "/api/v1/workspace"]);
  ui.state.now += 5000;
  await ui.get("refresh-analyses").click();
  await flush();
  assert.equal(ui.calls.length, 6);
  assert.equal(ui.rows().length, 1);
});

test("signing out during cold navigation discards the late snapshot", async () => {
  const ui = await workspace(1, {holdWorkspace: true});
  await flush();
  const snapshot = ui.pending("/api/v1/workspace");
  await ui.get("logout").click();
  snapshot.reply(ui.firstPage());
  await flush();
  assert.deepEqual(ui.calls.map(call => call.url), [initialSession, "/api/v1/workspace", "/api/v1/session"]);
  assert.deepEqual(ui.rows(), []);
  assert.equal(ui.get("workspace").hidden, true);
});

test("sign-out clears an expired session but allows retry after a service failure", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("finished", "succeeded"));
  await flush();
  assert.equal(ui.calls.some(call => call.url.endsWith("/result")), false);
  ui.state.holdSession = true;
  void ui.get("logout").click();
  void ui.get("logout").click();
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/session" && call.options.method === "DELETE").length, 1);
  ui.pending("/api/v1/session").reply({error: {message: "Temporary outage."}}, 503);
  await flush();
  assert.equal(ui.get("report-preview").hidden, false);
  void ui.get("logout").click();
  ui.pending("/api/v1/session").reply({error: {message: "Expired."}}, 401);
  await flush();
  assert.equal(ui.get("login-panel").hidden, false);
  assert.equal(ui.get("workspace").hidden, true);
  assert.equal(ui.get("owner").textContent, "");
  assert.equal(ui.get("report-preview").src, undefined);
  assert.equal(new URL(ui.location.href).searchParams.has("analysis"), false);
});

test("a cached page rechecks the session before reopening the saved analysis", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("finished", "failed"));
  await flush();
  ui.state.holdSession = true;
  await ui.window.emit("pagehide", {persisted: true});
  await ui.window.emit("pageshow", {persisted: true});
  assert.equal(ui.get("workspace").hidden, true);
  ui.pending(initialSession).reply(session);
  await flush();
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("finished", "failed"));
  await flush();
  assert.equal(ui.get("workspace").hidden, false);
  assert.equal(ui.get("job-state").textContent, "Failed");
});

test("an old authentication error cannot reset a newly opened session", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  let finishBody;
  const delayedBody = new Promise((resolve) => { finishBody = resolve; });
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(delayedBody, 401);
  await flush();
  await ui.get("logout").click();
  ui.get("token").value = "new-test-token";
  await ui.get("login-form").emit("submit", {preventDefault() {}});
  finishBody({error: {message: "Old session expired"}});
  await flush();
  assert.equal(ui.get("workspace").hidden, false);
  assert.equal(ui.get("login-panel").hidden, true);
  assert.equal(ui.get("owner").textContent, "test-owner");
  assert.equal(ui.get("notice").hidden, true);
});

test("read retries are independent and never shorten the service's minimum wait", async () => {
  const {createBackoff, InvalidResponse, isTransientRequestError} =
    await loadWorkspace({}, "request-retry.js");
  const history = createBackoff(2500);
  const metrics = createBackoff(2500);
  assert.equal(history.next({}), 2500);
  assert.equal(history.next({retryAfter: 120000}), 120000);
  assert.equal(metrics.next({}), 2500);
  assert.equal(history.next({}), 10000);
  assert.equal(history.next({}), 20000);
  assert.equal(history.next({}), 30000);
  assert.equal(history.next({retryAfter: 50000}), 50000);
  history.reset();
  assert.equal(history.next({}), 2500);
  assert.equal(isTransientRequestError(new InvalidResponse("Model mismatch")), false);
  assert.equal(isTransientRequestError({status: 503}), true);
});

test("an invalid receipt stops polling without discarding the submission key", async () => {
  const {InvalidResponse, isTransientRequestError, submissionRejected} =
    await loadWorkspace({}, "request-retry.js");
  const receipt = new InvalidResponse("The group does not match the request");
  assert.equal(isTransientRequestError(receipt), false);
  assert.equal(submissionRejected(receipt), false);
  for (const status of [200, 202, 401, 408, 429, 500, 503])
    assert.equal(submissionRejected({status}), false, String(status));
  for (const status of [400, 403, 404, 409, 413, 422])
    assert.equal(submissionRejected({status}), true, String(status));
});

test("overlapping Retry-After responses keep the longest wait within the current session", async () => {
  const elements = new Map(), window = new Element(), document = new Element(), calls = [];
  document.getElementById = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  let now = 100000;
  const {createSession} = await loadWorkspace({document, window, clearTimeout, setTimeout,
    Date: class extends Date { static now() { return now; } },
    fetch: () => new Promise(resolve => calls.push(resolve)),
  }, "session.js");
  const client = createSession({onActivate() {}, onReset() {}});
  const first = client.json("/progress"), second = client.json("/progress");
  calls[0](response({}, 503, {"retry-after": "120"}));
  await assert.rejects(first, error => error.retryAfter === 120000);
  calls[1](response({}, 429, {"retry-after": "2"}));
  await assert.rejects(second, error => error.retryAfter === 120000);
  now += 1000;
  await assert.rejects(client.json("/progress"), error => error.retryAfter === 119000);
  assert.equal(calls.length, 2);
  await window.emit("pagehide", {persisted: true});
  const next = client.json("/progress");
  calls[2](response({ok: true}));
  assert.equal((await next).ok, true);
});

test("another tab logging out hides the prior owner's report before rechecking the session", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("saved", "failed"));
  await flush();
  ui.state.holdSession = true;
  await ui.window.emit("storage", {key: "regimex.session-change"});
  assert.equal(ui.get("analysis-identity").textContent, "");
  assert.equal(ui.get("login-panel").hidden, true);
  const auth = ui.pending(initialSession);
  auth.reply({}, 401);
  await flush();
  assert.equal(ui.get("login-panel").hidden, false);
});

test("an incomplete restored session retries without opening a partially signed-in workspace", async () => {
  const ui = await workspace(1);
  await flush();
  ui.state.holdSession = true;
  await ui.window.emit("pagehide", {persisted: true});
  await ui.window.emit("pageshow", {persisted: true});
  assert.equal(ui.get("login-panel").hidden, true);
  ui.pending(initialSession).reply({principal: {}});
  await flush();
  assert.equal(ui.get("workspace").hidden, true);
  assert.match(ui.get("notice").textContent, /Reconnecting/);
});

test("a stalled write stops waiting without resending the request or guessing the outcome", async () => {
  const document = new Element(), window = new Element(), deadlines = [], writes = [];
  document.getElementById = () => new Element();
  const {createSession} = await loadWorkspace({
    document, window, clearTimeout, setTimeout,
    AbortSignal: {timeout(ms) {
      deadlines.push(ms);
      return AbortSignal.abort(new DOMException("Stalled", "TimeoutError"));
    }, any: AbortSignal.any},
    fetch: async (url, options) => {
      writes.push(options.method);
      if (options.method === "PATCH") return {
        ok: true, json: async () => { options.signal?.throwIfAborted(); return {}; },
      };
      options.signal?.throwIfAborted();
      return response({});
    },
  }, "session.js");
  const client = createSession({onActivate() {}, onReset() {}});
  for (const method of ["POST", "DELETE", "PATCH", "PUT"]) {
    const signal = new AbortController().signal;
    await assert.rejects(client.json("/operation", {method, signal}), /did not confirm/);
    assert.equal(signal.aborted, false, "A timeout must not cancel the caller's other work");
  }
  assert.deepEqual(writes, ["POST", "DELETE", "PATCH", "PUT"]);
  assert.equal(deadlines.length, writes.length);
  assert.ok(deadlines.every(ms => ms >= 60000 && Number.isSafeInteger(ms)));
});

test("service reads have a deadline even when callers supply their own cancellation signal", async () => {
  const deadlines = [], signals = [];
  const abortSignal = {timeout(ms) {
    deadlines.push(ms);
    return AbortSignal.timeout(ms);
  }, any(group) {
    signals.push(group);
    return AbortSignal.any(group);
  }};
  const ui = await workspace(1, {abortSignal});
  await flush();
  void ui.select(0);
  const read = ui.pending(`/api/v1/analyses/${id(1)}`);
  assert.ok(deadlines.includes(60000));
  assert.ok(signals.some(group => group.length === 2));
  assert.equal(read.options.signal.aborted, false);
  void ui.get("analysis-new").click();
  assert.equal(read.options.signal.aborted, true);
});

test("returning to Analyses reuses recent data and refreshes the catalog after publication", async () => {
  const get = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const elements = new Map(), calls = [];
  const document = {getElementById: get, createElement: () => new Element()};
  const url = new URL("http://localhost/");
  let now = Date.now();
  const {createAnalysisWorkspace} = await loadWorkspace({document, window: new Element(), URL, URLSearchParams,
    Date: class extends Date { static now() { return now; } },
    location: url, crypto: require("node:crypto"), clearTimeout, setTimeout}, "analysis-workspace.js");
  let active = "old";
  const session = {value: {principal: {owner_id: "owner", role: "admin"}}, epoch: 1, json: async path => {
    calls.push(path);
    const models = {items: [{model_version_id: active}], active_model_version_id: active};
    const storage = {used_bytes: 0, reserved_bytes: 0, limit_bytes: 100, available_bytes: 100};
    if (path.endsWith("/workspace")) return {experiments: {items: []}, models, storage, deletions: {items: []}};
    if (path.includes("/models?")) return models;
    if (path.endsWith("/storage")) return storage;
    return {items: []};
  }};
  const deletion = {load() {}, close() {}};
  const analysis = createAnalysisWorkspace({session, deletion, isOpen: () => true});
  await analysis.show(url);
  await flush();
  analysis.close();
  await analysis.show(url);
  assert.deepEqual(calls, ["/api/v1/workspace"]);
  assert.ok(get("upload-model").children.some(option => String(option.textContent).includes("Default · old")));
  analysis.close();
  active = "new";
  now += 6000;
  await analysis.show(url);
  await flush();
  assert.equal(calls.filter(path => path.includes("/models?")).length, 1);
  assert.ok(get("upload-model").children.some(option => String(option.textContent).includes("Default · new")));
  active = "published";
  await analysis.refreshModels();
  assert.ok(get("upload-model").children.some(option => String(option.textContent).includes("Default · published")));
});

test("unrecorded times are distinguishable from the Unix epoch", async () => {
  const {shortDate} = await loadWorkspace({}, "ui.js");
  assert.equal(shortDate(null), "Unavailable");
  assert.equal(shortDate("broken timestamp"), "Unavailable");
  assert.notEqual(shortDate(0), "Unavailable");
});

test("whitespace credentials stay out of the sign-in request", async () => {
  const ui = await workspace(1);
  await flush();
  await ui.get("logout").click();
  ui.get("token").value = "   ";
  const before = ui.calls.length;
  await ui.get("login-form").emit("submit", {preventDefault() {}});
  assert.equal(ui.calls.length, before);
  assert.equal(ui.get("token").getAttribute("aria-invalid"), "true");
  assert.match(ui.get("login-error").textContent, /Enter your access token/);
});

test("persistent malformed sessions return to sign-in after the recovery read", async () => {
  const ui = await workspace(1);
  await flush();
  ui.state.holdSession = true;
  await ui.window.emit("pagehide", {persisted: true});
  await ui.window.emit("pageshow", {persisted: true});
  ui.pending(initialSession).reply({principal: {}});
  await flush();
  ui.timers.values().next().value();
  ui.pending(initialSession).reply({principal: {}});
  await flush();
  assert.equal(ui.get("login-panel").hidden, false);
  assert.match(ui.get("notice").textContent, /incomplete session/);
});
