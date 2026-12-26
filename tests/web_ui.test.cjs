"use strict";

// Execute the shipped controller with controlled DOM events and HTTP responses.
// Chromium checks separately cover layout, real DOM behavior and offline reports.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const root = path.resolve(__dirname, "..");
const markup = fs.readFileSync(path.join(root, "src/regimex/web/index.html"), "utf8");
const initialSession = "/api/v1/session?include=workspace";
const session = {principal: {owner_id: "test-owner", role: "user"}, csrf_token: "test-csrf"};
const id = (number) => `00000000-0000-0000-0000-${String(number).padStart(12, "0")}`;
const flush = async () => { for (let i = 0; i < 4; i++) await new Promise(setImmediate); };

class Element {
  constructor() {
    this.children = [];
    this.listeners = new Map();
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.textContent = "";
    this.dataset = {};
    this.style = {setProperty(name, value) { this[name] = value; }};
    this.classList = {toggle() {}, add() {}, remove() {}};
  }
  append(...children) { this.children.push(...children); }
  insertBefore(child, reference) {
    if (this.children.includes(child)) this.removeChild(child);
    this.children.splice(this.children.indexOf(reference), 0, child);
  }
  replaceChildren(...children) { this.children = children; }
  removeChild(child) { this.children.splice(this.children.indexOf(child), 1); }
  removeAttribute(name) { delete this[name]; }
  setAttribute(name, value) { this[name] = value; }
  getAttribute(name) { return this[name] ?? null; }
  focus() {}
  querySelectorAll(selector) { return selector === "a" ? this.children.flatMap(row => row.children || []) : []; }
  showModal() { this.open = true; }
  close() { this.open = false; }
  reset() {}
  reportValidity() { return true; }
  contains(node) { return this === node || this.children.some((child) => child.contains(node)); }
  addEventListener(name, handler) {
    if (!this.listeners.has(name)) this.listeners.set(name, []);
    this.listeners.get(name).push(handler);
  }
  emit(name, event = {}) {
    return Promise.all((this.listeners.get(name) || []).map((handler) => handler(event)));
  }
  click() {
    return this.disabled || this.hidden ? Promise.resolve() : this.emit("click", {preventDefault() {}});
  }
}

function response(value, status = 200, headers = {}) {
  return {headers: {get: name => headers[name]}, ok: status >= 200 && status < 300, status, json: async () => structuredClone(await value),
    text: async () => typeof value === "string" ? value : JSON.stringify(await value)};
}

async function loadWorkspace(context, entryFile = "app.js") {
  const directory = path.join(root, "src/regimex/web");
  const sandbox = vm.createContext({AbortController, ...context});
  const modules = new Map();
  const imports = new Map();
  const link = (specifier, parent) => load(path.resolve(path.dirname(parent.identifier), specifier));
  function importModuleDynamically(specifier, parent) {
    const module = link(specifier, parent);
    if (!imports.has(module)) {
      imports.set(module, (async () => {
        if (module.status === "unlinked") await module.link(link);
        await module.evaluate();
        return module;
      })());
    }
    return imports.get(module);
  }
  function load(filename) {
    assert.equal(path.dirname(filename), directory, "Workspace imports stay within bundled assets");
    if (!modules.has(filename)) {
      modules.set(filename, new vm.SourceTextModule(fs.readFileSync(filename, "utf8"), {
        context: sandbox, identifier: filename, importModuleDynamically,
      }));
    }
    return modules.get(filename);
  }
  const entry = load(path.join(directory, entryFile));
  await entry.link(link);
  await entry.evaluate();
  return entry.namespace;
}

test("only the current report can request a public library and failed fetches are retried", async () => {
  const window = new Element();
  const frame = {contentWindow: {}};
  const calls = [];
  const blob = new Blob(["verified"]);
  const fetch = async (url, options) => {
    calls.push({url, options});
    return {ok: calls.length > 1, blob: async () => blob};
  };
  await loadWorkspace({window, document: {getElementById: () => frame}, fetch, atob, AbortSignal}, "plotly-cache.js");
  const integrity = "sha256-" + "A".repeat(43) + "=";
  const data = {type: "regimex-plotly", integrity};
  async function ask(changes = {}) {
    const messages = [];
    const port = {postMessage: value => messages.push(value), close() {}};
    await window.emit("message", {origin: "null", source: frame.contentWindow, data, ports: [port], ...changes});
    return messages;
  }
  assert.deepEqual(await ask({origin: "https://regimex.test"}), []);
  assert.deepEqual(await ask({source: {}}), []);
  assert.deepEqual(await ask({data: {...data, integrity: "invalid"}}), []);
  assert.deepEqual(await ask({ports: []}), []);
  assert.equal(calls.length, 0);
  assert.deepEqual(await ask(), ["loading", null]);
  const expected = ["loading", blob];
  assert.deepEqual(await Promise.all([ask(), ask()]), [expected, expected]);
  assert.deepEqual(await ask(), expected);
  assert.equal(calls.length, 2);
  for (const {url, options} of calls) {
    assert.equal(url, "/assets/plotly/" + "0".repeat(64) + ".js");
    assert.equal(options.credentials, "omit");
    assert.equal(options.integrity, integrity);
    assert.equal(options.mode, "same-origin");
    assert.equal(options.redirect, "error");
  }
  const alternate = {data: {...data, integrity: integrity.replace("A", "B")}};
  assert.deepEqual(await ask(alternate), expected);
  assert.deepEqual(await ask(), expected);
  assert.equal(calls.length, 3, "Switching back to the full library reuses its own entry");
  assert.equal(calls[2].options.integrity, alternate.data.integrity);
  await ask({data: {...data, integrity: integrity.replace("A", "C")}});
  await ask();
  assert.equal(calls.length, 5, "A third digest evicts the oldest entry");
});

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

test("paired review ranks contiguous observed disagreements and preserves reference boundaries", async () => {
  const {sharedDisagreements} = await loadWorkspace({}, "training-interval-review.js");
  const span = (start, stop, label) => ({start, stop, label});
  const prices = Array(18).fill(1);
  prices[2] = null;
  prices[4] = 0;
  const reference = [span(0, 9, "growth"), span(9, 13, "sideways"), span(13, 15, "decline"),
    span(15, 16, "no_trades"), span(16, 18, "sideways")];
  const left = {prices, reference, prediction: [span(0, 8, "sideways"), span(8, 10, "decline"),
    span(10, 12, "insufficient_data"), span(12, 17, "growth"), span(17, 18, "sideways")]};
  const right = {prices, reference, prediction: [span(0, 1, "growth"), span(1, 5, "sideways"),
    span(5, 8, "sideways"), span(8, 10, "decline"), span(10, 12, "insufficient_data"),
    span(12, 16, "growth"), span(16, 17, "decline"), span(17, 18, "sideways")]};
  const result = sharedDisagreements([[left, right]]);
  assert.deepEqual(Array.from(result, ({span, reference}) =>
    [span.start, span.stop, span.label, reference.label]), [
    [3, 8, "sideways", "growth"], [13, 15, "growth", "decline"], [1, 2, "sideways", "growth"],
    [8, 9, "decline", "growth"], [9, 10, "decline", "sideways"], [12, 13, "growth", "sideways"],
  ]);
});

test("catalog pages require the requested IDs and keep the first value when a new row shifts a page", async () => {
  const {collectPages} = await loadWorkspace({}, "list-page.js");
  const items = Array.from({length: 100}, (_, i) => ({run_id: String(i)}));
  const read = page => collectPages({json: async () => page}, "/runs", "run_id", () => true);
  await assert.rejects(read({items: [{dataset_id: "not-a-run"}]}), /incomplete page/);
  await assert.rejects(read({items: [items[0], items[0]]}), /incomplete page/);
  await assert.rejects(read({items: [], limit: 1, offset: 0}), /incomplete page/);
  await assert.rejects(read({items}), /repeated a page/);
  const session = {json: async url => url.endsWith("offset=0") ? {items} :
    {items: [{run_id: "99", stale: true}, {run_id: "100"}], offset: 100}};
  const rows = await collectPages(session, "/runs", "run_id", () => true);
  assert.equal(rows.length, 101);
  assert.equal(rows[99], items[99]);
});

test("training only uses actions tied to the selected model, operation and benchmark", async () => {
  const {selectTrainingActions} = await loadWorkspace({}, "training-evaluation.js");
  const run = {training: {model_version_id: "candidate", benchmark_selection_id: "reserved"}};
  const action = {run_id: id(1), job: {operation_id: id(1), resource_id: id(1),
    state: "succeeded", kind: "evaluation", model: {model_version_id: "candidate"}}};
  assert.equal(selectTrainingActions([action], run).validation, action);
  for (const change of [{operation_id: id(2)}, {resource_id: id(2)}, {kind: "training"},
    {model: {model_version_id: "wrong"}}]) {
    const wrong = {...action, job: {...action.job, ...change}};
    assert.throws(() => selectTrainingActions([wrong], run), /mismatched/);
  }
  const output = {model_version_id: "wrong"};
  assert.throws(() => selectTrainingActions([{...action, output}], run), /mismatched/);
  assert.throws(() => selectTrainingActions([{...action, final_benchmark_id: "other"}], run), /benchmark/);
});

test("training checks another reservation only when the current dataset can use it", async () => {
  const {datasetOptions, defaultProfile} = await loadWorkspace({}, "training-data.js");
  const exact = "direction-32/2.3";
  const rows = [defaultProfile, exact].flatMap(analysis_profile_id =>
    ["train", "validation"].map(partition => ({partition, analysis_profile_id, dataset_id: "prices",
      reference_set_id: analysis_profile_id + partition})));
  const calls = [];
  let valid = true, available = true;
  const session = {
    async json(path) {
      if (path.includes("reference-sets?")) return {items: rows};
      const id = new URL(path, "https://example.test").searchParams.get("analysis_profile_id") ?? defaultProfile;
      calls.push(id);
      return {analysis_profile_id: id, benchmark_ids: available ? ["open"] : []};
    },
  };
  const lookup = () => datasetOptions(session, "prices", () => valid);
  assert.equal((await lookup()).profile, defaultProfile);
  assert.deepEqual(calls.splice(0), [defaultProfile]);
  available = false;
  valid = false;
  assert.equal(await lookup(), undefined);
  assert.deepEqual(calls.splice(0), [defaultProfile]);
  valid = true;
  rows.pop(); // The second decoder now lacks validation labels.
  assert.equal((await lookup()).profile, defaultProfile);
  assert.deepEqual(calls, [defaultProfile]);
});

test("training retries keep the original deadline, owner and exact body after reload", async () => {
  const values = new Map(), sessionStorage = {
    getItem: key => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
    removeItem: key => values.delete(key),
  };
  let id = 0, now = 100000;
  const {checkSubmissionReady, recordSubmissionError} = await loadWorkspace(
    {Date: {now: () => now}}, "submission-recovery.js");
  async function reload() {
    const {createTrainingSubmissions} = await loadWorkspace({
      window: {sessionStorage}, crypto: {randomUUID: () => String(++id)}, Date: {now: () => now},
    }, "training-submission.js");
    return createTrainingSubmissions();
  }
  const first = await reload(), inFlight = new Set();
  const body = '{"architecture_id":"tcn","parameters":{"number":9007199254740993}}';
  const original = first.begin("alice", body, null, inFlight);
  recordSubmissionError(first, "alice", original, {status: 429, retryAfter: 120000});
  now += 30000;
  const reopened = await reload();
  assert.equal(reopened.entries("bob").length, 0);
  checkSubmissionReady(reopened.begin("bob", body, null, inFlight));
  const saved = reopened.begin("alice", body, null, inFlight);
  assert.equal(saved.key, original.key);
  assert.throws(() => checkSubmissionReady(saved), {retryAfter: 90000});
  const different = reopened.begin("alice", body.replace("993", "992"), null, inFlight);
  assert.notEqual(different.key, original.key);
  checkSubmissionReady(different);
  now += 90000;
  checkSubmissionReady(saved);
  assert.equal(saved.body, body);
  reopened.confirm("alice", original.key);
  assert.equal((await reload()).entries("alice")[0].key, different.key);
});

test("replaying a lost preparation acknowledgement uses the same server resource", async () => {
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const {createDataPreparation} = await loadWorkspace({
    document: Object.assign(new Element(), {getElementById: get}), crypto: require("node:crypto").webcrypto, setTimeout, clearTimeout,
  }, "training-preparation.js");
  const calls = [], visits = [];
  get("preparation-population").querySelector = () => ({value: "exchange_and_drift"});
  const session = {value: {principal: {role: "admin"}}, async json(url, options) {
    calls.push({url, method: options.method, request: JSON.parse(JSON.stringify(options.body))});
    if (calls.length === 1) throw new Error("Connection lost");
    return {workspace_url: "/training/new?preparation=" + url.split("/").pop()};
  }};
  for (const [name, value] of Object.entries({development: 9, final: 5, steps: 128}))
    get("preparation-" + name).valueAsNumber = value;
  const form = createDataPreparation({session, navigate: url => visits.push(url)});
  form.open();
  const submit = () => get("data-preparation-form").emit("submit", {preventDefault() {}});
  await submit();
  assert.equal(calls.length, 0);
  form.setExperimentLimit(128);
  await submit();
  assert.match(get("preparation-status").textContent, /Connection lost/);
  await submit();
  assert.equal(calls.length, 2);
  assert.deepEqual(calls[0], calls[1]);
  assert.equal(calls[0].method, "PUT");
  assert.deepEqual(calls[0].request, {development: 9, final: 5, steps: 128});
  assert.equal(visits[0], "/training/new?preparation=" + calls[0].url.split("/").pop());
});

test("a failed preparation read waits for a hidden tab to return before retrying", async () => {
  const elements = new Map(), document = new Element(), delays = [];
  document.getElementById = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const {createDataPreparation} = await loadWorkspace({document, clearTimeout,
    setTimeout: (_, delay) => delays.push(delay)}, "training-preparation.js");
  let reject, requests = 0;
  const session = {value: {principal: {role: "admin"}}, async json() {
    requests++;
    if (requests === 1) return new Promise((_, no) => { reject = no; });
    return {request: {}, outputs: {}, stage: "development", state: "failed"};
  }};
  createDataPreparation({session}).open("id");
  document.hidden = true;
  await document.emit("visibilitychange");
  reject(new Error("Connection lost"));
  await flush();
  assert.deepEqual(delays, []);
  document.hidden = false;
  await document.emit("visibilitychange");
  await flush();
  assert.equal(requests, 2);
});

test("closing selection in another tab retires the reviewed inventory", async () => {
  const elements = new Map(), document = new Element();
  const get = document.getElementById = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const {createDataPreparation} = await loadWorkspace({document, URLSearchParams, setTimeout, clearTimeout},
    "training-preparation.js");
  let closed = false;
  const session = {value: {principal: {role: "admin"}}, async json(path) {
    if (path.includes("/inventory?")) return {revision: 1, source_namespaces: ["exchange"], dataset_count: 2};
    return {request: {development: 12, final: 8, steps: 64}, outputs: {test: "labels", final: "final",
      development: "dev"}, benchmark_id: closed ? "reserved" : null, selection_closed: closed};
  }};
  createDataPreparation({session}).open("id");
  await flush();
  assert.equal(get("preparation-review").hidden, false);
  get("preparation-attest").checked = true;
  closed = true;
  await document.emit("visibilitychange");
  await flush();
  assert.equal(get("preparation-review").hidden, true);
  assert.equal(get("preparation-action").hidden, true);
  assert.equal(get("preparation-attest").checked, false);
});

async function workspace(count = 45, {href = "http://localhost/", holdWorkspace = false,
  sessionStorage, abortSignal = AbortSignal, holdSession = false} = {}) {
  const elements = new Map();
  for (const tag of markup.matchAll(/<[^>]+\bid="([^"]+)"[^>]*>/g)) {
    const node = new Element();
    node.hidden = /\shidden(?:\s|>)/.test(tag[0]);
    node.disabled = /\sdisabled(?:\s|>)/.test(tag[0]);
    elements.set(tag[1], node);
  }
  const get = (name) => {
    assert.ok(elements.has(name), `Unknown DOM element: ${name}`);
    return elements.get(name);
  };
  const calls = [];
  const timers = new Map();
  const location = {href};
  const window = new Element();
  const entries = [href];
  let entry = 0;
  const history = {
    replaceState(_state, _title, url) { entries[entry] = location.href = String(url); },
    pushState(_state, _title, url) {
      entries.splice(++entry, entries.length, String(url));
      location.href = String(url);
    },
    async go(delta) {
      if (entry + delta < 0 || entry + delta >= entries.length) return;
      entry += delta;
      location.href = entries[entry];
      await window.emit("popstate");
    },
  };
  const state = {
    holdHistory: false, holdModels: false, holdStorage: false, holdDeletions: false, holdSession, activeModelId: "tcn-1",
    now: Date.parse("2026-01-01T00:00:30Z"), names: new Map(),
  };
  const models = [{model_version_id: "baseline-1"}, {model_version_id: "tcn-1"}];
  const items = Array.from({length: count}, (_, index) => ({
    analysis_id: id(index + 1), snapshot_id: id(1000 + index),
    run_id: `run-${index + 1}`, source_id: "market", result_available: false,
    instrument_ids: [index % 2 ? "ETH/USD" : "BTC/USD"], step_count: 12,
    job: {state: "running", created_at: "2026-01-01T00:00:00Z", model: {model_version_id: "tcn-1"}},
  }));
  function groups(values = items) {
    const grouped = new Map();
    for (const item of values) {
      if (!grouped.has(item.snapshot_id)) {
        const all = items.filter((candidate) => candidate.snapshot_id === item.snapshot_id);
        const name = state.names.get(item.snapshot_id);
        grouped.set(item.snapshot_id, {
          snapshot_id: item.snapshot_id, source_id: item.source_id, run_id: item.run_id,
          instrument_ids: item.instrument_ids, step_count: 12, created_at: item.job.created_at,
          display_name: name?.display_name ?? null, name_revision: name?.revision ?? 0,
          analysis_count: all.length,
          successful_analysis_count: all.filter((candidate) => candidate.job.state === "succeeded").length,
          matching_analysis_count: 0, latest_analysis: item,
        });
      }
      grouped.get(item.snapshot_id).matching_analysis_count++;
    }
    return [...grouped.values()];
  }
  const usage = {used_bytes: 1024, reserved_bytes: 0, limit_bytes: 1024 ** 3, available_bytes: 1024 ** 3 - 1024};
  const firstPage = () => ({
    experiments: {items: groups().slice(0, 21), offset: 0},
    models: {items: models.slice(0, 51), active_model_version_id: state.activeModelId, offset: 0},
    storage: usage,
    deletions: {items: [], offset: 0},
  });
  let timerId = 0;
  const context = {
    document: Object.assign(new Element(), {getElementById: get, createElement: () => new Element()}),
    window: Object.assign(window, {history, sessionStorage}), location, URL, URLSearchParams, AbortController, AbortSignal: abortSignal, TextDecoder, console,
    Date: class extends Date { static now() { return state.now; } },
    crypto: require("node:crypto"),
    setTimeout: (callback, delay) => { callback.delay = delay; timers.set(++timerId, callback); return timerId; },
    clearTimeout: (number) => timers.delete(number),
    fetch: (url, options) => {
      let resolve;
      const promise = new Promise((done) => { resolve = done; });
      const call = {url, options, settled: false, reply(value, status = 200, headers) {
        assert.equal(this.settled, false);
        this.settled = true;
        resolve(response(value, status, headers));
      }};
      calls.push(call);
      if (url === initialSession && !state.holdSession) {
        call.reply(holdWorkspace ? session : {...session, workspace: firstPage()});
      } else if (url === "/api/v1/session" && !state.holdSession) call.reply(session);
      else if (url === "/api/v1/workspace" && !holdWorkspace) call.reply(firstPage());
      else if (url.startsWith("/api/v1/deletions?") && !state.holdDeletions) call.reply({items: []});
      else if (url === "/api/v1/storage" && !state.holdStorage) call.reply(usage);
      else if (url.startsWith("/api/v1/models?") && !state.holdModels) {
        const query = new URL(url, location.href).searchParams;
        assert.equal(query.get("published_only"), "true");
        const offset = Number(query.get("offset"));
        call.reply({items: models.slice(offset, offset + Number(query.get("limit"))), active_model_version_id: state.activeModelId});
      }
      else if ((url.startsWith("/api/v1/analyses?") || url.startsWith("/api/v1/experiments?")) && !state.holdHistory) {
        const query = new URL(url, location.href).searchParams;
        const offset = Number(query.get("offset"));
        const term = (query.get("q") || "").toLowerCase();
        const status = query.get("state");
        const snapshot = query.get("snapshot_id");
        const filtered = items.filter((item) =>
          [state.names.get(item.snapshot_id)?.display_name, item.run_id, item.source_id, ...item.instrument_ids, item.job.model.model_version_id, item.analysis_id].join(" ").toLowerCase().includes(term)
          && (!snapshot || item.snapshot_id === snapshot)
          && (!status || (status === "active" ? ["queued", "running", "cancel_requested"].includes(item.job.state) : item.job.state === status)));
        const result = url.startsWith("/api/v1/experiments?") ? groups(filtered) : filtered;
        call.reply({items: result.slice(offset, offset + Number(query.get("limit")))});
      }
      return promise;
    },
  };
  await loadWorkspace(context);
  return {
    get, calls, state, location, window, document: context.document, timers, items, models, groups, firstPage,
    select: (index) => get("history-list").children[index].children[0].click(),
    pending: (url) => {
      const call = calls.find((item) => item.url === url && !item.settled);
      assert.ok(call, `No pending request: ${url}`);
      return call;
    },
    rows: () => get("history-list").children.map((row) => row.children[0].dataset.analysisId),
  };
}

function metadata(job, state = "running") {
  return {
    snapshot_id: id(1000),
    instrument_ids: ["BTC/USD"], step_count: 12,
    result_available: state === "succeeded", report_available: state === "succeeded",
    job: {operation_id: job, state, stage: "predicting", failure: null, model: {model_version_id: "test-model"}},
  };
}

function deletionPlan(kind = "experiment", target = id(1000)) {
  return {plan_id: id(9000), sha256: "a".repeat(64), target_kind: kind, target_id: target,
    analysis_count: 1, experiment_count: kind === "experiment" ? 1 : 0,
    object_count: 1, size_bytes: 1024, blockers: [],
    created_at: "2026-01-01T00:00:00Z", expires_at: "2026-01-01T00:10:00Z"};
}

function deletionReceipt(plan, state = "completed") {
  return {deletion_id: plan.plan_id, sha256: plan.sha256, target_kind: plan.target_kind,
    target_id: plan.target_id, state, analysis_count: plan.analysis_count,
    experiment_count: plan.experiment_count, reclaimed_bytes: state === "completed" ? 1024 : 0,
    pending_bytes: state === "completed" ? 0 : 1024, pending_objects: state === "completed" ? 0 : 1,
    failure: state === "completed" ? null : "Storage is temporarily unavailable."};
}

test("experiment deletion requires review and blocks referenced data", async () => {
  const ui = await workspace(2);
  await flush();
  const plan = deletionPlan();
  plan.blockers = [{code: "dataset_reference", count: 1, message: "This experiment belongs to a dataset."}];
  void byClass(ui.get("history-list").children[0], "experiment-delete").click();
  assert.equal(ui.get("deletion-dialog").open, true);
  assert.equal(ui.get("deletion-confirm").disabled, true);
  ui.pending(`/api/v1/experiments/${id(1000)}/deletion-preview`).reply(plan);
  await flush();
  assert.ok(ui.get("deletion-summary").textContent.includes(plan.target_id));
  assert.match(ui.get("deletion-summary").textContent, /1 experiment and 1 analysis/);
  assert.match(ui.get("deletion-storage").textContent, /1 KiB/);
  assert.equal(ui.get("deletion-blockers").children[0].textContent, plan.blockers[0].message);
  await ui.get("deletion-confirm").emit("click");
  assert.equal(ui.calls.some((call) => call.url === `/api/v1/deletions/${plan.plan_id}`), false);
  await ui.get("deletion-cancel").click();
  assert.equal(ui.get("deletion-dialog").open, false);
  assert.equal(ui.rows().length, 2);
});

test("deletion keeps quota charged while cleanup is pending and retries the reviewed plan", async () => {
  const ui = await workspace(2);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A", "failed"));
  await flush();
  assert.equal(ui.get("delete-analysis").hidden, false);
  const plan = deletionPlan("analysis", id(1));
  void ui.get("delete-analysis").click();
  ui.pending(`/api/v1/analyses/${id(1)}/deletion-preview`).reply(plan);
  await flush();
  assert.ok(ui.get("deletion-summary").textContent.includes(plan.target_id));
  ui.state.holdStorage = true;
  void ui.get("deletion-confirm").click();
  const apply = ui.pending(`/api/v1/deletions/${plan.plan_id}`);
  assert.equal(ui.get("deletion-cancel").disabled, true);
  await ui.get("deletion-dialog").emit("cancel", {preventDefault() {}});
  assert.equal(ui.get("deletion-dialog").open, true);
  assert.equal(apply.options.method, "POST");
  assert.deepEqual(JSON.parse(apply.options.body), {sha256: plan.sha256});
  assert.equal(apply.options.headers["X-CSRF-Token"], "test-csrf");
  assert.equal(ui.get("storage-usage").textContent, "Storage: 1 KiB of 1 GiB");
  await ui.get("deletion-confirm").emit("click");
  assert.equal(ui.calls.filter((call) => call.url === apply.url).length, 1);
  ui.items.shift();
  apply.reply(deletionReceipt(plan, "pending"));
  await flush();
  assert.equal(ui.get("analysis-panel").hidden, true);
  assert.equal(new URL(ui.location.href).searchParams.has("analysis"), false);
  assert.deepEqual(ui.rows(), [id(2)]);
  assert.equal(ui.get("deletion-dialog").open, true);
  assert.match(ui.get("deletion-status").textContent, /temporarily unavailable/);
  assert.match(ui.get("deletion-storage").textContent, /still counts/);
  assert.equal(ui.get("deletion-confirm").textContent, "Retry cleanup");
  ui.pending("/api/v1/storage").reply({used_bytes: 0, reserved_bytes: 1024,
    limit_bytes: 1024 ** 3, available_bytes: 1024 ** 3 - 1024});
  await flush();
  assert.equal(ui.get("storage-usage").textContent, "Storage: 1 KiB of 1 GiB");
  ui.state.now += 60 * 60 * 1000;
  void ui.get("deletion-confirm").click();
  const retry = ui.pending(apply.url);
  assert.deepEqual(JSON.parse(retry.options.body), {sha256: plan.sha256});
  retry.reply(deletionReceipt(plan));
  await flush();
  ui.pending("/api/v1/storage").reply({used_bytes: 0, reserved_bytes: 0,
    limit_bytes: 1024 ** 3, available_bytes: 1024 ** 3});
  await flush();
  assert.equal(ui.get("deletion-dialog").open, false);
  assert.match(ui.get("notice").textContent, /Deleted 1 analysis. Released 1 KiB/);
  assert.equal(ui.get("storage-usage").textContent, "Storage: 0 B of 1 GiB");
});

test("an uncertain deletion checks status before another mutation", async () => {
  const ui = await workspace(1);
  await flush();
  const plan = deletionPlan();
  void byClass(ui.get("history-list").children[0], "experiment-delete").click();
  ui.pending(`/api/v1/experiments/${id(1000)}/deletion-preview`).reply(plan);
  await flush();
  void ui.get("deletion-confirm").click();
  ui.pending(`/api/v1/deletions/${plan.plan_id}`).reply({error: {message: "Connection interrupted."}}, 503);
  await flush();
  assert.equal(ui.rows().length, 1);
  assert.equal(ui.get("deletion-confirm").textContent, "Check deletion");
  void ui.get("deletion-confirm").click();
  const check = ui.pending(`/api/v1/deletions/${plan.plan_id}`);
  assert.equal(check.options.method, "GET");
  check.reply({error: {message: "Not found."}}, 404);
  await flush();
  assert.equal(ui.get("deletion-confirm").disabled, true);
  assert.equal(ui.get("deletion-refresh").hidden, false);
  assert.match(ui.get("deletion-status").textContent, /not recorded/);
  assert.equal(ui.calls.filter((call) => call.url === check.url && call.options.method === "POST").length, 1);
});

test("late deletion previews cannot replace another target or survive sign-out", async () => {
  const ui = await workspace(2);
  await flush();
  void byClass(ui.get("history-list").children[0], "experiment-delete").click();
  const stale = ui.pending(`/api/v1/experiments/${id(1000)}/deletion-preview`);
  assert.equal(ui.get("deletion-cancel").disabled, false);
  await ui.get("deletion-cancel").click();
  assert.equal(ui.get("deletion-dialog").open, false);
  void byClass(ui.get("history-list").children[1], "experiment-delete").click();
  const latest = ui.pending(`/api/v1/experiments/${id(1001)}/deletion-preview`);
  latest.reply(deletionPlan("experiment", id(1001)));
  await flush();
  const title = ui.get("deletion-summary").textContent;
  stale.reply(deletionPlan());
  await flush();
  assert.equal(ui.get("deletion-summary").textContent, title);
  void byClass(ui.get("history-list").children[0], "experiment-delete").click();
  const signedOut = ui.pending(`/api/v1/experiments/${id(1000)}/deletion-preview`);
  await ui.get("logout").click();
  signedOut.reply(deletionPlan());
  await flush();
  assert.equal(ui.get("deletion-dialog").open, false);
  assert.equal(ui.get("deletion-summary").textContent, "");
  assert.equal(ui.get("pending-deletions").hidden, true);
});

test("expired previews require a new review before deleting", async () => {
  const ui = await workspace(1);
  await flush();
  void byClass(ui.get("history-list").children[0], "experiment-delete").click();
  const plan = deletionPlan();
  ui.pending(`/api/v1/experiments/${id(1000)}/deletion-preview`).reply(plan);
  await flush();
  ui.state.now += 60 * 60 * 1000;
  await ui.get("deletion-confirm").click();
  assert.equal(ui.get("deletion-confirm").disabled, true);
  assert.equal(ui.get("deletion-refresh").hidden, false);
  assert.match(ui.get("deletion-status").textContent, /expired/);
  assert.equal(ui.calls.some((call) => call.url === `/api/v1/deletions/${plan.plan_id}`), false);
});

test("pending deletions survive workspace reload through server receipts", async () => {
  const ui = await workspace(0);
  await flush();
  ui.state.holdDeletions = true;
  await ui.get("refresh-analyses").click();
  const plan = deletionPlan();
  const receipt = deletionReceipt(plan, "pending");
  ui.pending("/api/v1/deletions?limit=21&offset=0").reply({items: [receipt]});
  await flush();
  assert.equal(ui.get("pending-deletions").hidden, false);
  await ui.get("pending-deletions-refresh").click();
  ui.pending("/api/v1/deletions?limit=21&offset=0").reply({error: {message: "Try again."}}, 503);
  await flush();
  assert.match(ui.get("pending-deletion-status").textContent, /Try again/);
  void ui.get("pending-deletion-list").children[0].children[0].click();
  ui.pending(`/api/v1/deletions/${plan.plan_id}`).reply(receipt);
  await flush();
  assert.equal(ui.get("deletion-confirm").textContent, "Retry cleanup");
  void ui.get("deletion-confirm").click();
  const apply = ui.pending(`/api/v1/deletions/${plan.plan_id}`);
  assert.equal(apply.options.method, "POST");
  assert.deepEqual(JSON.parse(apply.options.body), {sha256: plan.sha256});
  assert.equal(ui.calls.some((call) => call.url.endsWith("/deletion-preview")), false);
});

test("empty experiments remain visible and can be renamed or deleted", async () => {
  const ui = await workspace(1);
  await flush();
  const empty = {...ui.groups()[0], latest_analysis: null, analysis_count: 0,
    successful_analysis_count: 0, matching_analysis_count: 0};
  ui.state.holdHistory = true;
  void ui.get("refresh-analyses").click();
  ui.pending("/api/v1/experiments?limit=21&offset=0").reply({items: [empty]});
  await flush();
  const card = ui.get("history-list").children[0];
  assert.equal(card.children[0].getAttribute("href"), null);
  assert.equal(byClass(card, "experiment-expand").hidden, true);
  assert.equal(byClass(card, "experiment-rename").hidden, false);
  assert.equal(byClass(card, "experiment-delete").hidden, false);
  await byClass(card, "experiment-setup").click();
  assert.equal(ui.get("file-name").textContent, empty.run_id);
  assert.equal(ui.get("classify").disabled, false);
  assert.equal(ui.calls.some(call => call.options.method === "POST"), false);
  void byClass(card, "experiment-delete").click();
  const plan = {...deletionPlan(), analysis_count: 0};
  ui.pending(`/api/v1/experiments/${id(1000)}/deletion-preview`).reply(plan);
  await flush();
  assert.match(ui.get("deletion-summary").textContent, /1 experiment$/);
  void ui.get("deletion-confirm").click();
  ui.pending(`/api/v1/deletions/${plan.plan_id}`).reply(deletionReceipt(plan));
  await flush();
  assert.equal(ui.get("file-details").hidden, true);
  assert.equal(ui.get("classify").disabled, true);
});

test("the example follows the same validation and model selection as a file", async () => {
  const ui = await workspace(0);
  await flush();
  const body = fs.readFileSync(path.join(root, "src/regimex/web/mixed-market.json"), "utf8");
  void ui.get("try-example").click();
  ui.pending("/examples/mixed-market.json").reply(body);
  await flush();
  const validation = ui.pending("/api/v1/validate");
  assert.equal(validation.options.body, body);
  const input = JSON.parse(body);
  validation.reply({content_sha256: input.content_sha256, source_id: input.source.source_id,
    source_snapshot_id: input.source.snapshot_id, run_id: input.source.run_id,
    step_count: input.time_grid.step_count, instrument_ids: input.instruments.map(item => item.instrument_id)});
  await flush();
  assert.match(ui.get("file-summary").textContent, /256 steps/);
  assert.equal(ui.get("classify").disabled, false);
  assert.equal(ui.calls.some(call => call.url === "/api/v1/snapshots"), false);
  void ui.get("classify").click();
  assert.equal(ui.pending("/api/v1/snapshots").options.body, body);
});

test("choosing a saved experiment supersedes validation and submits its existing snapshot", async () => {
  const ui = await workspace(1);
  await flush();
  const empty = {...ui.groups()[0], latest_analysis: null, analysis_count: 0,
    successful_analysis_count: 0, matching_analysis_count: 0, display_name: "Before analysis",
    step_count: null, instrument_ids: []};
  ui.state.holdHistory = true;
  void ui.get("refresh-analyses").click();
  ui.pending("/api/v1/experiments?limit=21&offset=0").reply({items: [empty]});
  await flush();
  void ui.get("export-file").emit("change", {target: {files: [batchFile("upload.json")]}});
  await flush();
  const oldValidation = ui.pending("/api/v1/validate");
  await byClass(ui.get("history-list").children[0], "experiment-setup").click();
  oldValidation.reply({step_count: 120, instrument_ids: ["ETH/USD"]});
  await flush();
  assert.equal(ui.get("file-name").textContent, "Before analysis");
  assert.equal(ui.get("file-summary").textContent, "Saved experiment · run-1");
  ui.get("upload-model").value = "baseline-1";
  void ui.get("classify").click();
  const admission = ui.pending("/api/v1/analyses");
  assert.deepEqual(JSON.parse(admission.options.body), {snapshot_id: empty.snapshot_id, model_version_id: "baseline-1"});
  assert.equal(ui.calls.some(call => call.url === "/api/v1/snapshots"), false);
});

test("storage shows saved and reserved bytes, handles errors and refreshes", async () => {
  const ui = await workspace();
  await flush();
  assert.equal(ui.get("storage-usage").textContent, "Storage: 1 KiB of 1 GiB");
  assert.equal(ui.get("storage-reserved").hidden, true);
  ui.state.holdStorage = true;
  await ui.get("refresh-analyses").click();
  ui.pending("/api/v1/storage").reply({
    used_bytes: 1024, reserved_bytes: 1024, limit_bytes: 2048, available_bytes: 0,
  });
  await flush();
  assert.equal(ui.get("storage-usage").textContent, "Storage: 2 KiB of 2 KiB");
  assert.match(ui.get("storage-available").textContent, /limit reached/);
  assert.match(ui.get("storage-reserved").textContent, /1 KiB reserved/);
  assert.equal(ui.get("storage-reserved").hidden, false);
  await ui.get("refresh-analyses").click();
  ui.pending("/api/v1/storage").reply({error: {message: "Unavailable"}}, 503);
  await flush();
  assert.equal(ui.get("storage-usage").textContent, "Storage usage unavailable.");
  assert.equal(ui.get("storage-reserved").hidden, true);
  ui.state.holdStorage = false;
  await ui.get("refresh-analyses").click();
  await flush();
  assert.equal(ui.get("storage-usage").textContent, "Storage: 1 KiB of 1 GiB");
});

test("outdated storage requests cannot overwrite refreshes or a signed-out workspace", async () => {
  const ui = await workspace();
  await flush();
  ui.state.holdStorage = true;
  await ui.get("refresh-analyses").click();
  const stale = ui.pending("/api/v1/storage");
  await ui.get("refresh-analyses").click();
  const latest = ui.calls.filter((call) => call.url === "/api/v1/storage" && !call.settled).at(-1);
  latest.reply({used_bytes: 2048, reserved_bytes: 0, limit_bytes: 4096, available_bytes: 2048});
  await flush();
  stale.reply({used_bytes: 0, reserved_bytes: 0, limit_bytes: 4096, available_bytes: 4096});
  await flush();
  assert.equal(ui.get("storage-usage").textContent, "Storage: 2 KiB of 4 KiB");
  await ui.get("refresh-analyses").click();
  const signedOut = ui.pending("/api/v1/storage");
  await ui.get("logout").click();
  await flush();
  signedOut.reply({used_bytes: 4096, reserved_bytes: 0, limit_bytes: 4096, available_bytes: 0});
  await flush();
  assert.equal(ui.get("storage-status").hidden, true);
  assert.equal(ui.get("storage-usage").textContent, "");
});

test("selection clears cancellation before loading and after a load failure", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A"));
  await flush();
  assert.equal(ui.get("cancel").hidden, false);
  assert.equal(ui.get("history-list").children[0].children[0]["aria-current"], "true");
  void ui.select(1);
  assert.equal(ui.get("cancel").hidden, true);
  assert.equal(ui.get("cancel").disabled, true);
  assert.equal(ui.get("analysis-identity").textContent, id(2));
  assert.equal(ui.get("history-list").children[0].children[0]["aria-current"], undefined);
  assert.equal(ui.get("history-list").children[1].children[0]["aria-current"], "true");
  // Even a synthetic event on the disabled button cannot target the prior job.
  await ui.get("cancel").emit("click");
  ui.pending(`/api/v1/analyses/${id(2)}`).reply({error: {message: "Load failed"}}, 503);
  await flush();
  await ui.get("cancel").emit("click");
  assert.equal(ui.calls.filter((call) => call.url.endsWith("/cancel")).length, 0);
  assert.match(ui.get("job-guidance").textContent, /Load failed.*Retrying automatically/);
  assert.equal(ui.get("job-guidance").hidden, false);
  assert.equal(ui.get("job-detail").textContent, "");
  void ui.get("retry").click();
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(metadata("job-B"));
  await flush();
  assert.equal(ui.get("job-guidance").hidden, true);
  assert.equal(ui.get("retry").hidden, true);
});

test("status reads back off until the next successful response and stop on a permanent error", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  const path = `/api/v1/analyses/${id(1)}`;
  for (const delay of [1500, 3000, 6000, 12000, 24000, 30000, 30000]) {
    ui.pending(path).reply({error: {message: "Try later"}}, 503);
    await flush();
    const [timer] = ui.timers.values();
    assert.equal(timer.delay, delay);
    void timer();
  }
  ui.pending(path).reply(metadata("job-A"));
  await flush();
  assert.equal(ui.get("job-guidance").hidden, true);
  assert.equal(ui.get("retry").hidden, true);
  const [running] = ui.timers.values();
  assert.equal(running.delay, 1500);
  void running();
  ui.pending(path).reply({error: {message: "Too many requests"}}, 429);
  await flush();
  const [recovery] = ui.timers.values();
  assert.equal(recovery.delay, 1500);
  void recovery();
  ui.pending(path).reply({error: {message: "Analysis not found"}}, 404);
  await flush();
  assert.equal(ui.timers.size, 0);
  assert.equal(ui.get("analysis-panel").hidden, true);
  assert.equal(ui.get("cancel").hidden, true);
  assert.equal(ui.get("rerun-controls").hidden, true);
  assert.equal(ui.get("notice").textContent, "Analysis not found");
  assert.ok(ui.calls.every(call => call.options.method === "GET"));
});

test("hiding the document suspends status reads and ignores an earlier response on return", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  const path = `/api/v1/analyses/${id(1)}`;
  const first = ui.pending(path);
  ui.document.hidden = true;
  await ui.document.emit("visibilitychange");
  assert.equal(first.options.signal.aborted, true);
  ui.document.hidden = false;
  await ui.document.emit("visibilitychange");
  const reads = ui.calls.filter(call => call.url === path);
  assert.equal(reads.length, 2);
  reads[1].reply(metadata("job-A", "cancelled"));
  await flush();
  first.reply(metadata("job-A", "running"));
  await flush();
  assert.equal(ui.get("job-state").textContent, "Cancelled");
  const historyReads = () => ui.calls.filter(call => call.url.startsWith("/api/v1/experiments?")).length;
  const before = historyReads();
  assert.equal(ui.timers.size, 1);
  ui.timers.values().next().value();
  await flush();
  assert.equal(historyReads(), before + 1);
  assert.equal(ui.calls.filter(call => call.url === path).length, 2);
  ui.document.hidden = true;
  await ui.document.emit("visibilitychange");
  ui.document.hidden = false;
  await ui.document.emit("visibilitychange");
  assert.equal(ui.calls.filter(call => call.url === path).length, 2);
});

test("late cancellation responses cannot change another analysis or its actions", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A"));
  await flush();
  void ui.get("cancel").click();
  const cancelling = ui.pending("/api/v1/jobs/job-A/cancel");
  void ui.select(1);
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(metadata("job-B"));
  await flush();
  cancelling.reply({error: {message: "Old cancellation failed"}}, 503);
  await flush();
  assert.equal(ui.get("notice").hidden, true);
  assert.equal(ui.get("cancel").disabled, false);
  assert.equal(ui.get("analysis-identity").textContent.startsWith(id(2)), true);
  void ui.get("cancel").click();
  assert.equal(ui.pending("/api/v1/jobs/job-B/cancel").options.method, "POST");
  assert.equal(ui.calls.filter((call) => call.url === `/api/v1/analyses/${id(2)}`).length, 1);
});

test("returning to the same analysis ignores a response from its earlier selection", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  const stale = ui.pending(`/api/v1/analyses/${id(1)}`);
  void ui.select(1);
  void ui.select(0);
  const latest = ui.calls.filter((call) => call.url === `/api/v1/analyses/${id(1)}`).at(-1);
  latest.reply(metadata("new-job", "queued"));
  await flush();
  stale.reply(metadata("old-job", "failed"));
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(metadata("other-job", "failed"));
  await flush();
  assert.equal(ui.get("job-state").textContent, "Queued");
  void ui.get("cancel").click();
  assert.ok(ui.pending("/api/v1/jobs/new-job/cancel"));
});

test("cancellation invalidates an earlier in-flight poll of the same analysis", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A"));
  await flush();
  void Array.from(ui.timers.values())[0]();
  const stale = ui.pending(`/api/v1/analyses/${id(1)}`);
  void ui.get("cancel").click();
  await ui.get("cancel").emit("click");
  assert.equal(ui.calls.filter((call) => call.url.endsWith("/cancel")).length, 1);
  ui.pending("/api/v1/jobs/job-A/cancel").reply({});
  await flush();
  const latest = ui.calls.filter((call) => call.url === `/api/v1/analyses/${id(1)}`).at(-1);
  latest.reply(metadata("job-A", "cancel_requested"));
  await flush();
  stale.reply(metadata("job-A", "running"));
  await flush();
  assert.equal(ui.get("cancel").hidden, true);
  assert.equal(ui.get("job-state").textContent, "Cancelling");
});

test("a late successful status cannot install the previous report", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  const stale = ui.pending(`/api/v1/analyses/${id(1)}`);
  void ui.select(1);
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(metadata("job-B"));
  stale.reply(metadata("job-A", "succeeded"));
  await flush();
  assert.equal(ui.get("result").hidden, true);
  assert.equal(ui.get("download-report").hidden, true);
  assert.equal(ui.get("report-preview").src, undefined);
  assert.equal(ui.get("job-state").textContent, "Running");
});

async function openSavedAnalysis(grid) {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply({...metadata("finished", "succeeded"), ...grid});
  await flush();
  assert.equal(ui.calls.some(call => call.url.endsWith("/result")), false);
  return ui;
}

test("the status instruments identify the open analysis and its deletion preview", async () => {
  const ui = await openSavedAnalysis({instrument_ids: ["BTC/USD", "ETH/USD"]});
  assert.equal(ui.get("analysis-title").textContent, "BTC/USD, ETH/USD");
  void ui.get("delete-analysis").click();
  ui.pending(`/api/v1/analyses/${id(1)}/deletion-preview`).reply(deletionPlan("analysis", id(1)));
  await flush();
  assert.match(ui.get("deletion-summary").textContent, /BTC\/USD, ETH\/USD/);
});

test("saved analyses require a complete status grid and preserve instrument IDs", async () => {
  for (const [ids, steps, valid] of [
    [[], null, false], [undefined, undefined, false], [[], 12, false], [["A"], null, false],
    [[" ", "💹".repeat(128)], 4096, true], [["A"], 4097, false], [["A", "B", "C"], 1, false],
    [["A", "A"], 1, false], [[""], 1, false], [["💹".repeat(129)], 1, false], [["\ud800"], 1, false],
  ]) {
    const ui = await openSavedAnalysis({instrument_ids: ids, step_count: steps});
    assert.equal(ui.get("result").hidden, !valid, JSON.stringify({ids, steps}));
    assert.equal(ui.get("download-report").hidden, !valid);
    if (valid) assert.equal(ui.get("analysis-title").textContent, ids.join(", "));
    else assert.match(ui.get("job-guidance").textContent, /observation grid/);
  }
});

test("polling rejects a missing or changed grid instead of repairing the last status", async () => {
  for (const grid of [
    {instrument_ids: [], step_count: null}, {instrument_ids: ["ETH/USD"], step_count: 81},
    {instrument_ids: ["BTC/USD"], step_count: 80},
  ]) {
    const ui = await workspace(1);
    await flush();
    void ui.select(0);
    const path = `/api/v1/analyses/${id(1)}`;
    ui.pending(path).reply({...metadata("same-job"), instrument_ids: ["ETH/USD"], step_count: 80});
    await flush();
    void ui.timers.values().next().value();
    ui.pending(path).reply({...metadata("same-job", "succeeded"), ...grid});
    await flush();
    assert.equal(ui.calls.some(call => call.url.endsWith("/result")), false);
    assert.equal(ui.get("result").hidden, true);
    assert.match(ui.get("job-guidance").textContent, /observation grid/);
  }
});

test("a broken grid on refresh hides the previous report and waits for a manual retry", async () => {
  const ui = await openSavedAnalysis({});
  assert.equal(ui.get("result").hidden, false);
  void ui.get("refresh-analyses").click();
  await flush();
  const path = `/api/v1/analyses/${id(1)}`;
  ui.pending(path).reply({...metadata("finished", "succeeded"), instrument_ids: [], step_count: null});
  await flush();
  assert.equal(ui.get("result").hidden, true);
  assert.equal(ui.get("download-report").hidden, true);
  assert.equal(ui.get("report-preview").hidden, true);
  assert.doesNotMatch(ui.get("job-guidance").textContent, /Retrying automatically/);
  void ui.get("retry").click();
  ui.pending(path).reply(metadata("finished", "succeeded"));
  await flush();
  assert.equal(ui.get("result").hidden, false);
  assert.equal(ui.calls.some(call => call.url.endsWith("/result")), false);
});

test("an older job without a grid can be cancelled or opened when it finishes", async () => {
  for (const cancel of [true, false]) {
    const ui = await workspace(1);
    await flush();
    void ui.select(0);
    const path = `/api/v1/analyses/${id(1)}`;
    const running = {...metadata("same-job"), instrument_ids: [], step_count: null};
    ui.pending(path).reply(running);
    await flush();
    assert.equal(ui.get("cancel").hidden, false);
    if (cancel) {
      void ui.get("cancel").click();
      ui.pending("/api/v1/jobs/same-job/cancel").reply({});
      await flush();
      ui.pending(path).reply({...running, job: {...running.job, state: "cancelled"}});
      await flush();
      assert.equal(ui.get("job-state").textContent, "Cancelled");
    } else {
      void ui.timers.values().next().value();
      ui.pending(path).reply(metadata("same-job", "succeeded"));
      await flush();
      assert.equal(ui.get("result").hidden, false);
    }
    assert.equal(ui.calls.some(call => call.url.endsWith("/result")), false);
  }
});

test("a completed analysis shows its snapshot summary without fetching the full result", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply({
    ...metadata("finished", "succeeded"), instrument_ids: ["ADA/USD", "ETH/USD"], step_count: 512,
  });
  await flush();
  assert.equal(ui.get("report-preview").src, `/api/v1/analyses/${id(1)}/report/preview`);
  assert.equal(ui.calls.some((call) => call.url.endsWith("/result")), false);
  const summary = ui.get("result-summary").children;
  assert.equal(ui.get("analysis-title").textContent, "ADA/USD, ETH/USD");
  assert.equal(summary[0].children[0].textContent, "Model used");
  assert.equal(summary[0].children[1].textContent, "test-model");
  assert.equal(summary[1].children[1].textContent, "512");
});

test("history pages reach every analysis without accumulating unbounded DOM rows", async () => {
  const ui = await workspace(45);
  await flush();
  assert.deepEqual(ui.rows(), Array.from({length: 20}, (_, index) => id(index + 1)));
  assert.equal(ui.get("history-previous").disabled, true);
  ui.get("history-list").scrollTop = 280;
  await ui.get("history-next").click();
  assert.equal(ui.get("history-list").scrollTop, 0);
  assert.deepEqual(ui.rows(), Array.from({length: 20}, (_, index) => id(index + 21)));
  assert.equal(ui.get("history-range").textContent, "21–40");
  await ui.get("history-next").click();
  assert.deepEqual(ui.rows(), [41, 42, 43, 44, 45].map(id));
  assert.equal(ui.get("history-next").disabled, true);
  await ui.get("history-previous").click();
  assert.equal(ui.rows()[0], id(21));
  ui.get("history-list").scrollTop = 70;
  await ui.get("refresh-analyses").click();
  assert.equal(ui.get("history-list").scrollTop, 70);
  assert.equal(ui.rows()[0], id(21));
  assert.equal(ui.get("history-range").textContent, "21–40");
});

test("late history pages cannot replace a newer refresh", async () => {
  const ui = await workspace();
  await flush();
  ui.state.holdHistory = true;
  void ui.get("history-next").click();
  const stale = ui.pending("/api/v1/experiments?limit=21&offset=20");
  void ui.get("refresh-analyses").click();
  const fresh = ui.calls.at(-1);
  assert.equal(stale.url, fresh.url);
  assert.equal(stale.options.signal.aborted, true);
  fresh.reply({items: ui.groups(ui.items.slice(20, 23))});
  await flush();
  stale.reply({items: []});
  await flush();
  assert.deepEqual(ui.rows(), [21, 22, 23].map(id));
  assert.equal(ui.get("history-empty").hidden, true);
  assert.equal(ui.get("history-next").disabled, true);
  assert.equal(ui.get("history-previous").disabled, false);
});

test("when a filtered page disappears, refresh returns to the preceding results", async () => {
  const ui = await workspace(85);
  await flush();
  ui.get("history-search").value = "BTC/USD";
  await ui.get("history-filters").emit("submit", {preventDefault() {}});
  await ui.get("history-next").click();
  await ui.get("history-next").click();
  assert.equal(ui.get("history-range").textContent, "41–43");
  ui.items.splice(80);
  await ui.get("refresh-analyses").click();
  assert.deepEqual(ui.rows(), Array.from({length: 20}, (_, index) => id(41 + 2 * index)));
  assert.equal(ui.get("history-range").textContent, "21–40");
  assert.equal(ui.get("history-next").disabled, true);
  assert.equal(ui.get("history-search").value, "BTC/USD");
});

test("experiment rows abbreviate generated versions only while they are unambiguous", async () => {
  const ui = await workspace(3);
  await flush();
  const ids = ["model-" + "aa11".repeat(8), "model-" + "bb12".repeat(8), "desk-policy-3"];
  ui.items.forEach((item, index) => { item.job.model.model_version_id = ids[index]; });
  await ui.get("refresh-analyses").click();
  await flush();
  const models = () => ui.get("history-list").children.map(card => byClass(card, "history-model"));
  assert.deepEqual(models().map(node => node.title), ids);
  assert.deepEqual(models().map(node => node.textContent), ["Model aa11aa11", "Model bb12bb12", ids[2]]);
  ids[1] = ids[0].slice(0, -1) + "f";
  ui.items[1].job.model.model_version_id = ids[1];
  await ui.get("refresh-analyses").click();
  await flush();
  assert.deepEqual(models().map(node => node.textContent), ids);
});

test("history shows experiment and model names and filters all pages on the server", async () => {
  const ui = await workspace(60);
  await flush();
  const row = ui.get("history-list").children[0].children[0];
  assert.equal(row.children[0].textContent, "BTC/USD");
  assert.equal(row.children[1].textContent, "tcn-1");
  ui.get("history-search").value = "BTC/USD";
  await ui.get("history-filters").emit("submit", {preventDefault() {}});
  assert.equal(ui.rows().length, 20);
  assert.equal(ui.rows()[19], id(39));
  await ui.get("history-next").click();
  assert.deepEqual(ui.rows(), Array.from({length: 10}, (_, index) => id(41 + 2 * index)));
  assert.equal(ui.get("history-range").textContent, "21–30");
  assert.equal(ui.get("history-next").disabled, true);
  ui.get("history-state").value = "failed";
  await ui.get("history-state").emit("change", {preventDefault() {}});
  assert.deepEqual(ui.rows(), []);
  assert.equal(ui.get("history-empty").textContent, "No experiments match these filters.");
  assert.equal(ui.get("history-pages").hidden, true);
  await ui.get("history-clear").click();
  assert.equal(ui.rows()[0], id(1));
  assert.equal(ui.get("history-search").value, "");
  assert.equal(ui.get("history-state").value, "");
  assert.equal(ui.get("history-clear").hidden, true);
});

test("late search responses cannot replace results for a newer query", async () => {
  const ui = await workspace();
  await flush();
  ui.state.holdHistory = true;
  ui.get("history-search").value = "ETH/USD";
  void ui.get("history-filters").emit("submit", {preventDefault() {}});
  const stale = ui.pending("/api/v1/experiments?limit=21&offset=0&q=ETH%2FUSD");
  ui.get("history-search").value = "BTC/USD";
  void ui.get("history-filters").emit("submit", {preventDefault() {}});
  ui.pending("/api/v1/experiments?limit=21&offset=0&q=BTC%2FUSD").reply({items: ui.groups([ui.items[0]])});
  await flush();
  stale.reply({items: ui.groups([ui.items[1]])});
  await flush();
  assert.deepEqual(ui.rows(), [id(1)]);
  assert.equal(ui.get("history-loading").hidden, true);
  assert.equal(ui.get("history-list")["aria-busy"], "false");
});

test("a failed selection leaves an active-only history without closing its details", async () => {
  const ui = await workspace(1);
  await flush();
  ui.get("history-state").value = "active";
  await ui.get("history-state").emit("change", {preventDefault() {}});
  void ui.select(0);
  ui.items[0].job.state = "failed";
  const value = metadata("job-A", "failed");
  value.job.failure = {code: "capacity_limit", message: "Time limit exceeded."};
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(value);
  await flush();
  assert.deepEqual(ui.rows(), []);
  assert.equal(ui.get("analysis-panel").hidden, false);
  assert.equal(ui.get("job-detail").textContent, "Time limit exceeded.");
  assert.equal(ui.get("history-empty").textContent, "No experiments match these filters.");
});

test("an in-flight history response cannot undo a terminal state observed by polling", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A"));
  await flush();
  ui.state.holdHistory = true;
  void ui.get("refresh-analyses").click();
  const stale = ui.pending("/api/v1/experiments?limit=21&offset=0");
  void Array.from(ui.timers.values())[0]();
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A", "failed"));
  await flush();
  const fresh = ui.calls.filter((call) => call.url === "/api/v1/experiments?limit=21&offset=0").at(-1);
  assert.notEqual(fresh, stale);
  fresh.reply({items: ui.groups([{...ui.items[0], job: {...ui.items[0].job, state: "failed"}}])});
  await flush();
  stale.reply({items: ui.groups()});
  await flush();
  assert.match(ui.get("history-list").children[0].children[0].children.at(-1).textContent, /^Failed/);
  assert.equal(ui.get("history-list").children[0].children[0]["aria-current"], "true");
});

test("export uploads reject malformed UTF-8 and preserve valid Unicode and numeric literals", async () => {
  const {readExportInput} = await loadWorkspace({TextDecoder}, "export-input.js");
  const prefix = '{"schema_version":"2.1","source_id":"';
  const suffix = '","value":1.2500}';
  const malformed = new Blob([prefix, Uint8Array.of(0xff), suffix]);
  await assert.rejects(readExportInput(malformed), /UTF-8/);
  const original = prefix + "台北\uFFFD" + suffix;
  assert.equal((await readExportInput(new Blob([original]))).text, original);
});

test("an older invalid-file response cannot replace the selected valid file", async () => {
  const ui = await workspace();
  await flush();
  void ui.get("export-file").emit("change", {target: {files: [batchFile("old.json")]}});
  await flush();
  const old = ui.pending("/api/v1/validate");
  void ui.get("export-file").emit("change", {target: {files: [batchFile("new.json")]}});
  await flush();
  assert.equal(old.options.signal.aborted, true);
  assert.equal(ui.get("file-summary").textContent, "Checking export…");
  assert.equal(ui.get("classify").disabled, true);
  const latest = ui.calls.filter((call) => call.url === "/api/v1/validate").at(-1);
  latest.reply({source_id: "test", run_id: "new", step_count: 1, instrument_ids: ["BTC/USD"]});
  await flush();
  old.reply({error: {message: "Old file invalid"}}, 422);
  await flush();
  assert.equal(ui.get("file-name").textContent, "new.json");
  assert.equal(ui.get("classify").disabled, false);
  assert.equal(ui.get("notice").hidden, true);
});

test("failed analyses show a reason and next action without offering an exhausted retry", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  const failure = metadata("job-A", "failed");
  Object.assign(failure.job, {
    attempt: 3, max_attempts: 3,
    failure: {code: "infrastructure_failure", message: "Storage was unavailable.", retryable: true},
  });
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(failure);
  await flush();
  assert.equal(ui.get("job-detail").textContent, "Storage was unavailable.");
  assert.equal(ui.get("job-guidance").hidden, false);
  assert.match(ui.get("job-guidance").textContent, /new analysis/);
  assert.match(ui.get("analysis-identity").textContent, /infrastructure_failure.*3\/3/);
  assert.equal(ui.get("retry").hidden, true);
  assert.equal(ui.get("cancel").hidden, true);
  assert.equal(ui.timers.size, 0);
  void ui.select(1);
  assert.equal(ui.get("job-guidance").hidden, true);
  assert.equal(ui.get("job-guidance").textContent, "");
});

test("validation errors identify the rejected field with bounded readable details", async () => {
  const ui = await workspace();
  await flush();
  const file = batchFile("bad.json");
  void ui.get("export-file").emit("change", {target: {files: [file]}});
  await flush();
  ui.pending("/api/v1/validate").reply({error: {
    code: "invalid_data", message: "Request validation failed.", detail_count: 21,
    details: Array.from({length: 6}, (_, index) => ({
      location: ["body", "body", "observations", index, "last_price"], message: "Input should be greater than 0",
    })),
  }}, 422);
  await flush();
  assert.equal(ui.get("file-name").textContent, "bad.json");
  assert.match(ui.get("file-summary").textContent, /body\.observations\.0\.last_price: Input should be greater than 0/);
  assert.match(ui.get("file-summary").textContent, /16 more validation errors\./);
  assert.doesNotMatch(ui.get("file-summary").textContent, /observations\.5/);
  assert.equal(ui.get("retry-validation").hidden, true);
  assert.equal(ui.get("classify").disabled, true);
});

test("a validation outage can be retried with the original export", async () => {
  const ui = await workspace();
  await flush();
  const body = '{"schema_version":"2.1","price":1.2300}';
  const file = batchFile("market.json", body);
  let reads = 0;
  const selected = {name: file.name, size: file.size, arrayBuffer() { reads++; return file.arrayBuffer(); }};
  void ui.get("export-file").emit("change", {target: {files: [selected]}});
  await flush();
  ui.pending("/api/v1/validate").reply({error: {message: "Service restarting."}}, 503);
  await flush();
  assert.equal(ui.get("classify").disabled, true);
  assert.equal(ui.get("file-summary").textContent, "Service restarting.");
  assert.equal(ui.get("retry-validation").hidden, false);
  await ui.get("retry-validation").click();
  await ui.get("retry-validation").click();
  await flush();
  const retry = ui.pending("/api/v1/validate");
  assert.equal(retry.options.body, body);
  assert.equal(reads, 1);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/validate").length, 2);
  assert.equal(ui.get("file-summary").textContent, "Checking export…");
  retry.reply({run_id: "morning", step_count: 12, instrument_ids: ["EUR/USD"]});
  await flush();
  assert.equal(ui.get("file-summary").textContent, "Ready · morning · 12 steps · EUR/USD");
  assert.equal(ui.get("classify").disabled, false);
  assert.equal(ui.calls.some(call => call.url === "/api/v1/snapshots"), false);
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

test("upload retries keep the captured model, snapshot and request identity", async () => {
  const ui = await workspace();
  await flush();
  const file = batchFile("input.json");
  void ui.get("export-file").emit("change", {target: {files: [file]}});
  await flush();
  ui.pending("/api/v1/validate").reply({step_count: 12, instrument_ids: ["BTC/USD"]});
  await flush();
  ui.get("upload-model").value = "baseline-1";
  await ui.get("upload-model").emit("change");
  void ui.get("classify").click();
  assert.equal(ui.get("upload-model").disabled, true);
  ui.get("upload-model").value = "tcn-1";
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2000)});
  await flush();
  const original = ui.pending("/api/v1/analyses");
  assert.deepEqual(JSON.parse(original.options.body), {snapshot_id: id(2000), model_version_id: "baseline-1"});
  original.reply({error: {message: "Connection lost after submission."}}, 503);
  await flush();
  void ui.get("retry").click();
  const repeated = ui.pending("/api/v1/analyses");
  assert.equal(repeated.options.body, original.options.body);
  assert.equal(repeated.options.headers["Idempotency-Key"], original.options.headers["Idempotency-Key"]);
  assert.equal(ui.calls.filter((call) => call.url === "/api/v1/snapshots").length, 1);
});

test("analysis submission explains capacity and preserves the same request through an outage", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("original", "failed"));
  await flush();
  void ui.get("rerun").click();
  const original = ui.pending("/api/v1/analyses");
  original.reply({error: {code: "capacity_limit", message: "Too many active requests."}}, 503, {"retry-after": "5"});
  await flush();
  assert.match(ui.get("job-guidance").textContent, /busy handling other requests.*5 seconds/);
  assert.match(ui.get("job-detail").textContent, /continue with the same request/);
  ui.state.now += 2000;
  await ui.get("retry").click();
  await flush();
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/analyses").length, 1);
  assert.match(ui.get("job-guidance").textContent, /Retry in 3 seconds/);
  for (const [status, error, message] of [
    [429, {code: "capacity_limit", message: "Wait for one of your jobs to finish."}, /one of your jobs/],
    [503, {code: "restore_incomplete", message: "Recovery in progress."}, /Recovery in progress/],
  ]) {
    ui.state.now += 5000;
    void ui.get("retry").click();
    const again = ui.pending("/api/v1/analyses");
    assert.equal(again.options.headers["Idempotency-Key"], original.options.headers["Idempotency-Key"]);
    assert.equal(again.options.body, original.options.body);
    again.reply({error}, status);
    await flush();
    assert.match(ui.get("job-guidance").textContent, message);
  }
});

test("saved experiments rerun without upload and deliberate runs have distinct identities", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A", "failed"));
  await flush();
  assert.equal(ui.get("rerun-controls").hidden, false);
  ui.get("rerun-model").value = "baseline-1";
  await ui.get("rerun-model").emit("change");
  void ui.get("rerun").click();
  const first = ui.pending("/api/v1/analyses");
  assert.deepEqual(JSON.parse(first.options.body), {snapshot_id: id(1000), model_version_id: "baseline-1"});
  assert.equal(ui.calls.filter((call) => call.url === "/api/v1/snapshots").length, 0);
  first.reply({analysis_id: id(3000)}, 202);
  await flush();
  ui.pending(`/api/v1/analyses/${id(3000)}`).reply(metadata("new-job", "queued"));
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A", "failed"));
  await flush();
  void ui.get("rerun").click();
  const second = ui.pending("/api/v1/analyses");
  assert.notEqual(first.options.headers["Idempotency-Key"], second.options.headers["Idempotency-Key"]);
});

test("Analyze recovers an unconfirmed request even after visiting another analysis", async () => {
  const ui = await workspace();
  await flush();
  void ui.get("export-file").emit("change", {target: {files: [batchFile("experiment.json")]}});
  await flush();
  ui.pending("/api/v1/validate").reply({step_count: 12, instrument_ids: ["BTC/USD"]});
  await flush();
  void ui.get("classify").click();
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2000)});
  await flush();
  const original = ui.pending("/api/v1/analyses");
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A", "failed"));
  await flush();
  assert.equal(ui.get("classify").disabled, true);
  await ui.get("classify").click();
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/analyses").length, 1);
  original.reply({error: {message: "Response timed out."}}, 504);
  await flush();
  void ui.get("classify").click();
  const recovered = ui.pending("/api/v1/analyses");
  assert.equal(recovered.options.headers["Idempotency-Key"], original.options.headers["Idempotency-Key"]);
  assert.equal(recovered.options.body, original.options.body);
  recovered.reply({analysis_id: id(3000)}, 202);
  await flush();
  ui.pending(`/api/v1/analyses/${id(3000)}`).reply(metadata("new-job", "queued"));
  await flush();
  void ui.get("classify").click();
  const next = ui.pending("/api/v1/analyses");
  assert.notEqual(next.options.headers["Idempotency-Key"], recovered.options.headers["Idempotency-Key"]);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/snapshots").length, 1);
});

test("a rejected analysis shows the reason and lets the user choose another model", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.get("export-file").emit("change", {target: {files: [batchFile("input.json")]}});
  await flush();
  ui.pending("/api/v1/validate").reply({step_count: 12, instrument_ids: ["BTC/USD"]});
  await flush();
  void ui.get("classify").click();
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2000)});
  await flush();
  const rejected = ui.pending("/api/v1/analyses");
  const historyReads = () => ui.calls.filter(call => call.url.startsWith("/api/v1/experiments?")).length;
  const beforeRejection = historyReads();
  rejected.reply({error: {message: "This model is no longer published."}}, 404);
  await flush();
  assert.equal(historyReads(), beforeRejection + 1, "The uploaded experiment is already saved");
  assert.equal(ui.get("job-guidance").textContent, "This model is no longer published.");
  assert.equal(ui.get("retry").hidden, true);
  assert.equal(ui.get("job-detail").textContent, "The experiment was saved. The service rejected the request.");

  ui.get("upload-model").value = "baseline-1";
  await ui.get("upload-model").emit("change");
  void ui.get("classify").click();
  const corrected = ui.pending("/api/v1/analyses");
  assert.equal(JSON.parse(corrected.options.body).model_version_id, "baseline-1");
  assert.notEqual(corrected.options.headers["Idempotency-Key"], rejected.options.headers["Idempotency-Key"]);
});

test("returning from the terminal refreshes the default model shown in Analyses", async () => {
  const ui = await workspace();
  await flush();
  ui.state.activeModelId = "baseline-1";
  await ui.window.emit("focus");
  [...ui.timers.values()].find(callback => callback.delay === 80)();
  await flush();
  assert.ok(ui.get("upload-model").children.some(option =>
    option.value === "active" && option.textContent.includes("baseline-1")));
  const active = ui.get("upload-model").children.find(option => option.value === "active");
  await ui.window.emit("focus");
  [...ui.timers.values()].find(callback => callback.delay === 80)();
  await flush();
  assert.equal(ui.get("upload-model").children.find(option => option.value === "active"), active);
});

test("the server resolves the active model and an ambiguous retry reuses the same request", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A", "failed"));
  await flush();
  ui.get("rerun-model").value = "active";
  void ui.get("rerun").click();
  const submission = ui.pending("/api/v1/analyses");
  assert.equal(JSON.parse(submission.options.body).model_version_id, "active");
  submission.reply({error: {message: "Response unavailable"}}, 503);
  await flush();
  ui.state.activeModelId = "baseline-1";
  await ui.get("refresh-analyses").click();
  void ui.get("retry").click();
  const repeated = ui.pending("/api/v1/analyses");
  assert.equal(repeated.options.body, submission.options.body);
  assert.equal(repeated.options.headers["Idempotency-Key"], submission.options.headers["Idempotency-Key"]);
});

test("a new session can resume its owner's analysis while the old request is unanswered", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("original-job", "failed"));
  await flush();
  void ui.get("rerun").click();
  const first = ui.pending("/api/v1/analyses");

  await ui.get("logout").click();
  ui.get("token").value = "new-test-token";
  await ui.get("login-form").emit("submit", {preventDefault() {}});
  const panel = ui.get("analysis-unconfirmed");
  assert.equal(panel.hidden, false);
  void panel.children[1].children[0].click();
  const retry = ui.calls.filter(call => call.url === "/api/v1/analyses")[1];
  assert.equal(retry.options.body, first.options.body);
  assert.equal(retry.options.headers["Idempotency-Key"], first.options.headers["Idempotency-Key"]);
  first.reply({analysis_id: id(3000)}, 202);
  await flush();
  assert.equal(panel.hidden, true);
  retry.reply({analysis_id: id(3000)}, 202);
  await flush();
  assert.equal(new URL(ui.location.href).searchParams.get("analysis"), id(3000));
});

test("forgetting an unanswered analysis allows a separate run with identical settings", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("original-job", "failed"));
  await flush();
  void ui.get("rerun").click();
  const first = ui.pending("/api/v1/analyses");
  first.reply({}, 202);
  await flush();
  const panel = ui.get("analysis-unconfirmed");
  assert.equal(panel.hidden, false);
  assert.match(panel.children[0].textContent, /Tab storage is unavailable/);
  assert.equal(ui.get("job-guidance").textContent, "The service did not confirm the analysis.");
  assert.equal(ui.get("retry").hidden, false);
  const forget = panel.children[1].children[1];
  ui.window.confirm = () => true;
  await forget.click();
  assert.equal(panel.hidden, true);
  assert.equal(ui.get("analysis-panel").hidden, true);
  assert.equal(new URL(ui.location.href).searchParams.has("analysis"), false);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/analyses").length, 1);
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("original-job", "failed"));
  await flush();
  void ui.get("rerun").click();
  const next = ui.pending("/api/v1/analyses");
  assert.equal(next.options.body, first.options.body);
  assert.notEqual(next.options.headers["Idempotency-Key"], first.options.headers["Idempotency-Key"]);
});

test("an old rerun response cannot replace another selected analysis", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A", "failed"));
  await flush();
  void ui.get("rerun").click();
  const submission = ui.pending("/api/v1/analyses");
  void ui.select(1);
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(metadata("job-B", "running"));
  await flush();
  submission.reply({analysis_id: id(3000)}, 202);
  await flush();
  assert.match(ui.get("analysis-identity").textContent, new RegExp(`^${id(2)}`));
  assert.equal(ui.calls.some((call) => call.url === `/api/v1/analyses/${id(3000)}`), false);
});

test("Back to the history stays there when a pending rerun is accepted", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A", "failed"));
  await flush();
  void ui.get("rerun").click();
  const submission = ui.pending("/api/v1/analyses");
  await ui.window.history.go(-1);
  submission.reply({analysis_id: id(3000)}, 202);
  await flush();
  assert.equal(ui.location.href, "http://localhost/");
  assert.equal(ui.get("analysis-panel").hidden, true);
  assert.equal(ui.calls.some(call => call.url === `/api/v1/analyses/${id(3000)}`), false);

  void ui.window.history.go(1);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A", "failed"));
  await flush();
  assert.equal(new URL(ui.location.href).searchParams.get("analysis"), id(1));
});

test("model paging is bounded and preserves a version selected on another page", async () => {
  const ui = await workspace();
  await flush();
  ui.models.splice(0, ui.models.length, ...Array.from({length: 100}, (_, index) => ({model_version_id: `model-${index}`})));
  ui.models[9].architecture_id = "segment-moe";
  ui.state.activeModelId = null;
  await ui.get("refresh-analyses").click();
  assert.equal(ui.get("upload-model").value, "");
  assert.equal(ui.get("models-next").hidden, false);
  const saved = metadata("old-analysis", "failed");
  saved.job.model.model_version_id = "model-88";
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(saved);
  await flush();
  assert.equal(ui.get("rerun-model").value, "model-88");
  ui.get("upload-model").value = "model-9";
  await ui.get("upload-model").emit("change");
  await ui.get("models-next").click();
  assert.equal(ui.get("upload-model").value, "model-9");
  const pinned = ui.get("upload-model").children.find(item => item.value === "model-9");
  assert.match(pinned.textContent, /Segment MoE/);
  assert.ok(pinned.title.includes("model-9"));
  assert.equal(ui.get("rerun-model").value, "model-88");
  assert.equal(ui.get("upload-model").children.length, 52);
  assert.equal(ui.get("upload-model").children.at(-1).value, "model-99");
  assert.equal(ui.get("models-next").hidden, true);
  assert.ok(ui.calls.some((call) => call.url === "/api/v1/models?published_only=true&limit=51&offset=50"));
  await ui.get("models-previous").click();
  assert.equal(ui.get("rerun-model").value, "model-88");
  ui.state.activeModelId = "model-0";
  ui.models.splice(50);
  await ui.window.emit("focus");
  [...ui.timers.values()].find(callback => callback.delay === 80)();
  await flush();
  assert.equal(ui.get("models-next").hidden, true);
  assert.equal(ui.get("rerun-model").value, "");
  assert.equal(ui.get("rerun").disabled, true);
  assert.equal(ui.get("upload-model").value, "model-9");
});

test("comparisons page only completed matching snapshots and clear when selection changes", async () => {
  const ui = await workspace(30);
  await flush();
  for (const item of ui.items) {
    item.job.state = "succeeded";
    item.result_available = true;
    item.snapshot_id = id(1000);
  }
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A", "succeeded"));
  await flush();
  assert.equal(ui.calls.some(call => call.url.endsWith("/result")), false);
  ui.get("comparison-controls").open = true;
  await ui.get("comparison-controls").emit("toggle");
  assert.equal(ui.get("comparison-target").children.length, 20);
  assert.equal(ui.get("comparison-target").children.some((item) => item.value === id(1)), false);
  await ui.get("comparison-next").click();
  assert.equal(ui.get("comparison-target").children.length, 11);
  ui.get("comparison-target").value = id(21);
  await ui.get("comparison-target").emit("change");
  await ui.get("comparison-refresh").click();
  assert.equal(ui.get("comparison-target").value, id(21));
  assert.equal(ui.get("comparison-target").children.length, 11);
  ui.state.holdHistory = true;
  const refresh = ui.get("comparison-refresh").click();
  const query = `/api/v1/analyses?snapshot_id=${id(1000)}&state=succeeded&limit=21&offset=20`;
  assert.equal(ui.get("compare").disabled, true);
  ui.pending(query).reply({error: {message: "Temporarily unavailable."}}, 503);
  await refresh;
  assert.equal(ui.get("comparison-status").textContent, "Temporarily unavailable.");
  assert.equal(ui.get("comparison-target").disabled, false);
  assert.equal(ui.get("comparison-target").value, id(21));
  assert.equal(ui.get("compare").disabled, false);
  const comparing = ui.get("compare").click();
  ui.pending(`/api/v1/analyses/${id(21)}`).reply(ui.items[20]);
  await comparing;
  assert.equal(ui.get("comparison-preview").src, `/api/v1/analyses/${id(1)}/comparison/preview?other=${id(21)}`);
  assert.equal(ui.get("download-comparison").href, `/api/v1/analyses/${id(1)}/comparison?other=${id(21)}`);
  assert.equal(ui.get("report-preview").hidden, true);
  void ui.select(1);
  assert.equal(ui.get("comparison-preview").src, undefined);
  assert.equal(ui.get("comparison-actions").hidden, true);
});

test("a pair of completed analyses takes one click to compare and survives Back and Forward", async () => {
  const ui = await workspace(2);
  await flush();
  for (const item of ui.items) {
    item.job.state = "succeeded";
    item.result_available = true;
    item.snapshot_id = id(1000);
  }
  void ui.select(0);
  const first = {...metadata("first-job", "succeeded"), analysis_id: id(1), instrument_ids: ["BTC/USD"], step_count: 12};
  const second = {...first, analysis_id: id(2)};
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(first);
  await flush();
  const reportUrl = ui.location.href;
  ui.get("comparison-controls").open = true;
  await ui.get("comparison-controls").emit("toggle");
  assert.equal(ui.get("comparison-target").value, id(2));
  assert.equal(ui.get("compare").disabled, false);
  const comparing = ui.get("compare").click();
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(second);
  await comparing;
  const comparisonUrl = ui.location.href;
  assert.notEqual(comparisonUrl, reportUrl);
  assert.equal(ui.get("comparison-preview").hidden, false);

  await ui.window.history.go(-1);
  assert.equal(ui.location.href, reportUrl);
  assert.equal(ui.get("report-preview").hidden, false);
  assert.equal(ui.get("comparison-preview").hidden, true);
  const forward = ui.window.history.go(1);
  await flush();
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(second);
  await forward;
  assert.equal(ui.location.href, comparisonUrl);
  assert.equal(ui.get("comparison-preview").src, `/api/v1/analyses/${id(1)}/comparison/preview?other=${id(2)}`);
  assert.equal(ui.get("report-preview").hidden, true);
  await ui.get("close-comparison").click();
  assert.equal(ui.location.href, reportUrl);
  const returning = ui.window.history.go(-1);
  await flush();
  const stale = ui.pending(`/api/v1/analyses/${id(2)}`);
  await ui.window.history.go(1);
  stale.reply(second);
  await returning;
  assert.equal(ui.get("comparison-preview").hidden, true);
  assert.equal(ui.get("report-preview").hidden, false);
});

test("deletion keeps an unrelated comparison and removes a deleted target from its URL", async () => {
  const ui = await workspace(3);
  await flush();
  for (const item of ui.items.slice(0, 2)) {
    item.job.state = "succeeded";
    item.result_available = true;
    item.snapshot_id = id(1000);
  }
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply({...metadata("first", "succeeded"), analysis_id: id(1),
    instrument_ids: ["BTC/USD"], step_count: 12});
  await flush();
  const reportUrl = ui.location.href;
  ui.get("comparison-controls").open = true;
  await ui.get("comparison-controls").emit("toggle");
  const comparing = ui.get("compare").click();
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(ui.items[1]);
  await comparing;
  const comparisonUrl = ui.location.href;

  const experiment = deletionPlan("experiment", id(1002));
  void byClass(ui.get("history-list").children[2], "experiment-delete").click();
  ui.pending(`/api/v1/experiments/${id(1002)}/deletion-preview`).reply(experiment);
  await flush();
  void ui.get("deletion-confirm").click();
  ui.items.pop();
  ui.pending(`/api/v1/deletions/${experiment.plan_id}`).reply(deletionReceipt(experiment));
  await flush();
  assert.equal(ui.location.href, comparisonUrl);
  assert.equal(ui.get("comparison-preview").hidden, false);

  // The other analysis was deleted in another tab. The receipt confirms its removal here.
  const other = deletionPlan("analysis", id(2));
  ui.items.pop();
  ui.state.holdDeletions = true;
  await ui.get("refresh-analyses").click();
  ui.pending("/api/v1/deletions?limit=21&offset=0").reply({items: [deletionReceipt(other, "pending")]});
  await flush();
  void ui.get("pending-deletion-list").children[0].children[0].click();
  ui.pending(`/api/v1/deletions/${other.plan_id}`).reply(deletionReceipt(other));
  await flush();
  assert.equal(ui.location.href, reportUrl);
  assert.equal(ui.get("comparison-preview").hidden, true);
  assert.equal(ui.get("report-preview").hidden, false);
  assert.equal(ui.get("compare").disabled, true);
  await ui.window.history.go(-1);
  assert.equal(ui.location.href, reportUrl);
});

test("a comparison link to a different experiment keeps the original report visible", async () => {
  const ui = await workspace(1, {href: `http://localhost/?analysis=${id(1)}&compare=${id(2)}`});
  await flush();
  const first = {...metadata("first-job", "succeeded"), analysis_id: id(1), instrument_ids: ["BTC/USD"], step_count: 12};
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(first);
  await flush();
  ui.pending(`/api/v1/analyses/${id(2)}`).reply({...first, analysis_id: id(2), snapshot_id: id(2000)});
  await flush();
  assert.equal(ui.get("report-preview").hidden, false);
  assert.equal(ui.get("comparison-preview").hidden, true);
  assert.match(ui.get("notice").textContent, /completed analysis of this experiment/);
  assert.equal(new URL(ui.location.href).searchParams.has("compare"), false);
});

test("late comparison lists cannot expose candidates for an earlier selection", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("job-A", "succeeded"));
  await flush();
  assert.equal(ui.calls.some(call => call.url.endsWith("/result")), false);
  ui.state.holdHistory = true;
  ui.get("comparison-controls").open = true;
  void ui.get("comparison-controls").emit("toggle");
  const stale = ui.pending(`/api/v1/analyses?snapshot_id=${id(1000)}&state=succeeded&limit=21&offset=0`);
  void ui.select(1);
  stale.reply({items: [{...ui.items[0], snapshot_id: id(1000), result_available: true, job: {...ui.items[0].job, state: "succeeded"}}]});
  await flush();
  assert.equal(ui.get("comparison-target").children.length, 0);
  assert.equal(ui.get("compare").disabled, true);
});

function queuedMetadata() {
  const value = metadata("queued-job", "queued");
  value.job.stage = "queued";
  value.job.created_at = "2026-01-01T00:00:00Z";
  value.job.updated_at = "2026-01-01T00:00:10Z";
  return value;
}

function byClass(node, className) {
  if ((node.className || "").split(" ").includes(className)) return node;
  for (const child of node.children) {
    const match = byClass(child, className);
    if (match) return match;
  }
  return null;
}

async function groupedWorkspace() {
  const ui = await workspace(55);
  await flush();
  for (const item of ui.items.slice(0, 30)) {
    item.snapshot_id = id(1000);
    item.job.state = "succeeded";
    item.result_available = true;
  }
  await ui.get("refresh-analyses").click();
  return ui;
}

test("history pages experiments before expanding a bounded list of their analyses", async () => {
  const ui = await groupedWorkspace();
  assert.equal(ui.rows().length, 20);
  assert.equal(ui.rows()[0], id(1));
  assert.equal(ui.rows()[1], id(31));
  const card = ui.get("history-list").children[0];
  assert.match(byClass(card, "experiment-expand").textContent, /30 analyses/);
  await byClass(card, "experiment-expand").click();
  const runs = byClass(card, "experiment-runs");
  const list = byClass(card, "experiment-run-list");
  assert.equal(list.children.length, 20);
  await byClass(runs, "experiment-run-pages").children[1].click();
  assert.equal(list.children.length, 10);
  assert.equal(list.children[0].children[1].dataset.analysisId, id(21));
  assert.equal(byClass(runs, "experiment-run-pages").children[1].hidden, true);
  await byClass(runs, "experiment-run-pages").children[2].click();
  assert.equal(list.children[0].children[1].dataset.analysisId, id(21));
  assert.ok(ui.calls.some((call) => call.url === `/api/v1/analyses?snapshot_id=${id(1000)}&limit=21&offset=20`));
  await ui.get("history-next").click();
  assert.equal(ui.rows().length, 6);
  assert.equal(ui.get("history-range").textContent, "21–26");
});

test("inconsistent experiment metadata cannot redirect a history link", async () => {
  const ui = await workspace(2);
  await flush();
  const [first, second] = ui.groups();
  ui.state.holdHistory = true;
  for (const invalid of [{latest_analysis: second.latest_analysis}, {display_name: {}}, {run_id: null}]) {
    const refresh = ui.get("refresh-analyses").click();
    ui.pending("/api/v1/experiments?limit=21&offset=0").reply({items: [{...first, ...invalid}, second]});
    await refresh;
    assert.deepEqual(ui.rows(), [id(1), id(2)]);
    assert.match(ui.get("history-error").textContent, /inconsistent/);
  }
});

test("invalid analysis pages preserve selections, while withdrawn access clears them", async () => {
  const ui = await groupedWorkspace();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-expand").click();
  const list = byClass(card, "experiment-run-list");
  const compare = byClass(card, "experiment-compare");
  const status = byClass(card, "experiment-runs").children[3];
  const reload = byClass(card, "experiment-run-pages").children[2];
  for (const row of list.children.slice(0, 2)) {
    row.children[0].checked = true;
    await row.children[0].emit("change");
  }
  const latest = list.children[0];
  ui.state.holdHistory = true;
  async function refresh(data, responseStatus = 200) {
    const loading = reload.click();
    ui.pending(`/api/v1/analyses?snapshot_id=${id(1000)}&limit=21&offset=0`).reply(data, responseStatus);
    await loading;
  }
  for (const page of [
    {items: [ui.items[0], ui.items[0]]},
    {items: ui.items.slice(20, 30), offset: 20},
    {items: ui.items.slice(0, 22)},
    {items: [{...ui.items[0], job: null}]},
    {items: [{...ui.items[0], job: {state: "succeeded", resource_id: id(2)}}]},
    {items: [{...ui.items[0], job: {state: "succeeded", kind: "training"}}]},
  ]) {
    await refresh(page);
    assert.match(status.textContent, /inconsistent/);
    assert.equal(list.children[0], latest);
    assert.equal(compare.disabled, false);
  }
  for (const denied of [403, 404]) {
    await refresh({error: {message: "No access."}}, denied);
    assert.equal(status.textContent, "No access.");
    assert.equal(list.children.length, 0);
    assert.equal(compare.disabled, true);
    assert.equal(byClass(card, "experiment-clear-selection").disabled, true);
    assert.equal(byClass(card, "comparison-selection").textContent, "");
    await refresh({items: ui.items.slice(0, 21)});
    assert.equal(list.children.length, 20);
    assert.equal(list.children[0].children[0].checked, false);
  }
});

test("two completed runs from different pages of one experiment can be compared", async () => {
  const ui = await groupedWorkspace();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-expand").click();
  const list = byClass(card, "experiment-run-list");
  list.children[0].children[0].checked = true;
  await list.children[0].children[0].emit("change");
  const runs = byClass(card, "experiment-runs");
  await byClass(runs, "experiment-run-pages").children[1].click();
  list.children[0].children[0].checked = true;
  await list.children[0].children[0].emit("change");
  assert.equal(list.children[1].children[0].disabled, true);
  assert.match(byClass(card, "comparison-selection").textContent, /#00000001.*#00000021/);
  const compare = byClass(card, "experiment-compare");
  assert.equal(compare.disabled, false);
  void compare.click();
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("first-job", "succeeded"));
  await flush();
  assert.equal(ui.calls.some(call => call.url.endsWith("/result")), false);
  ui.pending(`/api/v1/analyses/${id(21)}`).reply(ui.items[20]);
  await flush();
  assert.equal(ui.get("comparison-preview").src, `/api/v1/analyses/${id(1)}/comparison/preview?other=${id(21)}`);
  assert.equal(ui.get("comparison-actions").hidden, false);
});

test("refreshing history updates the expanded analysis page and its comparison choices", async () => {
  const ui = await groupedWorkspace();
  const card = ui.get("history-list").children[0];
  const runs = byClass(card, "experiment-run-list");
  ui.items[20].job.state = "running";
  ui.items[20].result_available = false;
  await byClass(card, "experiment-expand").click();
  runs.children[0].children[0].checked = true;
  await runs.children[0].children[0].emit("change");
  await byClass(card, "experiment-run-pages").children[1].click();
  assert.equal(runs.children[0].children[0].disabled, true);
  ui.items[20].job.state = "succeeded";
  ui.items[20].result_available = true;

  await ui.get("refresh-analyses").click();
  await flush();
  const [checkbox, entry] = runs.children[0].children;
  assert.equal(entry.dataset.analysisId, id(21));
  assert.equal(entry.children.at(-1).textContent, "Complete");
  assert.equal(checkbox.disabled, false);
  checkbox.checked = true;
  await checkbox.emit("change");
  assert.equal(byClass(card, "experiment-compare").disabled, false);
  const clear = byClass(card, "experiment-clear-selection");
  assert.equal(clear.disabled, false);
  await clear.click();
  assert.equal(checkbox.checked, false);
  await byClass(card, "experiment-run-pages").children[0].click();
  assert.equal(runs.children[0].children[0].checked, false);
  assert.equal(clear.hidden, false);
  assert.equal(clear.disabled, true);
  assert.equal(byClass(card, "comparison-selection").hidden, true);
});

test("refresh releases comparison selections deleted in another session", async () => {
  const ui = await workspace(3);
  await flush();
  for (const item of ui.items) {
    item.snapshot_id = id(1000);
    item.job.state = "succeeded";
    item.result_available = true;
  }
  await ui.get("refresh-analyses").click();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-expand").click();
  const list = byClass(card, "experiment-run-list");
  for (const row of list.children.slice(0, 2)) {
    row.children[0].checked = true;
    await row.children[0].emit("change");
  }
  assert.equal(list.children[2].children[0].disabled, true);
  ui.items.splice(0, 2);
  await ui.get("refresh-analyses").click();
  assert.equal(list.children.length, 1);
  assert.equal(list.children[0].children[0].disabled, false);
  assert.equal(byClass(card, "experiment-compare").disabled, true);
  assert.equal(byClass(card, "experiment-clear-selection").disabled, true);
  assert.equal(byClass(card, "comparison-selection").textContent, "");
});

test("group comparison cannot replace an analysis selected while its first result loads", async () => {
  const ui = await groupedWorkspace();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-expand").click();
  const list = byClass(card, "experiment-run-list");
  for (const row of list.children.slice(0, 2)) {
    row.children[0].checked = true;
    await row.children[0].emit("change");
  }
  void byClass(card, "experiment-compare").click();
  const stale = ui.pending(`/api/v1/analyses/${id(1)}`);
  void ui.select(1);
  ui.pending(`/api/v1/analyses/${id(31)}`).reply(metadata("new-job", "running"));
  await flush();
  stale.reply(metadata("first-job", "succeeded"));
  await flush();
  assert.equal(ui.get("comparison-preview").src, undefined);
  assert.match(ui.get("analysis-identity").textContent, new RegExp(`^${id(31)}`));
});

test("unfinished runs cannot be selected and child lists retain the current filters", async () => {
  const ui = await workspace(2);
  await flush();
  ui.state.names.set(id(1000), {display_name: "Morning market", revision: 1});
  ui.get("history-search").value = "Morning";
  ui.get("history-state").value = "active";
  await ui.get("history-filters").emit("submit", {preventDefault() {}});
  const card = ui.get("history-list").children[0];
  assert.equal(card.children[0].children[0].textContent, "Morning market");
  await byClass(card, "experiment-expand").click();
  assert.ok(ui.calls.some((call) => call.url === `/api/v1/analyses?snapshot_id=${id(1000)}&limit=21&offset=0&q=Morning&state=active`));
  assert.equal(byClass(card, "experiment-run-list").children[0].children[0].disabled, true);
  assert.equal(byClass(card, "experiment-compare").disabled, true);
});

test("late child pages cannot populate a different experiment page", async () => {
  const ui = await groupedWorkspace();
  const card = ui.get("history-list").children[0];
  ui.state.holdHistory = true;
  void byClass(card, "experiment-expand").click();
  const stale = ui.pending(`/api/v1/analyses?snapshot_id=${id(1000)}&limit=21&offset=0`);
  void ui.get("history-next").click();
  ui.pending("/api/v1/experiments?limit=21&offset=20").reply({items: ui.groups().slice(20)});
  await flush();
  stale.reply({items: ui.items.slice(0, 21)});
  await flush();
  assert.equal(byClass(card, "experiment-run-list").children.length, 0);
  assert.equal(ui.rows()[0], id(50));
});

test("experiment actions distinguish a confirmed rename even if the list refresh fails", async () => {
  const ui = await workspace(2);
  await flush();
  const [first, second] = ui.get("history-list").children;
  ui.state.names.set(id(1000), {display_name: "Morning  market", revision: 1});
  await ui.get("refresh-analyses").click();
  await byClass(second, "experiment-rename").click();
  const editor = byClass(second, "experiment-name");
  editor.children[0].children[0].value = "Morning market";
  ui.state.holdHistory = true;
  void editor.emit("submit", {preventDefault() {}});
  ui.pending(`/api/v1/experiments/${id(1001)}/name`).reply({
    snapshot_id: id(1001), display_name: "Morning market", revision: 1,
  });
  await flush();
  ui.pending("/api/v1/experiments?limit=21&offset=0").reply({}, 503);
  await flush();
  for (const [card, run] of [[first, "run-1"], [second, "run-2"]]) {
    assert.equal(byClass(card, "history-run").textContent, "Run " + run);
    for (const control of ["open", "expand", "rename", "delete"]) {
      const label = byClass(card, "experiment-" + control).getAttribute("aria-label");
      assert.ok(label.endsWith(" · Run " + run));
    }
  }
  ui.state.holdHistory = false;
  await ui.get("refresh-analyses").click();
  assert.equal(byClass(second, "history-run").textContent, "Run run-2");
});

test("renames freeze the submitted name and revision and can clear a custom name", async () => {
  const ui = await workspace(1);
  await flush();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-rename").click();
  const editor = byClass(card, "experiment-name");
  const input = editor.children[0].children[0];
  input.value = "  Morning market  ";
  void editor.emit("submit", {preventDefault() {}});
  const request = ui.pending(`/api/v1/experiments/${id(1000)}/name`);
  assert.deepEqual(JSON.parse(request.options.body), {display_name: "Morning market", expected_revision: 0});
  assert.equal(request.options.headers["X-CSRF-Token"], "test-csrf");
  assert.equal(input.disabled, true);
  input.value = "Changed after submit";
  ui.state.names.set(id(1000), {display_name: "Morning market", revision: 1});
  request.reply({snapshot_id: id(1000), display_name: "Morning market", revision: 1});
  await flush();
  assert.equal(card.children[0].children[0].textContent, "Morning market");
  assert.equal(editor.hidden, true);
  await byClass(card, "experiment-rename").click();
  input.value = "  ";
  void editor.emit("submit", {preventDefault() {}});
  assert.deepEqual(JSON.parse(ui.pending(`/api/v1/experiments/${id(1000)}/name`).options.body),
    {display_name: null, expected_revision: 1});
});

test("rename conflicts refresh the server name and preserve the draft for explicit resubmission", async () => {
  const ui = await workspace(1);
  await flush();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-rename").click();
  const editor = byClass(card, "experiment-name");
  const input = editor.children[0].children[0];
  input.value = "My name";
  void editor.emit("submit", {preventDefault() {}});
  ui.state.names.set(id(1000), {display_name: "Other editor's name", revision: 1});
  ui.pending(`/api/v1/experiments/${id(1000)}/name`).reply({error: {message: "Conflict"}}, 409);
  await flush();
  assert.equal(card.children[0].children[0].textContent, "Other editor's name");
  assert.equal(input.value, "My name");
  assert.equal(editor.hidden, false);
  assert.match(editor.children[2].textContent, /changed elsewhere/);
  assert.equal(ui.calls.filter((call) => call.options.method === "PATCH").length, 1);
  void editor.emit("submit", {preventDefault() {}});
  assert.deepEqual(JSON.parse(ui.pending(`/api/v1/experiments/${id(1000)}/name`).options.body),
    {display_name: "My name", expected_revision: 1});
});

test("a rename already applied in another tab completes without a second write", async () => {
  const ui = await workspace(1);
  await flush();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-rename").click();
  const editor = byClass(card, "experiment-name");
  editor.children[0].children[0].value = "Opening";
  void editor.emit("submit", {preventDefault() {}});
  ui.state.names.set(id(1000), {display_name: "Opening", revision: 1});
  ui.pending(`/api/v1/experiments/${id(1000)}/name`).reply({error: {message: "Conflict"}}, 409);
  await flush();
  assert.equal(card.children[0].children[0].textContent, "Opening");
  assert.equal(editor.hidden, true);
  assert.equal(ui.calls.filter(call => call.options.method === "PATCH").length, 1);
});

test("saving the original experiment name accepts the unchanged database revision", async () => {
  const ui = await workspace(1);
  await flush();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-rename").click();
  const form = byClass(card, "experiment-name");
  void form.emit("submit", {preventDefault() {}});
  ui.pending(`/api/v1/experiments/${id(1000)}/name`).reply({
    snapshot_id: id(1000), display_name: null, revision: 0,
  });
  await flush();
  assert.equal(form.hidden, true);
});

test("a late rename cannot alter another session's experiment cards", async () => {
  const ui = await workspace(1);
  await flush();
  const old = ui.get("history-list").children[0];
  await byClass(old, "experiment-rename").click();
  const editor = byClass(old, "experiment-name");
  editor.children[0].children[0].value = "Old session name";
  void editor.emit("submit", {preventDefault() {}});
  const stale = ui.pending(`/api/v1/experiments/${id(1000)}/name`);
  await ui.get("logout").click();
  ui.get("token").value = "test-token";
  await ui.get("login-form").emit("submit", {preventDefault() {}});
  stale.reply({snapshot_id: id(1000), display_name: "Old session name", revision: 1});
  await flush();
  assert.equal(ui.get("history-list").children[0].children[0].children[0].textContent, "BTC/USD");
});

test("experiment name length counts normalized Unicode characters", async () => {
  const ui = await workspace(1);
  await flush();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-rename").click();
  const editor = byClass(card, "experiment-name");
  const input = editor.children[0].children[0];
  input.value = "🪙".repeat(121);
  await editor.emit("submit", {preventDefault() {}});
  assert.equal(ui.calls.filter((call) => call.options.method === "PATCH").length, 0);
  assert.match(editor.children[2].textContent, /120 characters/);
  input.value = "🪙".repeat(119) + "e\u0301";
  void editor.emit("submit", {preventDefault() {}});
  assert.equal(JSON.parse(ui.pending(`/api/v1/experiments/${id(1000)}/name`).options.body).display_name,
    "🪙".repeat(119) + "é");
  assert.equal(input.dir, "auto");
  assert.equal(card.children[0].children[0].dir, "auto");
});

test("queued analyses show worker availability and elapsed wait with bounded checks", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(queuedMetadata());
  await flush();
  assert.match(ui.get("job-detail").textContent, /Waiting to start · 20s/);
  ui.pending("/api/v1/service-status").reply({state: "busy", message: "Workers are processing other tasks."});
  await flush();
  assert.match(ui.get("job-detail").textContent, /Workers are processing other tasks/);
  ui.state.now += 1500;
  void ui.timers.values().next().value();
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(queuedMetadata());
  await flush();
  assert.equal(ui.calls.filter((call) => call.url === "/api/v1/service-status").length, 1);
  ui.state.now += 15000;
  void ui.timers.values().next().value();
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(queuedMetadata());
  await flush();
  assert.equal(ui.calls.filter((call) => call.url === "/api/v1/service-status").length, 2);
  ui.pending("/api/v1/service-status").reply({state: "unavailable", message: "No worker has a recent heartbeat."});
  await flush();
  assert.match(ui.get("job-detail").textContent, /36s.*No worker has a recent heartbeat/);
});

test("short queues skip worker diagnostics and long queues stagger reads until work starts", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  const path = `/api/v1/analyses/${id(1)}`;
  const waiting = queuedMetadata();
  waiting.job.updated_at = new Date(ui.state.now).toISOString();
  for (const [elapsed, base] of [[0, 1500], [2000, 1500], [4000, 5000]]) {
    ui.state.now += elapsed;
    ui.pending(path).reply(waiting);
    await flush();
    const [timer] = ui.timers.values();
    assert.ok(timer.delay >= base && timer.delay < base * 1.2);
    assert.equal(ui.calls.filter(call => call.url === "/api/v1/service-status").length, base === 5000 ? 1 : 0);
    void timer();
  }
  ui.pending(path).reply(metadata("queued-job", "running"));
  await flush();
  assert.equal(ui.timers.values().next().value.delay, 1500);
});

test("diagnostic failure does not interrupt polling or loading a completed result", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(queuedMetadata());
  await flush();
  ui.pending("/api/v1/service-status").reply({error: {message: "Internal diagnostic failure"}}, 503);
  await flush();
  assert.match(ui.get("job-detail").textContent, /Worker availability could not be checked/);
  assert.equal(ui.get("notice").hidden, true);
  assert.equal(ui.get("retry").hidden, true);
  void ui.timers.values().next().value();
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("queued-job", "succeeded"));
  await flush();
  assert.equal(ui.calls.some(call => call.url.endsWith("/result")), false);
  assert.equal(ui.get("job-detail").textContent, "");
  assert.equal(ui.get("result").hidden, false);
  assert.equal(ui.get("report-preview").hidden, false);
});

test("queued analyses describe pending retries and worker recovery", async () => {
  const ui = await workspace();
  await flush();
  for (const [stage, waiting] of [
    ["retry_pending", "Waiting to retry"],
    ["recovery_pending", "Waiting to restart after a worker interruption"],
  ]) {
    void ui.select(0);
    const value = queuedMetadata();
    value.job.stage = stage;
    ui.pending(`/api/v1/analyses/${id(1)}`).reply(value);
    await flush();
    assert.ok(ui.get("job-detail").textContent.startsWith(`${waiting} · 20s.`));
  }
});

test("an outstanding diagnostic cannot overwrite a running analysis or a new selection", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(queuedMetadata());
  await flush();
  const status = ui.pending("/api/v1/service-status");
  void ui.timers.values().next().value();
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("queued-job", "running"));
  await flush();
  assert.equal(ui.get("job-detail").textContent, "Analyzing prices.");
  void ui.select(1);
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(metadata("other-job", "running"));
  await flush();
  status.reply({state: "unavailable", message: "No worker has a recent heartbeat."});
  await flush();
  assert.equal(ui.get("job-detail").textContent, "Analyzing prices.");
  assert.match(ui.get("analysis-identity").textContent, new RegExp(`^${id(2)}`));
});

test("an earlier session's diagnostics cannot overwrite a new session", async () => {
  const ui = await workspace();
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(queuedMetadata());
  await flush();
  const stale = ui.pending("/api/v1/service-status");
  await ui.get("logout").click();
  ui.get("token").value = "test-token";
  await ui.get("login-form").emit("submit", {preventDefault() {}});
  void ui.select(1);
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(queuedMetadata());
  await flush();
  stale.reply({state: "unavailable", message: "Old session status"});
  await flush();
  assert.equal(ui.calls.filter((call) => call.url === "/api/v1/service-status").length, 2);
  assert.doesNotMatch(ui.get("job-detail").textContent, /Old session status/);
  assert.match(ui.get("job-detail").textContent, /Checking worker availability/);
});

function reportScript(name) {
  const plots = name === "analysis-report.js" ? ["preview-plots.js"] : [];
  return ["report-theme.js", "plot-colors.js", "instrument-timeline.js", "report-time.js", "trend-pauses.js", ...plots, name]
    .map((script) => fs.readFileSync(path.join(root, "src/regimex/templates", script), "utf8"))
    .join("\n");
}

function reportEnvironment(get) {
  const window = new Element();
  window.parent = window;
  return {
    document: {documentElement: new Element(), getElementById: get,
      createElement: () => new Element(), createTextNode: (text) => text},
    matchMedia: () => ({matches: false, addEventListener() {}}),
    window,
  };
}

test("offline chart rendering removes the PNG export control", async () => {
  const elements = new Map();
  const get = (name) => {
    if (!elements.has(name)) elements.set(name, new Element());
    return elements.get(name);
  };
  const observations = {
    last_price: [100], best_bid: [99], best_ask: [101],
    trade_count: [1], buy_order_count: [1], sell_order_count: [1],
    trade_volume: [1], buy_order_volume: [1], sell_order_volume: [1],
  };
  get("report-data").textContent = JSON.stringify({
    kind: "reference", experiment_hash: "a".repeat(64), analysis_config: {},
    samples: [{experiment_id: "one", instrument_id: "BTC/USD", base_asset: "BTC", quote_asset: "USD",
      steps: [0], intervals: [], observations, availability: {price_state: ["observed"]},
      source: {source_id: "fixture", source_version: "1",
        snapshot_id: "one", run_id: "one"}, time_grid: {origin: 0, bin_width: 1, completed_horizon: 1, unit: "step"}}],
  });
  get("experiment").value = "one";
  get("experiment").options = get("experiment").children;
  get("sample").value = "0";
  const configurations = [];
  vm.runInNewContext(reportScript("direction-report.js"), {
    ...reportEnvironment(get),
    ResizeObserver: class { observe() {} },
    Plotly: {react: async (_node, _traces, _layout, config) => configurations.push(config)},
    history: {replaceState() {}}, location: {hash: ""}, URLSearchParams,
  });
  await flush();
  assert.equal(configurations.length, 1);
  assert.ok(Array.from(configurations[0].modeBarButtonsToRemove).includes("toImage"));
  assert.equal(configurations[0].toImageButtonOptions, undefined);
});

async function drawAnalysisReport(timeGrid, lastBinFraction = 1, pauses = []) {
  const elements = new Map();
  const get = (name) => {
    if (!elements.has(name)) {
      const node = new Element();
      node.on = (event, handler) => node.addEventListener(event, handler);
      node.removeAllListeners = (event) => node.listeners.delete(event);
      elements.set(name, node);
    }
    return elements.get(name);
  };
  get("instrument").value = "BTC/USD";
  get("instrument").selectedIndex = 0;
  get("intervals").rows = [];
  get("quotes").checked = true;
  get("analysis-data").textContent = JSON.stringify({
    export: {
      instruments: [{instrument_id: "BTC/USD", base_asset: "BTC", quote_asset: "USD"}],
      time_grid: {...timeGrid, step_count: 4, unit: "model-second"},
    },
    result: {class_names: ["sideways", "growth", "decline"]},
    report: {trend_pauses: [pauses]},
    last_bin_fraction: lastBinFraction,
    observation_fields: ["step", "last_price", "trade_count", "trade_volume", "buy_order_count",
      "buy_order_volume", "sell_order_count", "sell_order_volume", "best_bid", "best_ask"],
    observations: [
      [0, 0, 100, 1, 1, 0, 0, 1, 1, null, 101], [0, 1, 101, 1, 1, 0, 0, 1, 1, 100, 102],
      [0, 2, 102, 1, 1, 0, 0, 1, 1, 101, 103], [0, 3, 103, 1, 1, 0, 0, 1, 1, 102, 104],
    ],
    sequences: [{instrument_id: "BTC/USD", intervals: [{start: 0, stop: 4, direction: "growth"}],
      probabilities: Array.from({length: 4}, () => [.1, .8, .1])}],
  });
  const plots = [];
  const updates = [];
  vm.runInNewContext(reportScript("analysis-report.js"), {
    ...reportEnvironment(get),
    Plotly: {
      react: async (node, traces, layout) => {
        node.data = traces;
        node.layout = layout;
        plots.push(node);
      },
      update: async (node, data, layout, indices) => {
        updates.push({node, indices: Array.from(indices)});
        indices.forEach((index, i) => {
          for (const [field, values] of Object.entries(data)) {
            if (values[i] === null) delete node.data[index][field];
            else node.data[index][field] = values[i];
          }
        });
        Object.assign(node.layout, layout);
      },
      relayout: async (node, change) => {
        node.layout.xaxis.range = change["xaxis.range"];
        await node.emit("plotly_relayout", change);
      },
    },
  });
  await flush();
  return {get, plots, updates};
}

test("price pause bands follow the original grid and affect only the price chart", async () => {
  const {get, plots, updates} = await drawAnalysisReport(
    {origin: 100, completed_horizon: 108, bin_width: 2}, 1,
    [{start: 1, stop: 3, direction: "growth", price_change_percent: -0.0123456}],
  );
  const price = get("price");
  assert.equal(price.layout.shapes.length, 0);
  assert.equal(get("pause-details").hidden, true);
  assert.equal(get("pause-empty").hidden, true);
  plots.length = 0;
  const toggle = get("trend-pauses");
  toggle.checked = true;
  await toggle.emit("change");
  assert.equal(plots.length, 0);
  assert.equal(updates.length, 1);
  assert.equal(updates[0].node, price);
  assert.deepEqual(updates[0].indices, [0]);
  assert.match(price.data[0].hovertemplate, /%\{text\}/);
  const [shape] = price.layout.shapes;
  assert.deepEqual([shape.x0, shape.x1], [102, 106]);
  const notes = Array.from(price.data[0].text);
  assert.deepEqual(notes, ["", "<br>Pause in growth · 2 steps · price change -0.0123%", notes[1], ""]);
  assert.equal(get("pause-details").hidden, false);
  const [button] = get("pause-list").children[0].children;
  await button.click();
  await flush();
  assert.deepEqual(Array.from(get("timeline").layout.xaxis.range), [102, 106]);
  toggle.checked = false;
  await toggle.emit("change");
  assert.equal(plots.length, 0);
  assert.equal(updates.length, 2);
  assert.equal(updates[1].node, price);
  assert.deepEqual(updates[1].indices, [0]);
  assert.doesNotMatch(price.data[0].hovertemplate, /%\{text\}/);
  assert.deepEqual(Array.from(price.layout.xaxis.range), [102, 106]);
  assert.equal(price.data[0].text, undefined);
  assert.equal(price.layout.shapes.length, 0);
  assert.equal(get("pause-list").children.length, 0);
});

test("analysis report places observations at decimal bin centers", async () => {
  const {get} = await drawAnalysisReport({origin: 0.1, completed_horizon: 0.45, bin_width: 0.1}, 0.5);
  assert.deepEqual(Array.from(get("price").data[0].x), [0.15, 0.25, 0.35, 0.425]);
});

test("a tiny partial bin near zero keeps its representable absolute time", async () => {
  const {get} = await drawAnalysisReport({
    origin: -0.9, completed_horizon: 1e-20, bin_width: 0.3,
  }, 1e-20 / 0.3);
  assert.deepEqual(Array.from(get("price").data[0].x), [-0.75, -0.45, -0.15, 5e-21]);
});

test("analysis report keeps sample times finite for large origins and offsets", async () => {
  for (const [grid, expected, lastBinFraction] of [
    [{origin: 1e304, completed_horizon: 1.4e304, bin_width: 1e303},
      [1.05e304, 1.15e304, 1.25e304, 1.35e304]],
    [{origin: 1e308, completed_horizon: 1.4e308, bin_width: 1e307},
      [0.5, 1.5, 2.5, 3.5]],
    [{origin: -1.5e308, completed_horizon: 1.25e308, bin_width: 7e307},
      [0.5, 1.5, 2.5, 3 + (65 / 70) / 2], 65 / 70],
  ]) {
    const {get} = await drawAnalysisReport(grid, lastBinFraction);
    const times = get("price").data[0].x;
    assert.equal(times.length, expected.length);
    times.forEach((time, step) => {
      assert.ok(Number.isFinite(time));
      assert.ok(Math.abs(time / expected[step] - 1) <= 4 * Number.EPSILON);
    });
  }
});

test("analysis report shows each bin when even the relative terminal width underflows", async () => {
  const {get} = await drawAnalysisReport({
    origin: -3e90, completed_horizon: Number.MIN_VALUE, bin_width: 1e90,
  }, 0);
  assert.equal(get("price").layout.xaxis.title.text, "Bin index");
  assert.deepEqual(Array.from(get("price").data[0].x), [0.5, 1.5, 2.5, 3.5]);
});

test("analysis report reset restores the full extent after repeated linked drag zooms", async () => {
  const {get, plots} = await drawAnalysisReport({origin: 100, completed_horizon: 116, bin_width: 4});
  assert.equal(plots.length, 6);
  for (const [name, zoom] of [["price", [104, 112]], ["probability", [106, 110]]]) {
    const node = get(name);
    // Plotly drag handling mutates the supplied axis range before emitting the event.
    node.layout.xaxis.range[0] = zoom[0];
    node.layout.xaxis.range[1] = zoom[1];
    await node.emit("plotly_relayout", {"xaxis.range[0]": zoom[0], "xaxis.range[1]": zoom[1]});
    await flush();
    for (const plot of plots) assert.deepEqual(Array.from(plot.layout.xaxis.range), zoom);
    await get("reset").click();
    await flush();
    for (const plot of plots) assert.deepEqual(Array.from(plot.layout.xaxis.range), [100, 116]);
  }
});

const batchFile = (name, content = '{"schema_version":"2.1"}') =>
  Object.assign(new Blob([content]), {name});

async function startBatch(ui, files) {
  await ui.get("export-file").emit("change", {target: {files}});
  assert.equal(ui.get("classify").textContent, `Analyze ${files.length} files`);
  void ui.get("classify").click();
  await flush();
}

function batchStatus(number, state = "running", snapshot = 2000 + number, model = "tcn-1") {
  const value = metadata(id(number), state);
  value.snapshot_id = id(snapshot);
  value.job.model.model_version_id = model;
  return value;
}

async function acceptBatchFile(ui, number) {
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2000 + number)});
  await flush();
  const call = ui.pending("/api/v1/analyses");
  call.reply({analysis_id: id(number), job: {model: {model_version_id: "tcn-1"}}});
  await flush();
  return call;
}

test("unknown batch statuses keep their slots and allow a read-only retry", async () => {
  const ui = await workspace(1);
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json"), batchFile("c.json")]);
  await acceptBatchFile(ui, 1);
  await acceptBatchFile(ui, 2);
  const path = n => "/api/v1/analyses/" + id(n);
  ui.pending(path(1)).reply(batchStatus(1, "unknown"));
  ui.pending(path(2)).reply(batchStatus(2, "succeeded", 2002, "different"));
  await flush();
  const [first, second] = ui.get("batch-files").children;
  for (const row of [first, second]) {
    assert.equal(row.children[2].hidden, true);
    assert.equal(row.children[3].hidden, false);
    assert.equal(row.children[3].textContent, "Check status");
    assert.doesNotMatch(row.children[1].textContent, /automatically/);
  }
  assert.match(ui.get("batch-status").textContent, /0 of 3 finished/);
  assert.equal(ui.timers.size, 0);
  void first.children[3].click();
  await flush();
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/analyses").length, 2);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/snapshots").length, 2);
  ui.pending(path(1)).reply(batchStatus(1, "succeeded"));
  await flush();
  assert.equal(first.children[2].hidden, false);
  assert.equal(first.children[3].hidden, true);
  assert.match(ui.get("batch-status").textContent, /1 of 3 finished/);
  void ui.timers.values().next().value();
  await flush();
  await acceptBatchFile(ui, 3);
  assert.equal(ui.calls.filter(call => call.url === path(2)).length, 1);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/analyses").length, 3);
});

test("a batch recovers from failed status reads and submits remaining work while the tab is hidden", async () => {
  const ui = await workspace(1);
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json"), batchFile("c.json")]);
  await acceptBatchFile(ui, 1);
  await acceptBatchFile(ui, 2);
  const path = n => `/api/v1/analyses/${id(n)}`;
  ui.pending(path(1)).reply({error: {message: "Unavailable."}}, 503);
  await flush();
  ui.pending(path(2)).reply(batchStatus(2));
  await flush();
  const rows = ui.get("batch-files").children;
  assert.match(rows[0].children[1].textContent, /Retrying automatically/);
  assert.equal(ui.get("batch-resume").hidden, true);
  ui.document.hidden = true;
  await ui.document.emit("visibilitychange");
  void ui.timers.values().next().value();
  await flush();
  ui.pending(path(1)).reply(batchStatus(1, "succeeded"));
  await flush();
  ui.pending(path(2)).reply(batchStatus(2));
  await flush();
  void ui.timers.values().next().value();
  await flush();
  await acceptBatchFile(ui, 3);
  assert.equal(ui.timers.size, 0);
  assert.equal(ui.calls.some(call => !call.settled && call.url === path(3)), false);
  ui.document.hidden = false;
  await ui.document.emit("visibilitychange");
  await flush();
  ui.pending(path(2)).reply(batchStatus(2, "succeeded"));
  await flush();
  ui.pending(path(3)).reply(batchStatus(3, "succeeded"));
  await flush();
  assert.match(ui.get("batch-status").textContent, /3 of 3 finished/);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/analyses").length, 3);
});

test("batch bounds active jobs, keeps the selected model and retries only failed analyses", async () => {
  const ui = await workspace();
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json"), batchFile("c.json")]);
  await ui.get("history-next").click();
  await acceptBatchFile(ui, 1);
  const second = await acceptBatchFile(ui, 2);
  const rows = ui.get("batch-files").children;
  assert.equal(rows[2].children[1].textContent, "Ready");
  const uploads = () => ui.calls.filter(call => call.url === "/api/v1/snapshots").length;
  assert.equal(uploads(), 2);
  const firstStatus = ui.pending(`/api/v1/analyses/${id(1)}`);
  const secondStatus = ui.pending(`/api/v1/analyses/${id(2)}`);
  assert.equal(firstStatus.options.signal.aborted, false);
  assert.equal(secondStatus.options.signal.aborted, false);
  const failed = batchStatus(2, "failed");
  failed.job.failure = {message: "Worker unavailable."};
  secondStatus.reply(failed);
  await flush();
  assert.match(rows[1].children[1].textContent, /Failed.*Worker unavailable/);
  firstStatus.reply(batchStatus(1, "succeeded"));
  await flush();
  assert.equal(ui.get("history-range").textContent, "21–40");
  void ui.timers.values().next().value();
  await flush();
  await acceptBatchFile(ui, 3);
  ui.pending(`/api/v1/analyses/${id(3)}`).reply(batchStatus(3, "succeeded"));
  await flush();
  ui.get("upload-model").value = "baseline-1";
  assert.equal(ui.get("batch-retry").hidden, false);
  void ui.get("batch-retry").click();
  const retried = ui.pending("/api/v1/analyses");
  assert.deepEqual(JSON.parse(retried.options.body), {snapshot_id: id(2002), model_version_id: "tcn-1"});
  assert.notEqual(retried.options.headers["Idempotency-Key"], second.options.headers["Idempotency-Key"]);
  assert.equal(uploads(), 3);
  assert.equal(rows[0].children[1].textContent, "Complete");
});

test("batch resumes an ambiguous admission with its original key, then waits for quota", async () => {
  const ui = await workspace();
  await flush();
  await startBatch(ui, [batchFile("invalid.json", "{"), batchFile("retry.json"), batchFile("quota.json")]);
  const rows = ui.get("batch-files").children;
  assert.match(rows[0].children[1].textContent, /valid JSON/);
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2100)});
  await flush();
  const first = ui.pending("/api/v1/analyses");
  first.reply({error: {message: "Unavailable"}}, 503);
  await flush();
  assert.equal(ui.timers.size, 0);
  assert.equal(ui.get("batch-resume").hidden, false);
  void ui.get("batch-resume").click();
  const retried = ui.pending("/api/v1/analyses");
  assert.equal(retried.options.headers["Idempotency-Key"], first.options.headers["Idempotency-Key"]);
  assert.equal(retried.options.body, first.options.body);
  assert.equal(JSON.parse(first.options.body).model_version_id, "active");
  retried.reply({analysis_id: id(10), job: {model: {model_version_id: "new-default"}}});
  await flush();
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2200)});
  await flush();
  const denied = ui.pending("/api/v1/analyses");
  assert.equal(JSON.parse(denied.options.body).model_version_id, "new-default");
  denied.reply({error: {message: "Pending operation quota is exhausted."}}, 429);
  await flush();
  ui.pending(`/api/v1/analyses/${id(10)}`).reply(batchStatus(10, "running", 2100, "new-default"));
  await flush();
  assert.equal(ui.get("batch-resume").hidden, false);
  void ui.timers.values().next().value();
  await flush();
  ui.pending(`/api/v1/analyses/${id(10)}`).reply(batchStatus(10, "succeeded", 2100, "new-default"));
  await flush();
  void ui.timers.values().next().value();
  await flush();
  const afterCapacity = ui.pending("/api/v1/analyses");
  assert.equal(afterCapacity.options.headers["Idempotency-Key"], denied.options.headers["Idempotency-Key"]);
  assert.equal(afterCapacity.options.body, denied.options.body);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/snapshots").length, 2);
});

test("a batch can resume a submission after a request timeout", async () => {
  const ui = await workspace();
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json")]);
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2100)});
  await flush();
  const original = ui.pending("/api/v1/analyses");
  original.reply({error: {message: "Request timed out."}}, 408);
  await flush();
  assert.equal(ui.get("batch-resume").hidden, false);
  void ui.get("batch-resume").click();
  const resumed = ui.pending("/api/v1/analyses");
  assert.equal(resumed.options.body, original.options.body);
  assert.equal(resumed.options.headers["Idempotency-Key"], original.options.headers["Idempotency-Key"]);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/snapshots").length, 1);
});

test("reloading during batch admission recovers that file without resending the others", async () => {
  const values = new Map(), sessionStorage = {
    getItem: key => values.get(key),
    setItem: (key, value) => values.set(key, value),
    removeItem: key => values.delete(key),
  };
  const ui = await workspace(1, {sessionStorage});
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json"), batchFile("c.json")]);
  await acceptBatchFile(ui, 1);
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2002)});
  await flush();
  const original = ui.pending("/api/v1/analyses");
  assert.equal(JSON.parse(original.options.body).model_version_id, "tcn-1");

  const reopened = await workspace(1, {sessionStorage});
  await flush();
  const panel = reopened.get("analysis-unconfirmed");
  assert.equal(panel.hidden, false);
  assert.equal(panel.children.length, 2);
  const resume = panel.children[1].children[0];
  assert.match(resume.textContent, /b\.json.*tcn-1/);
  assert.equal(reopened.calls.some(call => call.options.method === "POST"), false);
  void resume.click();
  const repeated = reopened.pending("/api/v1/analyses");
  assert.equal(repeated.options.headers["Idempotency-Key"], original.options.headers["Idempotency-Key"]);
  assert.equal(repeated.options.body, original.options.body);
  repeated.reply({analysis_id: id(8)});
  await flush();
  assert.equal(values.size, 0);
  assert.equal(reopened.calls.some(call => call.url === "/api/v1/snapshots"), false);
});

test("recovered batch rows for the same file and snapshot keep distinct request keys", async () => {
  const body = JSON.stringify({snapshot_id: id(1234), model_version_id: "tcn-1"});
  const first = {body, label: "market.json", batch: true, key: id(90)};
  const second = {...first, key: first.key.replace(/^00000000/, "aabbccdd")};
  const sessionStorage = {getItem: key => key === "regimex.analysis-submissions.v1.test-owner"
    ? JSON.stringify([first, second]) : null};
  const ui = await workspace(0, {sessionStorage});
  await flush();
  const [, a, b] = ui.get("analysis-unconfirmed").children;
  assert.notEqual(a.children[0].textContent, b.children[0].textContent);
  assert.match(b.children[0].textContent, /Request #aabbccdd…/);
  assert.match(b.children[1].getAttribute("aria-label"), /Request #aabbccdd…/);
  void b.children[0].click();
  const resumed = ui.pending("/api/v1/analyses");
  assert.equal(resumed.options.body, body);
  assert.equal(resumed.options.headers["Idempotency-Key"], second.key);
});

test("retrying one failed file leaves the other failed analysis available", async () => {
  const ui = await workspace();
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json")]);
  await acceptBatchFile(ui, 1);
  const original = await acceptBatchFile(ui, 2);
  for (const number of [1, 2]) {
    ui.pending(`/api/v1/analyses/${id(number)}`).reply(batchStatus(number, "failed"));
    await flush();
  }
  const [first, second] = ui.get("batch-files").children;
  const [firstRetry, secondRetry] = [first, second].map(row =>
    row.children.find(button => button.textContent === "Retry analysis"));
  assert.equal(firstRetry.hidden, false);
  assert.equal(secondRetry.hidden, false);
  void secondRetry.click();
  const retry = ui.pending("/api/v1/analyses");
  assert.equal(retry.options.body, original.options.body);
  assert.notEqual(retry.options.headers["Idempotency-Key"], original.options.headers["Idempotency-Key"]);
  assert.equal(secondRetry.hidden, true);
  await secondRetry.click();
  retry.reply({analysis_id: id(3)});
  await flush();
  ui.pending(`/api/v1/analyses/${id(3)}`).reply(batchStatus(3, "succeeded", 2002));
  await flush();
  assert.equal(first.children[1].textContent, "Failed");
  assert.equal(first.children[2].hidden, false);
  assert.equal(firstRetry.hidden, false);
  assert.equal(second.children[1].textContent, "Complete");
  assert.equal(secondRetry.hidden, true);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/analyses").length, 3);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/snapshots").length, 2);
});

test("closing a batch during upload never submits a stale snapshot or starts later files", async () => {
  const ui = await workspace();
  await flush();
  await startBatch(ui, [batchFile("a"), batchFile("b")]);
  await ui.get("batch-close").click();
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(3000)});
  await flush();
  assert.equal(ui.get("batch-panel").hidden, true);
  assert.equal(ui.get("export-file").disabled, false);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/snapshots").length, 1);
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/analyses").length, 0);
});

test("Back during a confirmed deletion reconciles the receipt with the visible history", async () => {
  const ui = await workspace(2);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("original", "failed"));
  await flush();
  const plan = deletionPlan("analysis", id(1));
  void ui.get("delete-analysis").click();
  ui.pending(`/api/v1/analyses/${id(1)}/deletion-preview`).reply(plan);
  await flush();
  void ui.get("deletion-confirm").click();
  const apply = ui.pending(`/api/v1/deletions/${plan.plan_id}`);
  await ui.window.history.go(-1);
  assert.equal(ui.get("deletion-dialog").open, false);
  ui.items.shift();
  apply.reply(deletionReceipt(plan));
  await flush();
  assert.deepEqual(ui.rows(), [id(2)]);
  assert.equal(ui.get("analysis-panel").hidden, true);
});

test("an expanded experiment returns to existing analyses when its last page disappears", async () => {
  const ui = await groupedWorkspace();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-expand").click();
  await byClass(card, "experiment-run-pages").children[1].click();
  ui.items.splice(20, 10);
  await ui.get("refresh-analyses").click();
  const rows = byClass(card, "experiment-run-list").children;
  assert.equal(rows.length, 20);
  assert.equal(rows[0].children[1].dataset.analysisId, id(1));
});

test("a rejected rerun leaves the original experiment ready for a corrected submission", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  const original = `/api/v1/analyses/${id(1)}`;
  ui.pending(original).reply(metadata("source", "failed"));
  await flush();
  void ui.get("rerun").click();
  ui.pending("/api/v1/analyses").reply({error: {message: "Storage limit reached."}}, 409);
  await flush();
  ui.pending(original).reply(metadata("source", "failed"));
  await flush();
  assert.equal(ui.get("rerun-controls").hidden, false);
  assert.match(ui.get("notice").textContent, /Storage limit reached/);
  ui.get("rerun-model").value = "baseline-1";
  void ui.get("rerun").click();
  assert.deepEqual(JSON.parse(ui.pending("/api/v1/analyses").options.body), {
    snapshot_id: id(1000), model_version_id: "baseline-1",
  });
});

async function savedComparisonChoices() {
  const ui = await workspace(2);
  await flush();
  for (const item of ui.items) {
    item.snapshot_id = id(1000);
    item.job.state = "succeeded";
    item.report_available = item.result_available = true;
    item.step_count = 12;
  }
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(ui.items[0]);
  await flush();
  ui.get("comparison-controls").open = true;
  await ui.get("comparison-controls").emit("toggle");
  return ui;
}

test("refreshing comparison choices removes a download for a run deleted in another tab", async () => {
  const ui = await savedComparisonChoices();
  const comparing = ui.get("compare").click();
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(ui.items[1]);
  await comparing;
  assert.equal(ui.get("comparison-actions").hidden, false);
  ui.items.pop();
  await ui.get("comparison-refresh").click();
  assert.equal(ui.get("download-comparison").href, undefined);
  assert.equal(ui.get("comparison-preview").hidden, true);
  assert.equal(ui.get("report-preview").hidden, false);
  assert.equal(new URL(ui.location.href).searchParams.has("compare"), false);
});

test("deleting an unrelated experiment preserves the expanded runs and pending pair", async () => {
  const ui = await groupedWorkspace();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-expand").click();
  const rows = byClass(card, "experiment-run-list").children;
  rows[0].children[0].checked = true;
  await rows[0].children[0].emit("change");
  const other = ui.get("history-list").children[1];
  const plan = deletionPlan("experiment", other.dataset.snapshotId);
  void byClass(other, "experiment-delete").click();
  ui.pending(`/api/v1/experiments/${other.dataset.snapshotId}/deletion-preview`).reply(plan);
  await flush();
  void ui.get("deletion-confirm").click();
  ui.items.splice(30, 1);
  ui.pending(`/api/v1/deletions/${plan.plan_id}`).reply(deletionReceipt(plan));
  await flush();
  const refreshed = ui.get("history-list").children[0];
  assert.equal(byClass(refreshed, "experiment-runs").hidden, false);
  assert.equal(byClass(refreshed, "experiment-run-list").children[0].children[0].checked, true);
});

test("choosing a comparison whose target disappeared leaves the report available", async () => {
  const ui = await savedComparisonChoices();
  ui.items.pop();
  const comparing = ui.get("compare").click();
  ui.pending(`/api/v1/analyses/${id(2)}`).reply({error: {message: "Analysis was deleted."}}, 404);
  await comparing;
  assert.equal(new URL(ui.location.href).searchParams.has("compare"), false);
  assert.equal(ui.get("comparison-preview").hidden, true);
  assert.equal(ui.get("download-comparison").href, undefined);
  assert.equal(ui.get("report-preview").hidden, false);
  assert.equal(ui.get("compare").disabled, true);
  assert.match(ui.get("notice").textContent, /Analysis was deleted/);
});

test("New analysis stays on setup when a pending initial submission is later accepted", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.get("export-file").emit("change", {target: {files: [batchFile("market")]}});
  await flush();
  ui.pending("/api/v1/validate").reply({step_count: 12, instrument_ids: ["BTC/USD"]});
  await flush();
  void ui.get("classify").click();
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2000)});
  await flush();
  const admission = ui.pending("/api/v1/analyses");
  await ui.get("analysis-new").click();
  assert.equal(ui.get("analysis-panel").hidden, true);
  admission.reply({analysis_id: id(3000)}, 202);
  await flush();
  assert.equal(ui.location.href, "http://localhost/");
  assert.equal(ui.get("analysis-panel").hidden, true);
});

test("removing one run of an expanded experiment preserves its remaining comparison selection", async () => {
  const ui = await groupedWorkspace();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-expand").click();
  const first = byClass(card, "experiment-run-list").children[1].children[0];
  first.checked = true;
  await first.emit("change");
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply({...ui.items[0], step_count: 12});
  await flush();
  void ui.get("delete-analysis").click();
  const plan = deletionPlan("analysis", id(1));
  ui.pending(`/api/v1/analyses/${id(1)}/deletion-preview`).reply(plan);
  await flush();
  void ui.get("deletion-confirm").click();
  ui.items.shift();
  ui.pending(`/api/v1/deletions/${plan.plan_id}`).reply(deletionReceipt(plan));
  await flush();
  assert.equal(ui.get("history-list").children[0], card);
  assert.equal(byClass(card, "experiment-runs").hidden, false);
  assert.equal(byClass(card, "experiment-run-list").children[0].children[0].checked, true);
});

test("a shared worker diagnosis follows the currently queued analysis immediately", async () => {
  const ui = await workspace(2);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(queuedMetadata());
  await flush();
  const status = ui.pending("/api/v1/service-status");
  void ui.select(1);
  ui.pending(`/api/v1/analyses/${id(2)}`).reply(queuedMetadata());
  await flush();
  status.reply({message: "Worker is available."});
  await flush();
  assert.match(ui.get("job-detail").textContent, /Worker is available/);
});

test("failed preparation inventory reads remove the checked review until it is verified", async () => {
  const elements = new Map(), document = new Element();
  const get = document.getElementById = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const {createDataPreparation} = await loadWorkspace({document, URLSearchParams, AbortController, setTimeout: () => 1, clearTimeout},
    "training-preparation.js");
  let reads = 0;
  const session = {value: {principal: {role: "admin"}}, async json(path) {
    if (path.includes("/inventory?")) {
      if (++reads === 2) throw new Error("Inventory unavailable");
      return {revision: 1, source_namespaces: ["exchange"], dataset_count: 2};
    }
    return {request: {population: "exchange_and_drift", development: 12, final: 8, steps: 64},
      outputs: {test: "labels", final: "final", development: "dev"}};
  }};
  createDataPreparation({session}).open("id");
  await flush();
  get("preparation-attest").checked = true;
  await document.emit("visibilitychange");
  await flush();
  assert.equal(get("preparation-review").hidden, true);
  assert.equal(get("preparation-attest").checked, false);
  await document.emit("visibilitychange");
  await flush();
  assert.equal(get("preparation-action").disabled, true);
});

test("a complete model catalog drops a selected version that is no longer available", async () => {
  const ui = await workspace();
  await flush();
  ui.get("upload-model").value = "baseline-1";
  await ui.get("upload-model").emit("change");
  ui.models.shift();
  await ui.get("refresh-analyses").click();
  assert.ok(!ui.get("upload-model").children.some(item => item.value === "baseline-1"));
  assert.equal(ui.get("upload-model").value, "");
  await ui.get("refresh-analyses").click();
  assert.equal(ui.get("upload-model").value, "");
});

test("refreshing an open saved report checks its availability and retires a deleted result", async () => {
  const ui = await savedComparisonChoices();
  const details = `/api/v1/analyses/${id(1)}`;
  await ui.get("refresh-analyses").click();
  ui.pending(details).reply(ui.items[0]);
  await flush();
  assert.equal(ui.get("comparison-controls").open, true);
  await ui.get("refresh-analyses").click();
  ui.pending(details).reply({error: {message: "Deleted elsewhere."}}, 404);
  await flush();
  assert.equal(ui.get("analysis-panel").hidden, true);
  assert.equal(new URL(ui.location.href).searchParams.has("analysis"), false);
  assert.equal(ui.get("download-report").href, undefined);
});

test("equivalent floating-point spellings recover one training request and preserve number types", async () => {
  const {createTrainingSubmissions} = await loadWorkspace({window: {}, crypto: require("node:crypto")},
    "training-submission.js");
  const store = createTrainingSubmissions(), sending = new Set();
  const begin = literal => store.begin("owner", '{"architecture_id":"tcn","parameters":{"s":' + literal + '}}',
    null, sending);
  const decimal = begin("1.0");
  assert.equal(begin("10e-1"), decimal);
  assert.notEqual(begin("1").key, decimal.key);
  assert.notEqual(begin("-0.0").key, begin("0.0").key);
  assert.notEqual(begin("9007199254740993").key, begin("9007199254740992").key);
});

test("settings comparisons ignore key order in arrays and equivalent decimal spellings", async () => {
  const {differentSettings} = await loadWorkspace({}, "training-json.js");
  const result = differentSettings('{"parameters":{"layers":[{"a":1.0,"b":true}],"integer":1}}',
    '{"parameters":{"layers":[{"b":true,"a":10e-1}],"integer":1.0}}');
  assert.deepEqual(Array.from(result, row => Array.from(row)), [["parameters.integer", "1", "1.0"]]);
});

test("case-insensitive UUID bookmarks compare the canonical analysis identities", async () => {
  const firstId = id(1).slice(0, -1) + "a", secondId = id(2).slice(0, -1) + "b";
  const ui = await workspace(1, {href: `http://localhost/?analysis=${firstId.toUpperCase()}&compare=${secondId.toUpperCase()}`});
  await flush();
  const data = {...metadata("job", "succeeded"), instrument_ids: ["BTC/USD"], step_count: 12};
  ui.pending(`/api/v1/analyses/${firstId}`).reply({...data, analysis_id: firstId});
  await flush();
  ui.pending(`/api/v1/analyses/${secondId}`).reply({...data, analysis_id: secondId});
  await flush();
  assert.equal(ui.get("comparison-actions").hidden, false);
});

test("a quota-paused batch resumes when its accepted analysis was deleted between polls", async () => {
  const ui = await workspace(1);
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json")]);
  await acceptBatchFile(ui, 1);
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2200)});
  await flush();
  const waiting = ui.pending("/api/v1/analyses");
  waiting.reply({error: {message: "Pending operation quota is exhausted."}}, 429);
  await flush();
  ui.pending(`/api/v1/analyses/${id(1)}`).reply({error: {message: "Analysis not found."}}, 404);
  await flush();
  assert.equal(ui.get("batch-resume").hidden, true);
  void ui.timers.values().next().value();
  await flush();
  assert.equal(ui.pending("/api/v1/analyses").options.headers["Idempotency-Key"],
    waiting.options.headers["Idempotency-Key"]);
});

test("an invalid export check cannot enable submission", async () => {
  const ui = await workspace(0);
  await flush();
  for (const grid of [{instrument_ids: []}, {instrument_ids: ["A"], step_count: 4097},
    {instrument_ids: ["A", "B", "C"], step_count: 12}]) {
    void ui.get("try-example").click();
    ui.pending("/examples/mixed-market.json").reply('{"schema_version":"2.1"}');
    await flush();
    ui.pending("/api/v1/validate").reply(grid);
    await flush();
    assert.equal(ui.get("classify").disabled, true);
    assert.equal(ui.get("retry-validation").hidden, false);
  }
});

test("incomplete upload receipts keep a batch resumable before admission", async () => {
  const ui = await workspace(0);
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json")]);
  ui.pending("/api/v1/snapshots").reply({snapshot_id: "missing"});
  await flush();
  assert.equal(ui.get("batch-resume").hidden, false);
  assert.ok(!ui.calls.some(call => call.url === "/api/v1/analyses"));
});

test("an acknowledgement for a different snapshot keeps the original analysis key", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(metadata("saved", "failed"));
  await flush();
  void ui.get("rerun").click();
  const original = ui.pending("/api/v1/analyses");
  original.reply({analysis_id: id(2), snapshot_id: id(1009)}, 202);
  await flush();
  assert.equal(ui.get("analysis-unconfirmed").hidden, false);
  void ui.get("retry").click();
  assert.equal(ui.pending("/api/v1/analyses").options.headers["Idempotency-Key"], original.options.headers["Idempotency-Key"]);
});

test("a quiet maintenance period delays polling for the interval supplied by the service", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply({}, 503, {"retry-after": "120"});
  await flush();
  assert.ok([...ui.timers.values()].some(callback => callback.delay === 120000));
  assert.match(ui.get("job-guidance").textContent, /busy or temporarily unavailable.*Waiting at least 120 seconds before retrying/);
  ui.document.hidden = true;
  await ui.document.emit("visibilitychange");
  ui.state.now += 30000;
  ui.document.hidden = false;
  await ui.document.emit("visibilitychange");
  await flush();
  const path = `/api/v1/analyses/${id(1)}`;
  assert.equal(ui.calls.filter(call => call.url === path).length, 1);
  const remaining = [...ui.timers.values()].find(callback => callback.delay === 90000);
  assert.ok(remaining);
  ui.state.now += 90000;
  void remaining();
  assert.ok(ui.pending(path));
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

test("a malformed validation detail preserves the rejection and other field messages", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.get("try-example").click();
  ui.pending("/examples/mixed-market.json").reply('{"schema_version":"2.1"}');
  await flush();
  ui.pending("/api/v1/validate").reply({error: {code: "invalid_data", message: "Invalid export.",
    details: [null, {location: ["body", "price"], message: "Missing."}]}}, 422);
  await flush();
  assert.match(ui.get("file-summary").textContent, /price: Missing/);
  assert.equal(ui.get("retry-validation").hidden, true);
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

test("training links round-trip without leaking a preparation into comparisons", async () => {
  const {trainingPath, workspaceLocation, reportQuery} = await loadWorkspace({URL, URLSearchParams}, "workspace-location.js");
  const home = "http://localhost", first = id(11), last = id(12);
  for (const view of ["active", "archived", "all"]) {
    for (const page of [null, first, "groups/" + first, "new", "compare"]) {
      const path = trainingPath(page, view, [first, last], last);
      const route = workspaceLocation(home + path);
      assert.equal(route.url.href, home + path);
      assert.equal(route.section, "training");
      assert.equal(route.id, page);
      assert.equal(route.view, view);
      assert.equal(route.preparation, page === "new" ? last : null);
      assert.deepEqual([...route.pair], page === "compare" ? [first, last] : []);
    }
  }
  const invalid = workspaceLocation(home + "/training/compare?left=" + first + "&left=" + last + "&right=" + last);
  assert.equal(invalid.url.search, "");
  assert.equal(invalid.pair.length, 0);
  const old = workspaceLocation(home + "/?analysis=" + first + "&q=local#training/new?view=archived");
  assert.equal(old.url.href, home + "/training/new?view=archived");
  assert.equal(reportQuery(old.bookmark), "analysis=" + first);
});

test("an ambiguous report link never opens an arbitrary analysis or another comparison", async () => {
  const ui = await workspace(1, {href: `http://localhost/?analysis=${id(1)}&analysis=${id(2)}&compare=${id(3)}`});
  await flush();
  assert.equal(ui.location.href, "http://localhost/");
  assert.ok(!ui.calls.some(call => call.url.startsWith("/api/v1/analyses/")));
});

test("an orphaned comparison bookmark does not survive in the canonical location", async () => {
  const ui = await workspace(1, {href: "http://localhost/?analysis=obsolete&compare=" + id(2)});
  await flush();
  assert.equal(ui.location.href, "http://localhost/");
  assert.ok(!ui.calls.some(call => call.url === `/api/v1/analyses/${id(2)}`));
});

test("analysis detail from a different resource cannot change the actions for the selected row", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply({...metadata("different", "failed"), analysis_id: id(2)});
  await flush();
  assert.equal(ui.get("delete-analysis").hidden, true);
  assert.doesNotMatch(ui.get("analysis-identity").textContent, /different/);
});

test("deletion requires the preview and receipt to describe the reviewed resource", async () => {
  const ui = await workspace(2);
  await flush();
  const path = `/api/v1/experiments/${id(1000)}/deletion-preview`;
  void byClass(ui.get("history-list").children[0], "experiment-delete").click();
  ui.pending(path).reply(deletionPlan("experiment", id(1001)));
  await flush();
  assert.equal(ui.get("deletion-confirm").disabled, true);
  void ui.get("deletion-refresh").click();
  const plan = deletionPlan();
  ui.pending(path).reply(plan);
  await flush();
  void ui.get("deletion-confirm").click();
  ui.pending(`/api/v1/deletions/${plan.plan_id}`).reply({...deletionReceipt(plan), target_id: id(1001)});
  await flush();
  assert.equal(ui.get("deletion-dialog").open, true);
  assert.equal(ui.get("deletion-confirm").textContent, "Check deletion");
});

test("refreshing a blocked deletion clears the stale storage estimate while the new preview loads", async () => {
  const ui = await workspace(1);
  await flush();
  void byClass(ui.get("history-list").children[0], "experiment-delete").click();
  const path = `/api/v1/experiments/${id(1000)}/deletion-preview`;
  ui.pending(path).reply({...deletionPlan(), blockers: [{message: "In use"}]});
  await flush();
  void ui.get("deletion-refresh").click();
  assert.equal(ui.get("deletion-storage").hidden, true);
  assert.equal(ui.get("deletion-blockers").children.length, 0);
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

test("incomplete progress pages preserve the cursor and retry without appending partial series", async () => {
  const node = new Element(), pages = [], shown = [];
  const {createTrainingProgress} = await loadWorkspace({document: {getElementById: () => node},
    setTimeout, clearTimeout, AbortController}, "training-progress.js");
  let reply;
  const session = {json: async path => { pages.push(path); return reply; }};
  const progress = createTrainingProgress(session, {clear() {}, show: data => shown.push(structuredClone(data))});
  reply = {attempt: 1, cursor: 1, has_more: false, history: {epochs: [{epoch: 1}], updates: null}};
  await progress.poll("/run-a", 1, {});
  assert.equal(node.hidden, false);
  reply = {attempt: 1, cursor: 1, has_more: false, history: {epochs: [{epoch: 1}]}};
  await progress.poll("/run-a", 1, {});
  assert.ok(pages.every(path => path.endsWith("&after=0")));
  assert.equal(shown.at(-1).epochs.length, 1);
});

test("progress cursors belong to their own training run even when attempt numbers match", async () => {
  const node = new Element(), pages = [];
  const {createTrainingProgress} = await loadWorkspace({document: {getElementById: () => node},
    setTimeout, clearTimeout, AbortController}, "training-progress.js");
  const progress = createTrainingProgress({json: async path => {
    pages.push(path);
    return {attempt: 1, cursor: 1, has_more: false, history: {epochs: [{epoch: 1}]}};
  }}, {clear() {}, show() {}});
  await progress.poll("/first", 1, {});
  await progress.poll("/second", 1, {});
  assert.equal(pages.at(-1), "/second?attempt=1&after=0");
});

test("deletion receipts with matching UUID endings identify each target through cleanup", async () => {
  const ui = await workspace();
  await flush();
  ui.state.holdDeletions = true;
  void ui.get("pending-deletions-refresh").click();
  const first = deletionPlan(), second = {...first, plan_id: id(9001), target_id: first.target_id.replace(/^0/, "f")};
  ui.pending("/api/v1/deletions?limit=21&offset=0").reply({items: [deletionReceipt(first, "pending"), deletionReceipt(second, "pending")]});
  await flush();
  const buttons = ui.get("pending-deletion-list").children.map(row => row.children[0]);
  assert.notEqual(buttons[0].textContent, buttons[1].textContent);
  assert.match(buttons[1].textContent, /f0000000…/);
  assert.match(buttons[0].getAttribute("aria-label"), new RegExp(first.target_id));
  assert.match(buttons[1].getAttribute("aria-label"), new RegExp(second.target_id));
  void buttons[1].click();
  ui.pending(`/api/v1/deletions/${second.plan_id}`).reply(deletionReceipt(second, "pending"));
  await flush();
  assert.ok(ui.get("deletion-summary").textContent.includes(second.target_id));
});

test("pending deletions recover a previous page after cleanup finishes during pagination", async () => {
  const ui = await workspace();
  await flush();
  const root = "/api/v1/deletions?limit=21&offset=";
  ui.state.holdDeletions = true;
  void ui.get("pending-deletions-refresh").click();
  const plan = deletionPlan();
  ui.pending(root + "0").reply({items: Array.from({length: 21}, (_, i) =>
    deletionReceipt({...plan, plan_id: id(3000 + i)}, "pending"))});
  await flush();
  void ui.get("pending-deletions-next").click();
  ui.pending(root + "20").reply({items: []});
  await flush();
  ui.pending(root + "0").reply({items: [deletionReceipt(plan, "pending")]});
  await flush();
  assert.equal(ui.get("pending-deletion-list").children.length, 1);
  assert.equal(ui.get("pending-deletions-previous").hidden, true);
});

test("closing the batch cancels every pending status request despite independent read deadlines", async () => {
  const ui = await workspace(1);
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json")]);
  await acceptBatchFile(ui, 1);
  await acceptBatchFile(ui, 2);
  const reads = [1, 2].map(n => ui.pending(`/api/v1/analyses/${id(n)}`).options.signal);
  await ui.get("batch-close").click();
  assert.ok(reads.every(signal => signal.aborted));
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

test("refreshing the run list only formats the configuration of an opened run", async () => {
  let encodes = 0;
  const json = {parse: JSON.parse, stringify(...args) { encodes++; return JSON.stringify(...args); }};
  const {readTrainingRuns} = await loadWorkspace({JSON: json}, "training-json.js");
  const row = '{"training":{"dataset_id":"data","parameters":{"counter":9007199254740993}}}';
  const page = readTrainingRuns('{"items":[' + Array(24).fill(row).join(",") + ']}');
  assert.equal(encodes, 0);
  assert.match(page.items[1].configuration, /9007199254740993/);
  assert.equal(page.items[1].configuration, page.items[1].configuration);
  assert.equal(encodes, 1);
});

test("deleting a batch experiment resumes waiting files even when its old poll returns an error", async () => {
  const ui = await workspace(1);
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json")]);
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(1000)});
  await flush();
  ui.pending("/api/v1/analyses").reply({analysis_id: id(101), job: {model: {model_version_id: "tcn-1"}}});
  await flush();
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2200)});
  await flush();
  const waiting = ui.pending("/api/v1/analyses");
  waiting.reply({error: {message: "Pending operation quota is exhausted."}}, 429);
  await flush();
  const stale = ui.pending(`/api/v1/analyses/${id(101)}`);
  const plan = deletionPlan();
  void byClass(ui.get("history-list").children[0], "experiment-delete").click();
  ui.pending(`/api/v1/experiments/${plan.target_id}/deletion-preview`).reply(plan);
  await flush();
  void ui.get("deletion-confirm").click();
  ui.pending(`/api/v1/deletions/${plan.plan_id}`).reply(deletionReceipt(plan));
  await flush();
  stale.reply({error: {message: "Upstream unavailable"}}, 503);
  await flush();
  assert.equal(ui.get("batch-files").children[0].children[1].textContent, "Deleted");
  assert.equal(ui.get("batch-resume").hidden, true);
  void ui.timers.values().next().value();
  await flush();
  assert.equal(ui.pending("/api/v1/analyses").options.headers["Idempotency-Key"], waiting.options.headers["Idempotency-Key"]);
});

test("refreshing archived attempt history clears a previous attempt when none remain", async () => {
  const elements = new Map(), draws = [];
  const get = id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  get("training-metrics").toggleAttribute = (name, value) => {
    if (value) get("training-metrics").setAttribute(name, "");
    else get("training-metrics").removeAttribute(name);
  };
  let saved = [{attempt: 1, ended_at: "2026-03-01T10:00:00Z", outcome: "retry", recorded_points: 1,
    history: {epochs: [{epoch: 1}]}}];
  const {createTrainingAttempts} = await loadWorkspace({AbortController,
    document: {getElementById: get, createElement: () => new Element()}}, "training-attempts.js");
  const attempts = createTrainingAttempts({json: async () => saved}, {show: value => draws.push(value), clear() {}});
  const latest = {epochs: [{epoch: 4}]};
  attempts.show(latest);
  attempts.follow("/run/attempts", {state: "running", attempt: 2}, {});
  await flush();
  const choice = get("training-attempt");
  choice.value = "1";
  await choice.emit("change");
  assert.equal(draws.at(-1), saved[0].history);
  saved = [];
  attempts.follow("/run/attempts", {state: "succeeded", attempt: 2}, {});
  await flush();
  assert.equal(get("training-attempts").hidden, true);
  assert.equal(choice.children.length, 0);
  assert.equal(draws.at(-1), latest);
});

test("the JSON editors reject repeated settings even when keys use different escapes", async () => {
  const {readTrainingRequest, setParameterOverrides, trainingFieldsBody} = await loadWorkspace({}, "training-json.js");
  const base = JSON.stringify({dataset_id: "d", architecture_id: "tcn", labels_reference_set_id: "l",
    validation_reference_set_id: "v", benchmark_selection_id: "b", parameters: {}, policy: {epochs: 3}});
  const duplicate = '{"depth":4,"de\\u0070th":9}';
  assert.throws(() => readTrainingRequest(base.replace('"parameters":{}', '"parameters":' + duplicate), base), /Duplicate.*depth/);
  assert.throws(() => setParameterOverrides(duplicate, {channels: 32}), /Duplicate.*depth/);
  assert.throws(() => trainingFieldsBody({}, {training_runtime: duplicate}), /Duplicate.*depth/);
  const nested = '{"left":{"a":1},"right":{"a":2},"literal":"} fake \\"a\\":"}';
  assert.deepEqual(JSON.parse(setParameterOverrides(nested, {})), JSON.parse(nested));
});

test("training progress cannot skip measurements and retries at the server's deadline", async () => {
  const notice = new Element(), paths = [], shown = [];
  const {createTrainingProgress} = await loadWorkspace({document: {getElementById: () => notice},
    setTimeout, clearTimeout, AbortController}, "training-progress.js");
  let reply = {attempt: 2, cursor: 9, has_more: false, history: {epochs: [{epoch: 1}]}};
  const progress = createTrainingProgress({json: async path => {
    paths.push(path);
    if (reply instanceof Error) throw reply;
    return reply;
  }}, {clear() {}, show: data => shown.push(data)});
  await progress.poll("/run", 2, {});
  assert.equal(notice.hidden, false);
  assert.deepEqual(shown, []);
  reply = Object.assign(new Error("Busy"), {retryAfter: 90000});
  await progress.poll("/run", 2, {});
  await progress.poll("/run", 2, {});
  assert.deepEqual(paths, ["/run?attempt=2&after=0", "/run?attempt=2&after=0"]);
  reply = {attempt: 3, cursor: 1, has_more: false, history: {epochs: [{epoch: 1}]}};
  await progress.poll("/run", 3, {});
  assert.equal(shown[0].epochs.length, 1);
});

test("unrecorded times are distinguishable from the Unix epoch", async () => {
  const {shortDate} = await loadWorkspace({}, "ui.js");
  assert.equal(shortDate(null), "Unavailable");
  assert.equal(shortDate("broken timestamp"), "Unavailable");
  assert.notEqual(shortDate(0), "Unavailable");
});

test("browsing a vanished model page locks submission and recovers the first page", async () => {
  const ui = await workspace();
  await flush();
  ui.models.splice(0, ui.models.length, ...Array.from({length: 51}, (_, i) => ({model_version_id: "m" + i})));
  ui.state.activeModelId = "m0";
  await ui.get("refresh-analyses").click();
  const saved = metadata("old-analysis", "failed");
  saved.job.model.model_version_id = "m0";
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply(saved);
  await flush();
  assert.equal(ui.get("rerun").disabled, false);
  ui.state.holdModels = true;
  const paging = ui.get("models-next").click();
  assert.equal(ui.get("rerun").disabled, true);
  ui.state.holdModels = false;
  ui.models.splice(1);
  ui.pending("/api/v1/models?published_only=true&limit=51&offset=50").reply({items: [], active_model_version_id: "m0"});
  await paging;
  assert.equal(ui.get("models-previous").hidden, true);
  assert.equal(ui.get("models-next").hidden, true);
  assert.equal(ui.get("rerun-model").value, "m0");
  assert.equal(ui.get("rerun").disabled, false);
});

test("final benchmark controls reject a mismatched reservation before offering a freeze", async () => {
  const nodes = new Map(), get = id => { if (!nodes.has(id)) nodes.set(id, new Element()); return nodes.get(id); };
  const {createFinalBenchmark} = await loadWorkspace({
    document: {getElementById: get}, URLSearchParams, window: {confirm: () => false},
  }, "training-benchmark.js");
  let benchmark = "other", reads = 0, actions = 0;
  const final = createFinalBenchmark({session: {value: {principal: {owner_id: "owner"}}, json: async () => {
    reads++;
    return {binding: {benchmark_id: benchmark, owner_id: "owner", partition: "test"}, reservation: {benchmark_id: benchmark, selection_started_at: "2026-01-01"}};
  }}, action() { actions++; }, refresh() {}});
  const run = {run_id: "test", training: {benchmark_selection_id: "required", model_version_id: "m"}};
  await final.show(run, null, () => true);
  assert.equal(get("training-final-next").textContent, "Reload benchmark");
  benchmark = "required";
  await final.show(run, null, () => true);
  assert.equal(get("training-final-next").textContent, "Freeze this model");
  await get("training-final-next").onclick();
  assert.equal(actions, 0, "dismissing the confirmation must not start a mutation or a refresh");
  await final.show(run, null, () => true);
  assert.equal(reads, 2);
  run.training.benchmark_selection_id = "next";
  await final.show(run, null, () => true);
  assert.equal(reads, 3);
  assert.equal(get("training-final-next").textContent, "Reload benchmark");
});

test("collapsing an experiment aborts its pending page and rejects unrelated analyses on reopen", async () => {
  const ui = await workspace(2);
  await flush();
  const card = ui.get("history-list").children[0];
  const expand = byClass(card, "experiment-expand");
  ui.state.holdHistory = true;
  void expand.click();
  const first = ui.calls.findLast(call => call.url.startsWith("/api/v1/analyses?"));
  await expand.click();
  assert.equal(first.options.signal.aborted, true);
  void expand.click();
  const next = ui.calls.findLast(call => call.url.startsWith("/api/v1/analyses?"));
  next.reply({items: [{...ui.items[0], snapshot_id: id(9000)}]});
  await flush();
  assert.equal(byClass(card, "experiment-run-list").children.length, 0);
  assert.match(byClass(card, "experiment-runs").children[3].textContent, /different experiment/);
});

test("experiment names reject control characters and unrelated save acknowledgements", async () => {
  const ui = await workspace(1);
  await flush();
  const card = ui.get("history-list").children[0];
  await byClass(card, "experiment-rename").click();
  const editor = byClass(card, "experiment-name");
  const input = editor.children[0].children[0];
  input.value = "Desk\u202e";
  void editor.emit("submit", {preventDefault() {}});
  await flush();
  assert.equal(ui.calls.some(call => call.options.method === "PATCH"), false);
  assert.match(editor.children[2].textContent, /control/);
  input.value = "Desk";
  void editor.emit("submit", {preventDefault() {}});
  ui.pending(`/api/v1/experiments/${id(1000)}/name`).reply({snapshot_id: id(2000), display_name: "Desk", revision: 1});
  await flush();
  assert.equal(editor.hidden, false);
  assert.match(editor.children[2].textContent, /did not confirm/);
});

test("a preview without a usable expiry never enables deletion", async () => {
  const ui = await workspace(1);
  await flush();
  void byClass(ui.get("history-list").children[0], "experiment-delete").click();
  ui.pending(`/api/v1/experiments/${id(1000)}/deletion-preview`).reply({...deletionPlan(), expires_at: "unknown"});
  await flush();
  assert.equal(ui.get("deletion-confirm").disabled, true);
  assert.equal(ui.get("deletion-refresh").hidden, false);
  assert.match(ui.get("deletion-status").textContent, /incomplete/);
});

test("batch polling respects the longest requested Retry-After even when the tab is reopened", async () => {
  const ui = await workspace(1);
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json")]);
  await acceptBatchFile(ui, 1);
  await acceptBatchFile(ui, 2);
  const path = index => `/api/v1/analyses/${id(index)}`;
  ui.pending(path(1)).reply({}, 429, {"retry-after": "120"});
  ui.pending(path(2)).reply({}, 503, {"retry-after": "10"});
  await flush();
  assert.ok([...ui.timers.values()].some(callback => callback.delay === 120000));
  ui.document.hidden = true;
  await ui.document.emit("visibilitychange");
  ui.document.hidden = false;
  await ui.document.emit("visibilitychange");
  await flush();
  assert.equal(ui.calls.filter(call => call.url === path(1)).length, 1);
  assert.ok([...ui.timers.values()].some(callback => callback.delay === 120000));
});

test("resuming a throttled batch waits for the server before resubmitting its saved request", async () => {
  const ui = await workspace(1);
  await flush();
  await startBatch(ui, [batchFile("a.json"), batchFile("b.json")]);
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2100)});
  await flush();
  const first = ui.pending("/api/v1/analyses");
  first.reply({error: {code: "rate_limit", message: "Request limit reached."}}, 429, {"retry-after": "10"});
  await flush();
  await ui.get("batch-resume").click();
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/analyses").length, 1);
  const [wake] = ui.timers.values();
  assert.equal(wake.delay, 10000);
  ui.state.now += 10000;
  void wake();
  const again = ui.pending("/api/v1/analyses");
  assert.equal(again.options.headers["Idempotency-Key"], first.options.headers["Idempotency-Key"]);
});

test("successful analyses without stored results explain why no output can be opened", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply({...metadata(id(1), "succeeded"), result_available: false});
  await flush();
  assert.match(ui.get("job-detail").textContent, /saved result is unavailable/);
  assert.equal(ui.get("result").hidden, true);
});

test("opening a vanished pending receipt cannot start another deletion", async () => {
  const ui = await workspace(0);
  await flush();
  ui.state.holdDeletions = true;
  await ui.get("pending-deletions-refresh").click();
  const plan = deletionPlan();
  ui.pending("/api/v1/deletions?limit=21&offset=0").reply({items: [deletionReceipt(plan, "pending")]});
  await flush();
  void ui.get("pending-deletion-list").children[0].children[0].click();
  ui.pending(`/api/v1/deletions/${plan.plan_id}`).reply({}, 404);
  await flush();
  assert.equal(ui.get("deletion-confirm").hidden, true);
  assert.equal(ui.get("deletion-refresh").hidden, true);
  assert.equal(ui.get("deletion-cancel").textContent, "Close");
});

test("unchanged pending cleanup does not reload experiments or storage again", async () => {
  const ui = await workspace(1);
  await flush();
  const plan = deletionPlan(), pending = deletionReceipt(plan, "pending");
  void byClass(ui.get("history-list").children[0], "experiment-delete").click();
  ui.pending(`/api/v1/experiments/${id(1000)}/deletion-preview`).reply(plan);
  await flush();
  const path = `/api/v1/deletions/${plan.plan_id}`;
  void ui.get("deletion-confirm").click();
  ui.pending(path).reply(pending);
  await flush();
  const requests = () => ui.calls.filter(call => call.url === "/api/v1/storage" || call.url.startsWith("/api/v1/experiments?")).length;
  const before = requests();
  void ui.get("deletion-confirm").click();
  ui.pending(path).reply(pending);
  await flush();
  assert.equal(requests(), before);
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

test("inconsistent comparison pages preserve the previous choices", async () => {
  const ui = await savedComparisonChoices();
  ui.state.holdHistory = true;
  const refresh = ui.get("comparison-refresh").click();
  ui.pending(`/api/v1/analyses?snapshot_id=${id(1000)}&state=succeeded&limit=21&offset=0`)
    .reply({offset: 20, items: [ui.items[0], ui.items[0]]});
  await refresh;
  assert.match(ui.get("comparison-status").textContent, /inconsistent/);
  assert.equal(ui.get("comparison-target").value, id(2));
});

test("training progress preserves the cursor for a misfiled series and stops on a permanent failure", async () => {
  const status = new Element(), document = {hidden: true, getElementById: () => status};
  const {createTrainingProgress} = await loadWorkspace({document, setTimeout, clearTimeout}, "training-progress.js");
  const calls = [], plotted = [];
  let reply = {attempt: 1, cursor: 1, has_more: false, history: {epochs: [{update: 4}]}};
  const progress = createTrainingProgress({json: async path => {
    calls.push(path);
    if (reply instanceof Error) throw reply;
    return reply;
  }}, {clear() {}, show: data => plotted.push(data)});
  await progress.poll("/progress", 1, {});
  assert.equal(calls.length, 0);
  document.hidden = false;
  await progress.poll("/progress", 1, {});
  assert.deepEqual(plotted, []);
  reply = Object.assign(new Error("No access"), {status: 403});
  await progress.poll("/progress", 1, {});
  await progress.poll("/progress", 1, {});
  assert.equal(calls.length, 2);
  assert.match(calls[1], /after=0/);
  assert.match(status.textContent, /No access/);
  reply = {attempt: 2, cursor: 1, has_more: false, history: {epochs: [{epoch: 1}]}};
  await progress.poll("/progress", 2, {});
  assert.equal(plotted.length, 1);
});

test("training names use normalized code points in the JSON editor", async () => {
  const {readTrainingRequest} = await loadWorkspace({}, "training-json.js");
  const base = {dataset_id: "d", labels_reference_set_id: "l", validation_reference_set_id: "v",
    benchmark_selection_id: "b", architecture_id: "tcn", parameters: {}, policy: {}};
  for (const display_name of ["e\u0301".repeat(120), "🚄".repeat(120)]) {
    const text = JSON.stringify({...base, display_name});
    assert.equal(readTrainingRequest(text, text).body, text);
  }
  for (const display_name of ["🚄".repeat(121), " ", "\ufefftrain", "t\u200drain"])
    assert.throws(() => readTrainingRequest(JSON.stringify({...base, display_name}), JSON.stringify(base)), /120|formatting|null/);
});

test("upload acknowledgements bind the digest, origin and ordered grid to the selected bytes", async () => {
  const {describeExport, checkExportReceipt} = await loadWorkspace({}, "export-input.js");
  const source = {source_id: "exchange", run_id: "run", snapshot_id: "revision"};
  const text = '{"schema_version":"2.1","content_sha256":"abc","source":' + JSON.stringify(source) +
    ',"time_grid":{"step_count":2},"instruments":[{"instrument_id":"A"},{"instrument_id":"B"}],"number":1.0}';
  const parsed = describeExport(text);
  const receipt = {content_sha256: "abc", source_id: "exchange", run_id: "run", source_snapshot_id: "revision",
    step_count: 2, instrument_ids: ["A", "B"]};
  assert.equal(parsed.text, text);
  checkExportReceipt(parsed, receipt, true);
  for (const change of [{content_sha256: "another digest"}, {run_id: "other"}, {source_snapshot_id: "other"}])
    assert.throws(() => checkExportReceipt(parsed, {...receipt, ...change}), /different experiment/);
  for (const change of [{step_count: 3}, {instrument_ids: ["B", "A"]}])
    assert.throws(() => checkExportReceipt(parsed, {...receipt, ...change}, true), /grid differs/);
  assert.throws(() => describeExport('{"schema_version":"2.1","instruments":{}}'), /list of instruments/);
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

test("an accepted analysis cannot change its pinned model weights on refresh", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  const path = "/api/v1/analyses/" + id(1), accepted = metadata("attempt");
  accepted.job.model.bundle_sha256 = "a".repeat(64);
  ui.pending(path).reply(accepted);
  await flush();
  ui.timers.values().next().value();
  const changed = structuredClone(accepted);
  changed.job.model.bundle_sha256 = "b".repeat(64);
  changed.job.state = "failed";
  ui.pending(path).reply(changed);
  await flush();
  assert.match(ui.get("job-guidance").textContent, /different analysis/);
  assert.equal(ui.get("job-state").textContent, "Running");
});

test("revoked chart progress clears previously displayed measurements", async () => {
  const node = new Element();
  const {createTrainingProgress} = await loadWorkspace({document: {getElementById: () => node},
    setTimeout, clearTimeout}, "training-progress.js");
  let revoked = false, displayed = false;
  const progress = createTrainingProgress({json: async () => {
    if (revoked) throw Object.assign(new Error("No access"), {status: 403});
    return {cursor: 1, attempt: 1, has_more: false, history: {epochs: [{epoch: 1}]}};
  }}, {show() { displayed = true; }, clear() { displayed = false; }});
  await progress.poll("/run", 1, {});
  assert.equal(displayed, true);
  revoked = true;
  await progress.poll("/run", 1, {});
  assert.equal(displayed, false);
  assert.match(node.textContent, /No access/);
});
