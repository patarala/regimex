"use strict";

// Run the shipped modules with a fresh document, session and request queue per test.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const root = path.resolve(__dirname, "../..");
const markup = fs.readFileSync(path.join(root, "src/regimex/web/index.html"), "utf8");
const initialSession = "/api/v1/session?include=workspace";
const session = {
  principal: {owner_id: "test-owner", role: "user"},
  csrf_token: "test-csrf",
  expires_at: "2026-01-01T04:00:30Z",
};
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
    setTimeout: (callback, delay) => {
      const id = ++timerId;
      const run = () => {
        timers.delete(id);
        return callback();
      };
      timers.set(id, Object.assign(run, {delay, at: state.now + delay}));
      return id;
    },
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
    get, calls, state, location, window, document: context.document, items, models, groups, firstPage,
    get timers() {
      return new Map([...timers].sort((a, b) => a[1].at - b[1].at));
    },
    assertOnlySessionDeadline() {
      assert.deepEqual([...timers.values()].map(callback => callback.at), [Date.parse(session.expires_at)]);
    },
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

function byClass(node, className) {
  if ((node.className || "").split(" ").includes(className)) return node;
  for (const child of node.children) {
    const match = byClass(child, className);
    if (match) return match;
  }
  return null;
}

module.exports = {
  root, markup, initialSession, session, id, flush, Element, response, loadWorkspace,
  workspace, metadata, deletionPlan, deletionReceipt, byClass,
};
