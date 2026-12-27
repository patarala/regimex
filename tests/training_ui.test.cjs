"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const {id, flush, Element, loadWorkspace} = require("./support/workspace.cjs");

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

test("a retained history link can retry a run after an access error clears its selection", async () => {
  const list = new Element(), chosen = [];
  const document = {getElementById: () => list, createElement: () => Object.assign(new Element(), {
    prepend(node) { this.children.unshift(node); }, remove() {},
  })};
  const {createTrainingHistory} = await loadWorkspace({document, clearTimeout}, "training-history.js");
  const history = createTrainingHistory({
    archive: {checkbox: () => ({node: document.createElement()})},
    runPath: key => "/training/" + key, chooseFromHistory: key => chosen.push(key),
  });
  const run = {run_id: id(1), job: {state: "queued"}, training: {architecture_id: "tcn", dataset_id: "prices"}};
  history.render(new Map([[run.run_id, run]]), "active", run.run_id);
  const link = list.children[0].children[0];
  history.markCurrent(null);
  await link.emit("click", {ctrlKey: true, preventDefault: assert.fail});
  await link.click();
  assert.deepEqual(chosen, [run.run_id]);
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
