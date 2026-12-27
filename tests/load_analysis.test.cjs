const assert = require("node:assert/strict");
const fs = require("node:fs");
const { createHash } = require("node:crypto");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const savedProfile = {result_version: "2.0", analysis: {version: "2.2"}, decoder_version: "duration-viterbi/1.0"};

async function loadClient(env = {}, file = "load_analysis.js", fixtures = {}) {
  const metrics = new Map();
  const logs = [];
  const clock = { now: () => 0 };
  const http = { expectedStatuses() {} };
  const execution = { vu: { idInTest: 1 }, scenario: { startTime: 0, iterationInTest: 0 } };
  class Metric {
    constructor(name) {
      this.values = [];
      metrics.set(name, this.values);
    }
    add(value) { this.values.push(value); }
  }

  const context = vm.createContext({
    Date: { now: () => clock.now(), parse: Date.parse }, console: { log: line => logs.push(line) },
    __ENV: { REGIMEX_LOAD_PHASE: "sustained", REGIMEX_LOAD_DURATION_SECONDS: "10",
      REGIMEX_LOAD_MODEL: "fixture-model", REGIMEX_LOAD_TOKEN: "first-token", ...env },
    open: name => fixtures[name] !== undefined ? JSON.stringify(fixtures[name]) : name.endsWith("/inputs.json") ? JSON.stringify(Object.fromEntries(
      ["anchor", "short", "long"].map(kind => [kind, {content_sha256: "ab".repeat(32), steps: 256, instruments: 0}])
    )) : JSON.stringify({ content_sha256: "ab".repeat(32), instruments: [], time_grid: { step_count: 256 },
      source: { run_id: name } }), crypto: { randomUUID: () => "fixture-key" },
  });
  const dependencies = {
    k6: { fail(message) { throw Error(message); }, sleep(seconds) { clock.advance?.(seconds * 1000); } },
    "k6/http": { default: http },
    "k6/crypto": { default: { sha256: (value, encoding) => createHash("sha256").update(value).digest(encoding) } },
    "k6/data": { SharedArray: class { constructor(_name, initialize) { return initialize(); } } },
    "k6/execution": { default: execution },
    "k6/metrics": { Counter: Metric, Trend: Metric },
  };
  const modules = new Map();
  function local(name) {
    return new vm.SourceTextModule(fs.readFileSync(path.join(__dirname, "../scripts", name), "utf8"), { context });
  }
  const client = local(file);
  await client.link(name => {
    if (!modules.has(name)) {
      if (name.startsWith("./load_")) modules.set(name, local(name));
      else {
        const exports = dependencies[name];
        modules.set(name, new vm.SyntheticModule(Object.keys(exports), function () {
          for (const [key, value] of Object.entries(exports)) this.setExport(key, value);
        }, { context }));
      }
    }
    return modules.get(name);
  });
  await client.evaluate();
  return { client: client.namespace, http, clock, metrics, execution, logs };

}

test("load requests stay on loopback for the HTTP stand and HTTPS Compose service", async () => {
  for (const [env, origin] of [
    [{}, "http://127.0.0.1:8001"],
    [{ REGIMEX_LOAD_HOST: "::1" }, "http://[::1]:8001"],
    [{ REGIMEX_LOAD_HOST: "127.12.0.3" }, "http://127.12.0.3:8001"],
    [{ REGIMEX_LOAD_SCHEME: "https" }, "https://localhost:8443"],
    [{ REGIMEX_LOAD_SCHEME: "https", REGIMEX_LOAD_PORT: "8444" }, "https://localhost:8444"],
  ]) {
    const { client, http } = await loadClient(env);
    const urls = [];
    http.request = (_method, url) => {
      urls.push(url);
      return { status: 200, json: () => [] };
    };
    client.sampleQueue();
    assert.ok(urls.length > 0);
    for (const url of urls) assert.equal(new URL(url).origin, origin);
    assert.equal(client.options.hosts.localhost, "127.0.0.1");
    assert.equal(client.options.maxRedirects, 0);
  }
  await assert.rejects(loadClient({ REGIMEX_LOAD_SCHEME: "ftp" }), /must be http or https/);
});

test("the client requires an explicit immutable model before setup", async () => {
  for (const model of [undefined, "", "active"]) {
    await assert.rejects(loadClient({ REGIMEX_LOAD_MODEL: model }), /REGIMEX_LOAD_MODEL/);
  }
});

test("the serial executor allows every scheduled job its result deadline", async () => {
  const parameters = {REGIMEX_LOAD_PHASE: "serial", REGIMEX_LOAD_JOBS: "4", REGIMEX_LOAD_CLIENTS: "1"};
  const {client} = await loadClient(parameters);
  const serial = client.options.scenarios.analyses;
  assert.equal(serial.vus, 1);
  assert.match(serial.maxDuration, /^\d+s$/);
  assert.ok(parseInt(serial.maxDuration) >= 4 * 180);
  await assert.rejects(loadClient({...parameters, REGIMEX_LOAD_CLIENTS: "5"}), /REGIMEX_LOAD_CLIENTS/);
});

test("a terminal status received after the deadline does not start a download", async () => {
  const {client, http, clock} = await loadClient();
  const hash = "ab".repeat(32), snapshot = {id: "snapshot", digest: hash};
  const job = {kind: "analysis", resource_id: "analysis", operation_id: "job", state: "queued",
    model: {model_version_id: "fixture-model", bundle_sha256: hash, inference_policy_sha256: hash},
    created_at: "2026-01-01T00:00:00Z", launch_source: {channel: "api", command: null}};
  const view = {analysis_id: "analysis", snapshot_id: snapshot.id, snapshot_sha256: hash, job};
  let now = 0;
  clock.now = () => now;
  http.request = (method, url) => {
    if (method === "POST") return {status: 202, json: () => view};
    assert.ok(!url.endsWith("/result"), "the download must not begin outside its deadline");
    now = 180000;
    return {status: 200, json: () => ({...view, report_available: true, result_available: true, job: {...job, state: "succeeded"}})};
  };
  assert.throws(() => client.default([snapshot]), /timed out/);
});

test("sustained queue thresholds require completed polls in both intake halves and after drain", async () => {
  const { client, http, clock, metrics } = await loadClient();
  let time = 0;
  let responseTime = 0;
  clock.now = () => time;
  http.request = () => {
    time = responseTime;
    return { status: 200, json: () => ["queued"] };
  };
  for (responseTime of [4999, 5000, 10000]) client.sampleQueue();
  assert.deepEqual(metrics.get("analysis_queue_first_half_samples"), [1]);
  assert.deepEqual(metrics.get("analysis_queue_second_half_samples"), [1]);
  assert.deepEqual(metrics.get("analysis_queued_first_half"), [1]);
  assert.deepEqual(metrics.get("analysis_queued_second_half"), [1]);
  for (const half of ["first", "second"]) {
    assert.equal(client.options.thresholds[`analysis_queue_${half}_half_samples`][0], "count>0");
  }
  http.request = () => ({ status: 200, json: () => null });
  assert.throws(() => client.teardown(), /Missing analysis list/);
  assert.deepEqual(metrics.get("analysis_after_drain_samples"), []);
  http.request = () => ({ status: 200, json: () => [] });
  client.teardown();
  assert.deepEqual(metrics.get("analysis_active_after_drain"), [0]);
  assert.deepEqual(metrics.get("analysis_after_drain_samples"), [1]);
  assert.equal(client.options.thresholds.analysis_after_drain_samples[0], "count==1");
});

test("a verified result needs the resolved model and a complete classification on every input bin", async () => {
  const { client, http, metrics } = await loadClient({
    REGIMEX_LOAD_EXPECTED_BUNDLE_SHA256: "12".repeat(32),
    REGIMEX_LOAD_EXPECTED_POLICY_SHA256: "34".repeat(32),
    REGIMEX_LOAD_EXPECTED_RUNTIME: JSON.stringify({threads: 2, device: "cpu"}),
  });
  const instrument = { instrument_id: "ETH/USD", base_asset: "ETH", quote_asset: "USD",
    initial_price: 100, units: { price_unit: "quote_asset_per_base_asset", volume_unit: "base_asset",
      price_decimal_places: 2, volume_decimal_places: 4 } };
  const snapshot = { id: "snapshot", digest: "ab".repeat(32), grid: { step_count: 2, origin: -0 },
    source: { source_id: "exchange", source_version: "1", configuration_id: "config", run_id: "run-1",
      snapshot_id: "close", state_revision: "1", run_status: "completed", consistency: "atomic_completed_snapshot" },
    instruments: [instrument], latest: null };
  const interval = { instrument_id: "ETH/USD", start: 0, stop: 2, status: "observed", direction: "sideways" };
  const valid = {
    ...savedProfile, analysis_id: "analysis", snapshot_id: snapshot.id, snapshot_sha256: snapshot.digest,
    model: { model_version_id: "fixture-model", bundle_sha256: "12".repeat(32), inference_policy_sha256: "34".repeat(32) },
    inference_runtime: {device: "cpu", threads: 2},
    time_grid: snapshot.grid, source: Object.fromEntries(Object.entries(snapshot.source).reverse()),
    class_names: ["sideways", "growth", "decline"],
    instruments: [{ ...instrument }],
    sequences: [{ instrument_id: "ETH/USD", probabilities: [[1, 0, 0], [0.5, 0.2, 0.3]], intervals: [interval] }],
  };
  const apiSource = { channel: "api", command: null };
  function verify(result, intakeSource = apiSource, pollSource = apiSource, changeView = () => {}) {
    http.request = (method, url) => {
      if (url.endsWith("/result")) return { status: 200, json: () => result };
      const intake = method === "POST";
      const job = { kind: "analysis", resource_id: "analysis", operation_id: "job", model: { ...result.model }, created_at: "2026-01-01T00:00:00Z",
        state: intake ? "queued" : "succeeded", launch_source: intake ? intakeSource : pollSource };
      const view = { analysis_id: "analysis", snapshot_id: snapshot.id, snapshot_sha256: snapshot.digest,
        source_id: "exchange", run_id: "run-1", source_snapshot_id: "close",
        instrument_ids: ["ETH/USD"], step_count: 2, report_available: !intake, result_available: !intake, job };
      changeView(view, intake);
      return { status: intake ? 202 : 200, json: () => view };
    };
    client.default([snapshot]);
  }
  const classifications = [
    ["observed", "sideways"], ["observed", "growth"], ["observed", "decline"],
    ["no_trades", null], ["insufficient_data", null],
  ];
  for (const [status, direction] of classifications) {
    const result = structuredClone(valid);
    Object.assign(result.sequences[0].intervals[0], { status, direction });
    verify(result);
  }
  const invalid = [
    result => { result.inference_runtime.threads = 3; },
    result => { delete result.model.bundle_sha256; },
    result => { result.model.inference_policy_sha256 = "invalid"; },
    result => { result.model.bundle_sha256 = "aa".repeat(32); },
    result => { result.model.inference_policy_sha256 = "aa".repeat(32); },
    result => { result.result_version = "1"; },
    result => { result.statistics_version = null; },
    result => { result.statistics_version = "2.0"; },
    result => { delete result.analysis; },
    result => { result.analysis.version = "2.3"; },
    result => { result.decoder_version = "unknown"; },
    result => { result.class_names.reverse(); },
    result => { delete result.source; },
    result => { result.source.run_id = "another-run"; },
    result => { result.source.state_revision = "2"; },
    result => { result.time_grid.origin = 0; },
    result => { result.instruments[0].quote_asset = "EUR"; },
    result => { result.instruments[0].units.price_decimal_places = 8; },
    result => { result.instruments[0].instrument_id = "other"; },
    result => { result.sequences[0].probabilities = "xx"; },
    result => { result.sequences[0].probabilities[0] = [0.5, 0.5]; },
    result => { result.sequences[0].probabilities[0] = [1, -0.1, 0.1]; },
    result => { result.sequences[0].probabilities[0] = [NaN, 0, 0]; },
    result => { result.sequences[0].probabilities[0] = [0.3, 0.3, 0.3]; },
    result => { result.sequences[0].intervals[0].start = 1; },
    result => { result.sequences[0].intervals[0].stop = 1; },
    result => { result.sequences[0].intervals[0].instrument_id = "other"; },
  ];
  for (const corrupt of invalid) {
    const result = structuredClone(valid);
    corrupt(result);
    assert.throws(() => verify(result));
  }
  const invalidClassifications = [
    {}, { direction: "growth" }, { status: "missing", direction: null },
    { status: "observed", direction: null }, { status: "observed", direction: "unknown" },
    { status: "no_trades", direction: "growth" }, { status: "insufficient_data" },
  ];
  for (const classification of invalidClassifications) {
    const result = structuredClone(valid);
    result.sequences[0].intervals = [{ instrument_id: "ETH/USD", start: 0, stop: 2, ...classification }];
    assert.throws(() => verify(result), /interval/);
  }
  const invalidSources = [null, { channel: "web", command: null }, { channel: "api", command: "regimex" }];
  for (const source of invalidSources) {
    assert.throws(() => verify(valid, source, apiSource), /launch source/);
    assert.throws(() => verify(valid, apiSource, source), /launch source/);
  }
  const changes = [
    (view, intake) => { if (intake) view.report_available = true; },
    (view, intake) => { if (!intake) view.run_id = "wrong-run"; },
    (view, intake) => { if (!intake) view.instrument_ids = []; },
    (view, intake) => { if (intake) view.step_count = 1; },
    (view, intake) => { if (intake) view.job.resource_id = "another-analysis"; },
    (view, intake) => { if (!intake) view.job.kind = "training"; },
    (view, intake) => { if (intake) view.snapshot_sha256 = "ff".repeat(32); },
    (view, intake) => { if (intake) delete view.job.operation_id; },
    (view, intake) => { if (!intake) view.job.operation_id = "another-job"; },
    (view, intake) => { if (!intake) view.snapshot_id = "another-snapshot"; },
    (view, intake) => { if (!intake) view.snapshot_sha256 = "ff".repeat(32); },
    (view, intake) => { if (!intake) view.job.model.model_version_id = "another-model"; },
    (view, intake) => { if (!intake) view.job.model.bundle_sha256 = "ff".repeat(32); },
    (view, intake) => { if (!intake) view.job.model.inference_policy_sha256 = "ff".repeat(32); },
  ];
  for (const change of changes) {
    assert.throws(() => verify(valid, apiSource, apiSource, change), /[Ss]ubmission|[Ss]tatus/);
  }
  assert.deepEqual(metrics.get("analyses_verified"), classifications.map(() => 1));
  assert.equal(metrics.get("analyses_failed").length,
    invalid.length + invalidClassifications.length + 2 * invalidSources.length + changes.length);
  verify({...valid, statistics_version: "1.0"});
  verify({...valid, analysis: {version: "2.3"}, decoder_version: "duration-viterbi/1.1"});
  snapshot.latest = {id: "previous", time: {millis: Date.parse("2026-01-01T00:00:00Z"), micros: 123}};
  const submittedAt = fraction => verify(valid, apiSource, apiSource, view => {
    view.job.created_at = `2026-01-01T00:00:00.000${fraction}Z`;
  });
  submittedAt("124");
  submittedAt("123");
  assert.throws(() => submittedAt("122"), /predates/);
  snapshot.latest.id = "analysis";
  assert.throws(() => submittedAt("123"), /existing analysis/);
});

test("only HTTPS may carry a token to a named load balancer", async () => {
  const {client, http} = await loadClient({ REGIMEX_LOAD_SCHEME: "https",
    REGIMEX_LOAD_HOST: "test.example.org", REGIMEX_LOAD_PORT: "443" });
  http.request = (_method, url) => {
    assert.equal(new URL(url).origin, "https://test.example.org");
    return { status: 200, json: () => [] };
  };
  client.sampleQueue();
  await assert.rejects(loadClient({ REGIMEX_LOAD_HOST: "test.example.org" }), /requires HTTPS/);
  for (const host of ["wrong:9443", "user@test.example.org", "a.example/x", "a.\nb"]) {
    await assert.rejects(loadClient({ REGIMEX_LOAD_SCHEME: "https", REGIMEX_LOAD_HOST: host }), /hostname/);
  }
});

function testJourney(name, values = {}) {
  return loadClient({ REGIMEX_LOAD_JOURNEY: name, REGIMEX_LOAD_TOKEN: "test-first",
    REGIMEX_LOAD_SECOND_TOKEN: "test-second", ...values }, "load_journeys.js");
}

test("burst records refusals and checks admitted jobs after submission and polling failures", async () => {
  const {client, http, metrics} = await testJourney("burst", {REGIMEX_LOAD_BURST_PER_OWNER: "2"});
  const model = {model_version_id: "fixture-model", bundle_sha256: "ab".repeat(32),
    inference_policy_sha256: "cd".repeat(32)};
  const state = Object.fromEntries(["first", "second"].map(owner => [owner, {
    anchor: {owner, kind: "anchor", id: owner, digest: "ef".repeat(32),
      source: {run_id: "burst"}, grid: {step_count: 1}, instruments: []},
  }]));
  const admitted = new Map();
  http.batch = requests => requests.map((request, index) => {
    if (index === 0) return {status: 500};
    if (index === 2) return {status: 429, json: () => "capacity_limit"};
    const snapshot = state[request.params.tags.owner].anchor;
    const id = "job-" + index;
    const view = {analysis_id: id, snapshot_id: snapshot.id, snapshot_sha256: snapshot.digest,
      run_id: "burst", step_count: 1, instrument_ids: [],
      job: {kind: "analysis", resource_id: id, operation_id: id, state: "queued", model, launch_source: {channel: "api", command: null}}};
    admitted.set(id, view);
    return {status: 202, json: () => view};
  });
  const polled = [];
  http.request = (_method, url, _body, {tags: {name, owner}}) => {
    const id = new URL(url).pathname.split("/")[4];
    const view = admitted.get(id);
    if (name === "poll analysis") {
      polled.push(id);
      return {status: 200, json: () => ({...view, report_available: id !== "job-1", result_available: id !== "job-1",
        job: {...view.job, state: id === "job-1" ? "failed" : "succeeded"}})};
    }
    assert.equal(name, "download result");
    const {source, grid, instruments} = state[owner].anchor;
    return {status: 200, json: () => ({...view, ...savedProfile, model,
      class_names: ["sideways", "growth", "decline"], source, time_grid: grid, instruments, sequences: []})};
  };
  assert.throws(() => client.default(state), /HTTP 500[\s\S]*job-1: Unexpected analysis state failed/);
  assert.deepEqual(polled, ["job-1", "job-3"]);
  assert.deepEqual(metrics.get("journey_jobs_requested"), [2, 2]);
  assert.deepEqual(metrics.get("journey_jobs_accepted"), [1, 1]);
  assert.deepEqual(metrics.get("journey_capacity_refusals"), [1]);
  assert.deepEqual(metrics.get("journey_results_verified"), [1]);
  assert.deepEqual(metrics.get("journeys_verified"), []);
});

test("journey deadlines include the terminal poll and the result download", async () => {
  for (const [pollEnd, downloadEnd, expectedDownloads] of [
    [189900, 197900, 0], [179950, 187950, 1], [180000, 180000, 2],
  ]) {
    const {client, http, clock, metrics} = await testJourney("browse", {REGIMEX_LOAD_DIR: "inputs"});
    let now = 0, downloads = 0;
    clock.now = () => now;
    const digest = "ab".repeat(32);
    const model = {model_version_id: "fixture-model", bundle_sha256: "cd".repeat(32), inference_policy_sha256: "ef".repeat(32)};
    http.request = (_method, _url, _body, {tags: {name, owner}}) => {
      const id = "job-" + owner;
      const snapshot = "snapshot-" + owner;
      const view = {analysis_id: id, snapshot_id: snapshot, snapshot_sha256: digest,
        run_id: "inputs/anchor.json", step_count: 256, instrument_ids: [],
        job: {kind: "analysis", resource_id: id, operation_id: id, model, launch_source: {channel: "api", command: null}}};
      switch (name) {
        case "active analyses":
          return {status: 200, json: () => []};
        case "upload snapshot":
          return {status: 201, timings: {duration: 1}, json: () => ({snapshot_id: snapshot, content_sha256: digest})};
        case "submit analysis":
          return {status: 202, json: () => view};
        case "poll analysis":
          if (owner === "first" && now < 179900) {
            now = Math.min(179900, now + 10000);
            view.job.state = "running";
          } else if (owner === "second" && !downloads) {
            view.job.state = "running";
          } else {
            if (owner === "first") now = pollEnd;
            view.job.state = "succeeded";
            view.report_available = view.result_available = true;
          }
          return {status: 200, json: () => view};
        case "download result":
          downloads++;
          now = downloadEnd;
          return {status: 200, json: () => ({
            ...view, ...savedProfile, model, class_names: ["sideways", "growth", "decline"],
            source: {run_id: "inputs/anchor.json"}, time_grid: {step_count: 256}, instruments: [], sequences: [],
          })};
        default: assert.fail(name);
      }
    };
    if (downloadEnd > 180000) {
      assert.throws(() => client.setup(), /deadline/);
      assert.deepEqual(metrics.get("journey_results_verified"), [0]);
      assert.deepEqual(metrics.get("journey_submit_to_result_ms"), []);
    } else {
      client.setup();
      assert.deepEqual(metrics.get("journey_results_verified"), [0, 1, 1]);
      assert.deepEqual(metrics.get("journey_submit_to_result_ms"), [180000, 180000]);
    }
    assert.equal(downloads, expectedDownloads);
  }
});

test("browse setup verifies the first owner's job after the second submission fails", async () => {
  const {client, http, metrics} = await testJourney("browse", {REGIMEX_LOAD_DIR: "inputs"});
  const digest = "ab".repeat(32);
  const model = {model_version_id: "fixture-model", bundle_sha256: digest, inference_policy_sha256: digest};
  const view = {analysis_id: "analysis-1", snapshot_id: "first", snapshot_sha256: digest,
    run_id: "inputs/anchor.json", step_count: 256, instrument_ids: [],
    job: {kind: "analysis", resource_id: "analysis-1", operation_id: "op-1", model, state: "queued", launch_source: {channel: "api", command: null}}};
  http.request = (_method, _url, _body, {tags: {name, owner}}) => {
    switch (name) {
      case "active analyses": return {status: 200, json: () => []};
      case "upload snapshot": return {status: 201, timings: {duration: 1},
        json: () => ({snapshot_id: owner, content_sha256: digest})};
      case "submit analysis": return owner === "first" ? {status: 202, json: () => view} : {status: 500};
      case "poll analysis": return {status: 200, json: () => ({...view, report_available: true, result_available: true,
        job: {...view.job, state: "succeeded"}})};
      case "download result": return {status: 200, json: () => ({...view, ...savedProfile, model,
        class_names: ["sideways", "growth", "decline"], source: {run_id: "inputs/anchor.json"},
        time_grid: {step_count: 256}, instruments: [], sequences: []})};
      default: assert.fail(name);
    }
  };
  assert.throws(() => client.setup(), /second returned HTTP 500/);
  assert.deepEqual(metrics.get("journey_jobs_accepted"), [0, 1]);
  assert.deepEqual(metrics.get("journey_results_verified"), [0, 1]);
});

test("two-owner journeys require distinct owners even when the tokens differ", async () => {
  await assert.rejects(testJourney("contention", {REGIMEX_LOAD_SECOND_TOKEN: "test-first"}), /distinct|different/);
  const { client, http } = await testJourney("contention");
  let uploads = 0;
  http.request = (method, url, _body, params) => {
    if (method === "GET") return { status: 200, json: field => field === "items" ? [] : null };
    assert.ok(url.endsWith("/snapshots"));
    assert.equal(params.headers.Authorization, uploads++ === 0 ? "Bearer test-first" : "Bearer test-second");
    return { status: 201, timings: { duration: 1 }, json: () => ({ snapshot_id: "same-snapshot", content_sha256: "ab".repeat(32) }) };
  };
  assert.throws(() => client.setup(), /same owner/);
  assert.equal(uploads, 2);
});

test("a retry must return the original analysis and operation even with two HTTP 202s", async () => {
  const { client, http } = await testJourney("replay");
  const snap = { owner: "first", id: "first-anchor", kind: "anchor", digest: "ab".repeat(32) };
  http.request = method => method === "GET" ? {status: 200, json: () => []} :
    {status: 201, timings: {duration: 1}, json: () => ({snapshot_id: snap.id, content_sha256: snap.digest})};
  http.batch = requests => {
    assert.equal(requests.length, 2);
    assert.equal(requests[0].params.headers["Idempotency-Key"], requests[1].params.headers["Idempotency-Key"]);
    return requests.map((_, index) => ({ status: 202, json: () => ({
      analysis_id: "same", snapshot_id: snap.id, snapshot_sha256: snap.digest,
      job: { kind: "analysis", resource_id: "same", operation_id: String(index), launch_source: { channel: "api", command: null },
        model: {model_version_id:"fixture-model",bundle_sha256:"cd".repeat(32),inference_policy_sha256:"ef".repeat(32)} },
    }) }));
  };
  assert.throws(() => client.default({ first: { anchor: snap }, second: {anchor:{...snap, owner:"second"}} }), /distinct operations/);
});

test("a journey thresholds all iterations and checks both owners after drain", async () => {
  const {client, http, metrics} = await testJourney("browse");
  assert.deepEqual(Array.from(client.options.thresholds.journeys_verified), ["count==12"]);
  assert.deepEqual(Array.from(client.options.thresholds.idle_owners_after_journey), ["count==2"]);
  http.request = (_method, _url, _body, params) => ({ status:200, json: () => params.tags.owner === "second" ? ["pending"] : [] });
  assert.throws(() => client.teardown(), /second still has active jobs/);
  assert.deepEqual(metrics.get("idle_owners_after_journey"), [1]);
});

test("concurrent uploads verify distinct owner/fixture IDs and stable IDs on replay", async () => {
  for (const corrupt of ["snapshot_id", "content_sha256"]) {
    const {client, http} = await testJourney("uploads");
    let batches = 0;
    http.batch = requests => {
      assert.equal(requests.length, 4);
      assert.deepEqual(Array.from(requests, r => r.params.tags.owner), ["first","first","second","second"]);
      batches++;
      return requests.map((_, i) => {
        const saved = {snapshot_id: String(i), content_sha256: "ab".repeat(32)};
        if (batches === 2 && i === 3) saved[corrupt] = "incorrect-replay";
        return {status: 201, timings: {duration: 4}, json: () => saved};
      });
    };
    assert.throws(() => client.default({}), /Repeated upload changed snapshot identity/);
    assert.equal(batches, 2);
  }
});

async function workspaceFixture(duration = 45, reload = false) {
  const sha256 = value => createHash("sha256").update(value).digest("hex");
  const digest = "ab".repeat(32);
  const input = {
    content_sha256: digest, time_grid: { step_count: 2 },
    instruments: [{ instrument_id: "ETH/USD" }], source: { source_id: "feed", run_id: "run", snapshot_id: "item" },
    observations: [{ instrument_id: "ETH/USD", step: 0, trade_count: null }, { instrument_id: "ETH/USD", step: 1, trade_count: 0 }],
  };
  const id = (i, n) => `00000000-0000-4000-8000-${String(i * 5 + n).padStart(12, "0")}`;
  const sessions = Array.from({ length: 100 }, (_, i) => ({
    owner: `workspace-${i}`, cookie: `session=${i}`, csrf: `csrf${i}`, expires_at: "2026-03-01T10:01:00Z",
    snapshot: id(i, 0), analysis: id(i, 1), operation: id(i, 2),
  }));
  const assets = {
    "index.html": '<script src="/assets/app.js"></script><link rel="stylesheet" href="/assets/app.css">' +
      '<link rel="modulepreload" href="/assets/ui.js">',
    "app.js": 'import {$, view} from "./ui.js";\nconst training = () => import("./training.js");',
    "app.css": "body {}",
    "ui.js": 'export {\n  $, view\n} from "./views.js";\nexport * from "./colors.js";',
    "views.js": "export const $ = 1, view = 2;", "colors.js": "export const accent = 3;",
    "analysis-workspace.js": 'import { view } from "./ui.js";\nimport "./plotly-cache.js";',
    "plotly-cache.js": 'export const cache = true;',
    "plotly.min.js": "plotly",
  };
  const digests = Object.fromEntries(Object.entries(assets).map(([name, text]) => [name, sha256(text)]));
  const sri = source => "sha256-" + createHash("sha256").update(source).digest("base64");
  const integrity = sri(assets["plotly.min.js"]);
  const runtime = "/assets/plotly/" + digests["plotly.min.js"] + ".js";
  const { client, clock, http, metrics, execution, logs } = await loadClient({
    REGIMEX_LOAD_ASSETS: "digests", REGIMEX_LOAD_SESSIONS: "sessions", REGIMEX_LOAD_INPUT: "input",
    REGIMEX_LOAD_DURATION_SECONDS: String(duration), REGIMEX_LOAD_PLOTLY_INTEGRITY: integrity,
    REGIMEX_LOAD_RELOAD_API: reload ? "1" : "0",
    REGIMEX_LOAD_EXPECTED_BUNDLE_SHA256: digest, REGIMEX_LOAD_EXPECTED_POLICY_SHA256: digest,
  }, "load_workspace.js", { sessions, input, digests });
  const model = { model_version_id: "fixture-model", bundle_sha256: digest, inference_policy_sha256: digest };
  const files = [], batches = [];
  let user = sessions[0], newlySubmitted, submitted, now, mutate = () => {};
  clock.now = () => now;
  clock.advance = ms => { now += ms; };
  const view = analysis => ({
    analysis_id: analysis, snapshot_id: user.snapshot, snapshot_sha256: digest,
    source_id: "feed", run_id: "run", source_snapshot_id: "item", instrument_ids: ["ETH/USD"], step_count: 2,
    job: { resource_id: analysis, operation_id: analysis === user.analysis ? user.operation : newlySubmitted.operation,
      kind: "analysis", state: "succeeded", model, launch_source: { channel: "web", command: null } },
    result_available: true, report_available: true,
  });
  const result = analysis => ({
    ...savedProfile, analysis_id: analysis, snapshot_id: user.snapshot, snapshot_sha256: digest, model,
    class_names: ["sideways", "growth", "decline"], time_grid: input.time_grid, instruments: input.instruments,
    source: input.source, sequences: [{ instrument_id: "ETH/USD", probabilities: [[1, 0, 0], [1, 0, 0]],
      intervals: [{ instrument_id: "ETH/USD", start: 0, stop: 2, status: "observed", direction: "sideways" }] }],
  });
  function preview(analysis) {
    const {sequences, ...header} = result(analysis);
    const data = {
      export: input, report: { result_sha256: sha256(JSON.stringify(result(analysis))) }, result: header,
      observation_fields: ["step", "trade_count"], observations: [[0, 0, null], [0, 1, 0]],
      sequences: [{ ...sequences[0], intervals: [{ start: 0, stop: 2, status: "observed", direction: "sideways" }] }],
    };
    mutate("chart", data);
    const payload = JSON.stringify(data), script = "render();";
    const policy = [integrity, sri(payload), sri(script)].map(value => `&#x27;${value}&#x27;`).join(" ");
    return `<!doctype html><html><title>Regimex analysis ${analysis}</title>` +
      `<meta http-equiv="Content-Security-Policy" content="script-src ${policy}">` +
      `<template id="plotly-runtime"><script src="${runtime}" integrity="${integrity}" crossorigin="anonymous"></script></template>` +
      `<script id="analysis-data" type="application/json">${payload}</script><script>${script}</script></html>`;
  }
  function file(name) {
    files.push(name);
    const mime = name.endsWith(".html") ? "text/html" : name.endsWith(".css") ? "text/css" : "text/javascript";
    const response = { status: 200, headers: {
      "Content-Type": mime, "Access-Control-Allow-Origin": "*", "Content-Encoding": "gzip", "Content-Length": "37",
    }, body: assets[name] };
    mutate(name, response);
    return response;
  }
  http.get = (url, options) => {
    assert.equal(options.headers["Accept-Encoding"], "gzip");
    if (url.endsWith(runtime)) {
      assert.equal(options.responseType, "binary");
      assert.equal(options.headers.Cookie, undefined);
      return file("plotly.min.js");
    }
    assert.equal(url, "http://127.0.0.1:8001/");
    return {
      ...file("index.html"),
      html: () => ({ find: selector => ({ each: visit => {
        const name = {
          "script[src]": "app.js",
          'link[rel="stylesheet"]': "app.css",
          'link[rel="modulepreload"]': "ui.js",
        }[selector];
        assert.ok(name, selector);
        visit(0, { getAttribute: () => "/assets/" + name });
      } }) }),
    };
  };
  http.batch = requests => {
    batches.push(Array.from(requests, request => request.url.split("/").pop()));
    return requests.map(({ url, params }) => {
      assert.equal(params.headers["Accept-Encoding"], "gzip");
      return file(url.split("/").pop());
    });
  };
  http.request = (method, url, body, options) => {
    assert.equal(options.headers.Cookie, user.cookie);
    const name = options.tags.name;
    const analysis = url.split("/analyses/")[1]?.split("/")[0];
    const headers = { "Content-Type": name === "preview" ? "text/html; charset=utf-8" : "application/json" };
    let value;
    if (method === "POST") {
      assert.equal(options.headers["X-CSRF-Token"], user.csrf);
      assert.equal(options.headers.Origin, "http://127.0.0.1:8001");
      assert.deepEqual(JSON.parse(body), { snapshot_id: user.snapshot, model_version_id: "fixture-model" });
      submitted = true;
      value = view(newlySubmitted.analysis);
    } else if (url.endsWith("/service-status")) value = { state: "busy" };
    else if (url.endsWith("/session?include=workspace") || url.includes("/experiments?")) {
      const count = submitted ? 2 : 1;
      value = { items: [{ snapshot_id: user.snapshot, source_id: "feed", run_id: "run", step_count: 2, instrument_ids: ["ETH/USD"],
        analysis_count: count, successful_analysis_count: count, matching_analysis_count: count,
        latest_analysis: view(submitted ? newlySubmitted.analysis : user.analysis) }] };
      if (url.endsWith("/session?include=workspace")) {
        assert.equal(name, "workspace");
        headers["Cache-Control"] = "private, no-store";
        value = {
          principal: { owner_id: user.owner, role: "user" }, csrf_token: user.csrf, expires_at: user.expires_at,
          workspace: {
            experiments: value, storage: { used_bytes: 420 }, deletions: { items: [] },
            models: { active_model_version_id: "fixture-model", items: [model] },
          },
        };
      }
    } else if (url.includes("/analyses?")) {
      assert.equal(new URL(url).searchParams.get("snapshot_id"), user.snapshot);
      value = { items: [view(user.analysis)] };
      if (submitted) value.items.unshift(view(newlySubmitted.analysis));
    } else if (url.endsWith("/result")) {
      value = result(analysis);
      headers["Content-Disposition"] = `attachment; filename="${analysis}.json"`;
    } else if (url.endsWith("/report/preview")) value = preview(analysis);
    else value = view(analysis);
    const response = { status: method === "GET" ? 200 : 202, headers, timings: { duration: 1 }, json: () => value };
    mutate(name, value, response, newlySubmitted);
    response.body = name === "preview" ? value : JSON.stringify(value);
    if (name === "preview") mutate("html", response);
    return response;
  };
  now = 0;
  const reference = client.setup();
  assert.deepEqual(files, []);
  assert.deepEqual(metrics.get("workspace_read_ms"), []);
  function run(index, change = () => {}) {
    user = sessions[index];
    newlySubmitted = { analysis: id(index, 3), operation: id(index, 4) };
    execution.vu.idInTest = index + 1;
    now = 0;
    submitted = false;
    mutate = change;
    client.default(reference);
    return now - (1500 + index * 15);
  }
  return { client, clock, metrics, files, batches, run, logs };
}

test("the initial batch includes both module hints and imports reuse them", async () => {
  const { batches, run } = await workspaceFixture();
  run(0, (name, response) => {
    if (name === "index.html") response.headers.Link = "</assets/analysis-workspace.js>; rel=modulepreload";
  });
  assert.deepEqual(batches, [
    ["app.js", "app.css", "ui.js", "analysis-workspace.js"],
    ["views.js", "colors.js", "plotly-cache.js"],
  ]);
});

test("without an HTTP preload the section loads after the initial batch", async () => {
  const { batches, run } = await workspaceFixture();
  run(0);
  assert.deepEqual(batches, [
    ["app.js", "app.css", "ui.js"], ["views.js", "colors.js"],
    ["analysis-workspace.js"], ["plotly-cache.js"],
  ]);
});

test("the first signed-in user signals one API reload after a third of the visit window", async () => {
  const { run, clock, logs } = await workspaceFixture(30, true);
  let firstSeen;
  run(0, () => {
    if (logs.length) firstSeen ??= clock.now();
  });
  run(1);
  assert.equal(firstSeen, 13_500);
  assert.deepEqual(logs.filter(line => line.startsWith("REGIMEX_API_RELOAD ")), ["REGIMEX_API_RELOAD 31500"]);
});

test("100 browser sessions each have an independent Plotly cache for their reports", async () => {
  const { client, metrics, files, run, logs } = await workspaceFixture();
  assert.equal(client.options.scenarios.workspace.vus, 100);
  assert.deepEqual(Array.from(client.options.thresholds.workspace_new_results_verified), ["count==10"]);
  assert.deepEqual(Array.from(client.options.thresholds["workspace_read_ms{name:preview}"]), ["p(95)<1000"]);
  assert.deepEqual(Array.from(client.options.thresholds["workspace_read_ms{name:workspace}"]), ["p(95)<1000"]);
  let restores = 0;
  for (let i = 0; i < 100; i++) assert.equal(run(i, name => {
    if (name === "workspace") restores++;
  }), 45_000);
  assert.equal(restores, 100);
  assert.deepEqual(files.slice(0, 9), [
    "index.html", "app.js", "app.css", "ui.js", "views.js", "colors.js", "analysis-workspace.js", "plotly-cache.js", "plotly.min.js",
  ]);
  assert.equal(files.filter(name => name === "index.html").length, 100);
  assert.equal(files.filter(name => name === "plotly.min.js").length, 100);
  assert.equal(metrics.get("workspace_first_preview_ms").length, 100);
  assert.equal(metrics.get("workspace_plotly_downloads").length, 100);
  assert.equal(metrics.get("workspace_asset_requests").length, files.length);
  assert.equal(metrics.get("workspace_asset_bytes").reduce((a, b) => a + b), 37 * files.length);
  for (const [metric, count] of [["users_completed", 100], ["new_results_verified", 10], ["previews_verified", 110],
      ["visits_completed", 3000]]) {
    assert.equal(metrics.get("workspace_" + metric).reduce((a, b) => a + b), count);
  }
  assert.equal(logs.length, 100);
  logs.forEach((line, index) => {
    assert.match(line, /^REGIMEX_WORKSPACE /);
    const record = JSON.parse(line.slice("REGIMEX_WORKSPACE ".length));
    assert.deepEqual(Object.keys(record), index % 10 ? ["index", "reads"] : ["index", "reads", "analysis", "operation"]);
    assert.equal(record.index, index);
    assert.equal(record.reads, 30);
  });
});

test("inconsistent status, history, result and preview responses cannot complete a workspace visit", async () => {
  const { run, logs } = await workspaceFixture();
  for (const [target, change, reason] of [
    ["ui.js", file => { file.body = "wrong bytes"; }, /unexpected ui.js/],
    ["app.js", file => { delete file.headers["Content-Encoding"]; }, /Expected gzip/],
    ["index.html", file => { file.headers.Link = "</assets/training.js>; rel=modulepreload"; }, /Unexpected workspace preload/],
    ["ui.js", file => { file.headers["Content-Length"] = "0"; }, /transfer size/],
    ["submit", (_, response) => { response.status = 503; }, /HTTP 503/],
    ["status", value => { value.report_available = false; }, /outputs disagree/],
    ["history", value => { value.items[0].analysis_id = "another-owner"; }, /Status differs/],
    ["history", value => { value.items[0].job.state = "failed"; value.items[0].result_available = value.items[0].report_available = false; }, /state/],
    ["experiments", value => { value.items[0].latest_analysis.job.operation_id = "wrong"; }, /Status differs/],
    ["experiments", value => { value.items[0].successful_analysis_count = 0; }, /experiment list/],
    ["workspace", value => { value.principal.owner_id = "another-owner"; }, /different owner/],
    ["workspace", value => { value.csrf_token = "unknown"; }, /different owner/],
    ["workspace", value => { value.expires_at = "2026-03-01T10:10:00Z"; }, /expiry/],
    ["workspace", (_, response) => { delete response.headers["Cache-Control"]; }, /privacy/],
    ["workspace", (_, response) => { response.headers["Set-Cookie"] = "changed"; }, /privacy/],
    ["workspace", value => { delete value.workspace; }, /Missing workspace/],
    ["workspace", value => { value.workspace = null; }, /Missing workspace/],
    ["workspace", value => { value.workspace.experiments.items[0].snapshot_id = "another-owner"; }, /experiment list/],
    ["workspace", value => { value.workspace.storage.used_bytes = 0; }, /Cold workspace/],
    ["workspace", value => { value.workspace.deletions.items.push({}); }, /Cold workspace/],
    ["workspace", value => { value.workspace.models.active_model_version_id = "unknown"; }, /Cold workspace/],
    ["result", value => { value.analysis_id = "different"; }, /different submission/],
    ["result", value => { value.sequences[0].probabilities[0] = [0, 0, 1]; }, /prepared reference/],
    ["result", (value, _, current) => {
      if (value.analysis_id === current.analysis) value.sequences[0].intervals[0].direction = "growth";
    }, /prepared reference/],
    ["preview", (_, response) => { response.status = 404; }, /HTTP 404/],
    ["html", response => { response.body = response.body.replace("render();", "broken();"); }, /preview policy/],
    ["html", response => { response.body = response.body.replace("integrity=", "missing="); }, /unexpected report preview/],
    ["html", response => { response.body = response.body.replace('id="plotly-runtime"', ""); }, /unexpected report preview/],
    ["chart", data => { data.result.snapshot_id = "other"; }, /Preview data/],
    ["chart", data => { data.report.result_sha256 = "stale"; }, /Preview data/],
    ["chart", data => { data.sequences[0].probabilities[0] = [0, 1, 0]; }, /Preview data/],
    ["chart", data => { data.observations[0][2] = 0; }, /Preview data/],
    ["plotly.min.js", file => { file.body = "invalid"; }, /unexpected plotly/],
    ["plotly.min.js", file => { delete file.headers["Access-Control-Allow-Origin"]; }, /sandboxed/],
  ]) {
    assert.throws(() => run(0, (name, ...args) => { if (name === target) change(...args); }), reason);
  }
  let downloads = 0;
  assert.throws(() => run(1, (name, value) => {
    if (name === "result" && ++downloads === 2) value.sequences[0].probabilities[1] = [0, 0, 1];
  }), /Repeated download/);
  assert.deepEqual(logs, []);
});

test("only visits completed inside each user's full window count towards the one-in-three-seconds minimum", async () => {
  for (const [duration, latency] of [[30, 1700], [31, 1600], [30, 1500]]) {
    const { run, clock, metrics } = await workspaceFixture(duration);
    let visiting = false;
    function delay(name) {
      if (visiting && ["status", "preview", "history"].includes(name)) clock.advance(latency);
      if (name === "status") visiting = true;
    }
    if (latency > 1500) assert.throws(() => run(1, delay), /too few reads/);
    else {
      run(1, delay);
      assert.deepEqual(metrics.get("workspace_visits_completed"), [0, 10]);
    }
    assert.ok(metrics.get("workspace_read_ms").includes(latency));
  }
});

test("a writer must check the result and preview before its deadline, even after the read window", async () => {
  for (const late of [false, true]) {
    const { run, clock, metrics } = await workspaceFixture(30);
    function drain(name, value, response, current) {
      if (name === "submit" || (name === "status" && value.analysis_id === current.analysis && clock.now() < 31500)) {
        value.job.state = "queued";
        value.report_available = value.result_available = false;
      }
      if (clock.now() >= 31500 && response) clock.advance(late && name === "preview" ? 150000 : 25);
    }
    if (late) assert.throws(() => run(0, drain), /deadline/);
    else {
      run(0, drain);
      assert.deepEqual(metrics.get("workspace_submit_to_result_ms"), [30075]);
      assert.deepEqual(metrics.get("workspace_new_results_verified"), [0, 1]);
    }
    assert.ok(metrics.get("workspace_read_ms").every(value => value === 0));
  }
});
