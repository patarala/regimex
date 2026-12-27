"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const {
  root, id, flush, loadWorkspace, workspace, metadata, deletionPlan, deletionReceipt, byClass,
} = require("./support/workspace.cjs");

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
  assert.equal(ui.get("file-summary").textContent, "Saved experiment run-1");
  ui.get("upload-model").value = "baseline-1";
  void ui.get("classify").click();
  const admission = ui.pending("/api/v1/analyses");
  assert.deepEqual(JSON.parse(admission.options.body), {snapshot_id: empty.snapshot_id, model_version_id: "baseline-1"});
  assert.equal(ui.calls.some(call => call.url === "/api/v1/snapshots"), false);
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

test("clearing an input cancels validation and ignores a late success", async () => {
  const ui = await workspace();
  await flush();
  const picker = ui.get("export-file");
  picker.value = "input.json";
  void picker.emit("change", {target: {files: [batchFile("input.json")]}});
  await flush();
  const pending = ui.pending("/api/v1/validate");
  await ui.get("clear-input").click();
  assert.equal(pending.options.signal.aborted, true);
  assert.equal(picker.value, "");
  pending.reply({step_count: 12, instrument_ids: ["EUR/USD"]});
  await flush();
  assert.equal(ui.get("file-details").hidden, true);
  assert.equal(ui.get("file-name").textContent, "");
  assert.equal(ui.get("file-summary").textContent, "");
  assert.equal(ui.get("clear-input").hidden, true);
  assert.equal(ui.get("retry-validation").hidden, true);
  assert.equal(ui.get("classify").disabled, true);
  assert.equal(ui.calls.some(call => call.url === "/api/v1/snapshots"), false);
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
  assert.equal(ui.get("file-summary").textContent, "Ready to analyze morning\n12 steps, EUR/USD");
  assert.equal(ui.get("classify").disabled, false);
  assert.equal(ui.calls.some(call => call.url === "/api/v1/snapshots"), false);
});

test("clearing a failed upload also drops the retry that holds the file", async () => {
  const ui = await workspace();
  await flush();
  void ui.get("export-file").emit("change", {target: {files: [batchFile("input.json")]}});
  await flush();
  ui.pending("/api/v1/validate").reply({step_count: 12, instrument_ids: ["BTC/USD"]});
  await flush();
  void ui.get("classify").click();
  ui.pending("/api/v1/snapshots").reply({error: {message: "Upload interrupted."}}, 503);
  await flush();
  assert.equal(ui.get("retry").hidden, false);
  await ui.get("clear-input").click();
  assert.equal(ui.get("analysis-panel").hidden, true);
  assert.equal(ui.get("classify").disabled, true);
  await ui.get("retry").click();
  assert.equal(ui.calls.filter(call => call.url === "/api/v1/snapshots").length, 1);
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
  assert.equal(ui.get("clear-input").disabled, true);
  ui.get("upload-model").value = "tcn-1";
  ui.pending("/api/v1/snapshots").reply({snapshot_id: id(2000)});
  await flush();
  const original = ui.pending("/api/v1/analyses");
  assert.deepEqual(JSON.parse(original.options.body), {snapshot_id: id(2000), model_version_id: "baseline-1"});
  original.reply({error: {message: "Connection lost after submission."}}, 503);
  await flush();
  await ui.get("clear-input").click();
  assert.equal(ui.get("analysis-panel").hidden, false);
  assert.equal(ui.get("classify").disabled, true);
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
  ui.assertOnlySessionDeadline();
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
  ui.assertOnlySessionDeadline();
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
  ui.assertOnlySessionDeadline();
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
