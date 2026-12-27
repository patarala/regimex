"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const {id, flush, workspace, metadata, deletionPlan} = require("./support/workspace.cjs");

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
  ui.assertOnlySessionDeadline();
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
  assert.equal(ui.timers.size, 2);
  ui.timers.values().next().value();
  ui.assertOnlySessionDeadline();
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
  ui.assertOnlySessionDeadline();
  void ui.select(1);
  assert.equal(ui.get("job-guidance").hidden, true);
  assert.equal(ui.get("job-guidance").textContent, "");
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

function queuedMetadata() {
  const value = metadata("queued-job", "queued");
  value.job.stage = "queued";
  value.job.created_at = "2026-01-01T00:00:00Z";
  value.job.updated_at = "2026-01-01T00:00:10Z";
  return value;
}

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

test("analysis detail from a different resource cannot change the actions for the selected row", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply({...metadata("different", "failed"), analysis_id: id(2)});
  await flush();
  assert.equal(ui.get("delete-analysis").hidden, true);
  assert.doesNotMatch(ui.get("analysis-identity").textContent, /different/);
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

test("successful analyses without stored results explain why no output can be opened", async () => {
  const ui = await workspace(1);
  await flush();
  void ui.select(0);
  ui.pending(`/api/v1/analyses/${id(1)}`).reply({...metadata(id(1), "succeeded"), result_available: false});
  await flush();
  assert.match(ui.get("job-detail").textContent, /saved result is unavailable/);
  assert.equal(ui.get("result").hidden, true);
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
