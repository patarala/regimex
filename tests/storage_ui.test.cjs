"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const {
  id, flush, workspace, metadata, deletionPlan, deletionReceipt, byClass,
} = require("./support/workspace.cjs");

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
