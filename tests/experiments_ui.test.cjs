"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const {
  id, flush, workspace, metadata, deletionPlan, deletionReceipt, byClass,
} = require("./support/workspace.cjs");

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
