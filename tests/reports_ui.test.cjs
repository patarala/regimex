"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {root, flush, Element, loadWorkspace} = require("./support/workspace.cjs");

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
