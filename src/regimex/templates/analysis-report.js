"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const packedJSON = $("analysis-data").textContent;
  const packed = JSON.parse(packedJSON);
  const fields = packed.observation_fields;
  // The same expansion is used for plotting numbers and downloading their exact JSON literals.
  function unpack({observations, sequences, export: input, result, report}) {
    input.observations = observations.map(([instrumentIndex, ...values]) => {
      const row = {instrument_id: input.instruments[instrumentIndex].instrument_id};
      fields.forEach((field, index) => { row[field] = values[index]; });
      return row;
    });
    result.sequences = sequences.map((sequence) => ({
      ...sequence,
      intervals: sequence.intervals.map((item) => ({...item, instrument_id: sequence.instrument_id})),
    }));
    return {export: input, result, report};
  }
  const data = unpack(packed);
  const input = data.export;
  const result = data.result;
  const grid = input.time_grid;
  $("dataset-counts").textContent =
    "1 experiment · " + input.instruments.length + " instrument" +
    (input.instruments.length === 1 ? "" : "s");

  const selector = $("instrument");
  const quotes = $("quotes");
  const pauseToggle = $("trend-pauses");
  const nodes = ["price", "timeline", "activity", "volume", "coverage", "probability"].map($);
  const axis = reportTimeAxis(grid, packed.last_bin_fraction);
  const coordinate = axis.boundary;
  const timeUnit = axis.unit;
  const extent = [coordinate(0), coordinate(grid.step_count)];
  let visibleRange = [...extent];
  const rowsByInstrument = new Map(input.instruments.map(item => [item.instrument_id, []]));
  for (const row of input.observations) rowsByInstrument.get(row.instrument_id).push(row);
  const times = Array.from({length: grid.step_count}, (_, step) => axis.center(step));
  const byInstrument = new Map(result.sequences.map(sequence => [sequence.instrument_id, sequence]));
  const sequences = input.instruments.map(instrument => byInstrument.get(instrument.instrument_id));
  const paired = sequences.length > 1;
  let leftMargin;
  if (paired) $("price").before($("timeline"));
  let activeNodes = [];
  let synchronizing = 0;
  let generation = 0;
  for (const instrument of input.instruments) {
    const option = document.createElement("option");
    option.value = instrument.instrument_id;
    option.textContent = instrument.instrument_id;
    selector.append(option);
  }

  function axisLabel(value, limit) {
    const characters = Array.from(value);
    return plotLabel(characters.length > limit ? characters.slice(0, limit).join("") + "…" : value);
  }
  function layout(colors, title, unit, height) {
    const plotHeight = height - 75;
    return {
      title: { text: title.replace(/(.{26,40})\s/g, "$1<br>"), font: { size: 14 } },
      height: height + 110,
      margin: { l: leftMargin, r: 20, t: 45, b: 140 },
      paper_bgcolor: colors.paper, plot_bgcolor: colors.plot,
      modebar: {color: colors.no_trades, activecolor: colors.ink, bgcolor: colors.paper},
      hoverlabel: {bgcolor: colors.paper, font: {color: colors.ink}},
      font: { family: "system-ui, sans-serif", color: colors.ink },
      xaxis: {
        title: { text: axisLabel(timeUnit, 24) },
        // Plotly mutates axis ranges during interactive zoom.
        range: [...visibleRange], showgrid: true, gridcolor: colors.grid,
      },
      yaxis: {
        title: { text: axisLabel(unit, 36) },
        fixedrange: false, gridcolor: colors.grid,
      },
      // Leave room below the axis title for legends that wrap on narrow screens.
      legend: { orientation: "h", y: -70 / plotHeight, yanchor: "top" },
      hovermode: "x unified", uirevision: selector.value,
    };
  }
  const config = {
    responsive: true, displaylogo: false, scrollZoom: false,
    modeBarButtonsToRemove: ["toImage", "sendDataToCloud", "select2d", "lasso2d", "autoScale2d"],
  };
  function observationTraces(rows, field, name, color, dash = "solid", hoverNotes) {
    const state = { last_price: "price_state", best_bid: "bid_state", best_ask: "ask_state" }[field];
    const line = {
      type: "scatter", mode: "lines", name, legendgroup: name,
      x: times, y: rows.map((row) => row[field]), connectgaps: false,
      line: { color, width: 1.7, dash },
      customdata: state ? rows.map((row) => row[state]) : undefined,
      text: hoverNotes,
      hovertemplate: "%{x}<br>%{y}" + (state ? "<br>%{customdata}" : "") +
        (hoverNotes ? "%{text}" : "") + "<extra>" + name + "</extra>",
    };
    // Plotly can hover every original bin on a line. Only isolated observations need glyphs.
    const isolated = [];
    for (let i = 0; i < line.y.length; i++) {
      if (line.y[i] != null && line.y[i - 1] == null && line.y[i + 1] == null) isolated.push(i);
    }
    if (!isolated.length) return [line];
    return [line, {
      type: "scatter", mode: "markers", name, legendgroup: name, showlegend: false,
      x: isolated.map(i => line.x[i]), y: isolated.map(i => line.y[i]),
      marker: {size: 5, color}, hoverinfo: "skip",
    }];
  }

  function observationChart(node, traces, settings) {
    if (!traces.some(trace => trace.y.some(value => value != null))) {
      settings.annotations = [{
        text: "No observed values", xref: "paper", yref: "paper",
        x: 0.5, y: 0.5, showarrow: false,
      }];
      settings.yaxis.showticklabels = false;
    }
    return [node, traces, settings];
  }

  function priceChart(colors, instrument, rows) {
    const pauses = pauseToggle.checked ? data.report.trend_pauses[selector.selectedIndex] : [];
    const unit = instrument.quote_asset + " / " + instrument.base_asset;
    const settings = layout(colors, "Execution price and historical quotes", unit, 290);
    const {shapes, notes} = trendPauseOverlay(pauses, rows.length, coordinate, colors.sideways);
    settings.shapes = shapes;
    const traces = observationTraces(rows, "last_price", "Last price", colors.price, "solid", notes);
    if (quotes.checked) traces.push(
      ...observationTraces(rows, "best_bid", "Best bid", colors.growth, "dot"),
      ...observationTraces(rows, "best_ask", "Best ask", colors.decline, "dash"),
    );
    return observationChart($("price"), traces, settings);
  }

  async function draw(current) {
    const colors = reportPlotColors();
    const instrument = input.instruments[selector.selectedIndex];
    const sequence = sequences[selector.selectedIndex];
    const rows = selectedRows();
    const volumeUnit = instrument.base_asset;
    const fields = ["last_price", "trade_count", "trade_volume", "buy_order_count", "sell_order_count", "buy_order_volume", "sell_order_volume", "best_bid", "best_ask"]
      .filter((field) => rows.some((row) => row[field] === null));
    // Each panel must map a bin to the same horizontal pixel, including unavailable fields.
    leftMargin = Math.max(paired ? 84 : 65, ...fields.map(field => field.length * 7 + 14));
    const lanes = instrumentLanes(sequences, selector.value, colors, coordinate, timeUnit);
    const timeline = layout(colors, "Predicted directions", "", paired ? 192 : 160);
    timeline.barmode = "overlay";
    timeline.hovermode = "closest";
    timeline.yaxis = lanes.axis;
    const count = [
      ...observationTraces(rows, "trade_count", "Executions", colors.price),
      ...observationTraces(rows, "buy_order_count", "Accepted buys", colors.growth),
      ...observationTraces(rows, "sell_order_count", "Accepted sells", colors.decline),
    ];
    const volume = [
      ...observationTraces(rows, "trade_volume", "Executed volume", colors.price),
      ...observationTraces(rows, "buy_order_volume", "Accepted buy volume", colors.growth),
      ...observationTraces(rows, "sell_order_volume", "Accepted sell volume", colors.decline),
    ];
    const availability = layout(colors, "Unavailable observations · striped absence · solid unknown", "", 230);
    availability.barmode = "overlay";
    availability.hovermode = "closest";
    availability.yaxis = {
      tickmode: "array", tickvals: fields.map((_, i) => i), fixedrange: true,
      ticktext: fields.map((field) => field.replaceAll("_", " ")), range: [fields.length - 0.5, -0.5],
    };
    const probabilities = result.class_names.map((name, index) => ({
      type: "scatter", mode: rows.length === 1 ? "markers" : "lines", name: directionSymbols[name] + " " + name,
      x: times, y: sequence.probabilities.map((row) => row[index]),
      marker: {color: colors[name]},
      line: { color: colors[name], width: 1.6 },
      hovertemplate: "%{x}<br>%{y:.4f}<extra>" + name + "</extra>",
    }));
    const probability = layout(colors, "Model probabilities", "Probability", 290);
    probability.yaxis.range = [0, 1];
    const definitions = [
      priceChart(colors, instrument, rows),
      [$("timeline"), lanes.traces, timeline],
      observationChart($("activity"), count, layout(colors, "Executions and accepted orders", "Count per bin", 290)),
      observationChart($("volume"), volume, layout(colors, "Execution and accepted order volumes", volumeUnit + " per bin", 290)),
      ...(fields.length ? [[$("coverage"), unavailableLanes(fields, rows.length,
        (field, step) => rows[step][field], coordinate, colors), availability]] : []),
      [$("probability"), probabilities, probability],
    ];
    const drawn = definitions.map(([node]) => node);
    $("timeline").removeAllListeners?.("plotly_click");
    for (const node of nodes) {
      node.hidden = !drawn.includes(node);
      node.removeAllListeners?.("plotly_relayout");
    }
    await Promise.all(definitions.map(([node, traces, settings]) => {
      node.style.height = settings.height + "px";
      return Plotly.react(node, traces, settings, config);
    }));
    if (current !== generation) return;
    activeNodes = drawn;
    $("timeline").on("plotly_click", (event) => {
      const point = instrumentLanePoint(event);
      if (point) selectInterval(sequences[point.y].instrument_id, ...point.customdata);
    });
    for (const node of activeNodes) {
      node.on("plotly_relayout", (change) => {
        if (synchronizing) return;
        let range;
        if (change["xaxis.autorange"] === true) range = extent;
        else if (change["xaxis.range"]) range = change["xaxis.range"];
        else if (change["xaxis.range[0]"] !== undefined) range = [change["xaxis.range[0]"], change["xaxis.range[1]"]];
        if (!Array.isArray(range) || range.length !== 2 || !range.every(Number.isFinite)) return;
        visibleRange = [...range];
        synchronizing++;
        const targets = change["xaxis.autorange"] ? activeNodes : activeNodes.filter((other) => other !== node);
        Promise.all(targets
          .map((other) => Plotly.relayout(other, { "xaxis.range": [...range] })))
          .catch(error => { if (current === generation) failed(error); }).finally(() => { synchronizing--; });
      });
    }
  }
  function failed(error) {
    $("plot-error").hidden = false;
    $("plot-error").textContent = "Could not display the plots: " + String(error);
  }
  function refresh() {
    const current = ++generation;
    $("plot-error").hidden = true;
    if (typeof Plotly === "undefined") {
      activeNodes = [];
      for (const node of nodes) node.hidden = true;
      $("quotes").disabled = $("reset").disabled = true;
      $("plot-error").hidden = false;
      $("plot-error").textContent = "Charts unavailable. The interval table and JSON download are still available.";
      return;
    }
    draw(current).catch((error) => { if (current === generation) failed(error); });
  }
  function selectedRows() {
    return rowsByInstrument.get(selector.value);
  }
  function refreshPrice() {
    if (typeof Plotly === "undefined") return;
    const current = generation;
    const instrument = input.instruments[selector.selectedIndex];
    const [node, traces, settings] = priceChart(reportPlotColors(), instrument, selectedRows());
    Plotly.react(node, traces, settings, config).catch(error => { if (current === generation) failed(error); });
  }
  function updatePauseList() {
    const instrument = selector.value;
    const pauses = pauseToggle.checked ? data.report.trend_pauses[selector.selectedIndex] : [];
    renderTrendPauseList(pauses, pauseToggle.checked, instrument,
      (pause) => selectInterval(instrument, pause.start, pause.stop));
  }
  function changeInstrument() {
    const instrument = input.instruments[selector.selectedIndex];
    $("units").textContent =
      "Time: " + grid.unit + " · bin width: " + grid.bin_width + " · price: " +
      instrument.quote_asset + " / " + instrument.base_asset + " · volume: " +
      instrument.base_asset + " · history [" + grid.origin + ", " + grid.completed_horizon + ")";
    updatePauseList();
    refresh();
  }
  watchReportTheme(refresh);
  selector.addEventListener("change", changeInstrument);
  quotes.addEventListener("change", refreshPrice);
  pauseToggle.addEventListener("change", () => {
    updatePauseList();
    refreshPrice();
  });
  function setRange(range, resetZoom = false) {
    visibleRange = [...range];
    synchronizing++;
    const current = generation;
    Promise.all(activeNodes.map((node) => {
      const change = {"xaxis.range": [...range]};
      if (resetZoom && !node.layout.yaxis.fixedrange) {
        if (node === $("probability")) change["yaxis.range"] = [0, 1];
        else change["yaxis.autorange"] = true;
      }
      return Plotly.relayout(node, change);
    }))
      .catch(error => { if (current === generation) failed(error); }).finally(() => { synchronizing--; });
  }
  function selectInterval(instrument, start, stop) {
    const range = [coordinate(start), coordinate(stop)];
    if (selector.value === instrument) {
      setRange(range);
    } else {
      selector.value = instrument;
      visibleRange = range;
      changeInstrument();
    }
  }
  for (const row of $("intervals").rows) {
    if (typeof Plotly === "undefined") break;
    const instrument = input.instruments[Number(row.dataset.instrument)].instrument_id;
    const bounds = row.cells[1];
    const button = document.createElement("button");
    button.type = "button";
    button.className = "interval-link";
    button.textContent = bounds.textContent;
    button.setAttribute("aria-label", `Zoom to ${instrument} steps ${bounds.textContent}`);
    bounds.replaceChildren(button);
  }
  $("intervals").addEventListener("click", event => {
    const row = event.target.closest("button.interval-link")?.closest("tr");
    if (!row) return;
    const instrument = input.instruments[Number(row.dataset.instrument)].instrument_id;
    selectInterval(instrument, Number(row.dataset.start), Number(row.dataset.stop));
    selector.focus({preventScroll: true});
    $("observations").scrollIntoView({block: "start"});
  });
  $("reset").addEventListener("click", () => setRange(extent, true));
  $("download").addEventListener("click", () => {
    // JSON.parse erases the distinction between 1 and 1.0. Preserve the original
    // scalar tokens while expanding the compact rows for the digest-bound download.
    const tokens = /"(?:\\.|[^"\\])*"(\s*:)?|-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi;
    const literals = JSON.parse(packedJSON.replace(tokens, (token, key) => key ? token : JSON.stringify(token)));
    const json = JSON.stringify(unpack(literals)).replace(tokens, (token, key) => key ? token : JSON.parse(token));
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "regimex-analysis-" + result.analysis_id + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  changeInstrument();
})();
