"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const plots = loadPreviewPlots();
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
  const axis = reportTimeAxis(grid, packed.last_bin_fraction, plotlyAxisLimit);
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
  const pageSize = 50;
  let pageStart = 0;
  let chartsReady = false;
  const values = $("observation-values");
  for (const title of ["Step", "Last price", "Price state", "Best bid", "Best ask", "Executions", "Executed volume", "Accepted buys", "Accepted buy volume", "Accepted sells", "Accepted sell volume",
    ...result.class_names.map(name => name + " probability")]) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = title;
    $("values-heading").append(cell);
  }
  function showValues(offset) {
    const rows = selectedRows();
    pageStart = Math.max(0, Math.min(offset, Math.floor((rows.length - 1) / pageSize) * pageSize));
    if (!values.open) return;
    const stop = Math.min(pageStart + pageSize, rows.length);
    const sequence = sequences[selector.selectedIndex];
    $("values-caption").textContent = selector.value + " · observations and model probabilities";
    const fragment = document.createDocumentFragment();
    for (let step = pageStart; step < stop; step++) {
      const row = rows[step], tr = document.createElement("tr");
      for (const [index, value] of [step, row.last_price, row.price_state.replaceAll("_", " "),
        row.best_bid ?? row.bid_state.replaceAll("_", " "), row.best_ask ?? row.ask_state.replaceAll("_", " "), row.trade_count, row.trade_volume,
        row.buy_order_count, row.buy_order_volume, row.sell_order_count, row.sell_order_volume,
        ...sequence.probabilities[step]].entries()) {
        const cell = document.createElement(index ? "td" : "th");
        if (!index) cell.scope = "row";
        cell.textContent = value == null ? "Unavailable" : String(value);
        tr.append(cell);
      }
      fragment.append(tr);
    }
    $("values-body").replaceChildren(fragment);
    $("values-prev").disabled = pageStart === 0;
    $("values-next").disabled = stop === rows.length;
    $("values-pages").hidden = rows.length <= pageSize;
    $("values-range").textContent = `Steps ${pageStart}–${stop - 1} of ${rows.length}`;
  }
  values.addEventListener("toggle", () => {
    if (values.open) showValues(pageStart);
    else $("values-body").replaceChildren();
  });
  for (const [id, delta] of [["values-prev", -pageSize], ["values-next", pageSize]])
    $(id).addEventListener("click", () => {
      showValues(pageStart + delta);
      if ($(id).disabled) $(delta > 0 ? "values-prev" : "values-next").focus();
    });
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
  function observationHover(name, state, notes) {
    return "%{x}<br>%{hovertext}" + (state ? "<br>%{customdata}" : "") +
      (notes ? "%{text}" : "") + "<extra>" + name + "</extra>";
  }
  function observationTraces(rows, field, name, color, dash = "solid", hoverNotes) {
    const state = { last_price: "price_state", best_bid: "bid_state", best_ask: "ask_state" }[field];
    const line = {
      type: "scatter", mode: "lines", name, legendgroup: name,
      x: times, y: rows.map((row) => row[field]), connectgaps: false,
      line: { color, width: 1.7, dash },
      customdata: state ? rows.map((row) => row[state]) : undefined,
      text: hoverNotes,
      hovertemplate: observationHover(name, state, hoverNotes),
    };
    // Plotly can hover every original bin on a line. Only isolated observations need glyphs.
    const isolated = isolatedObservationSteps(line.y);
    if (!isolated.length) return [line];
    return [line, {
      type: "scatter", mode: "markers", name, legendgroup: name, showlegend: false,
      x: isolated.map(i => line.x[i]), y: isolated.map(i => line.y[i]),
      marker: {size: 5, color, symbol: isolated.map(i => state === "price_state" &&
        rows[i][state] === "carried" ? "circle-open" : "circle")}, hoverinfo: "skip",
    }];
  }

  function observationChart(node, traces, settings) {
    prepareObservationAxis(traces, settings.yaxis, settings.uirevision);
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
    const timeline = layout(colors, "Predicted directions", "", paired ? Math.max(192, 75 + sequences.length * 22) : 160);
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
      hovertemplate: "%{x}<br>%{hovertext}<extra>" + name + "</extra>",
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
      observationChart($("probability"), probabilities, probability),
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
    chartsReady = true;
    quotes.disabled = $("reset").disabled = false;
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
        // Keep a pan inside the observed time grid, including a partial final bin.
        const width = range[1] - range[0];
        let bounded = range;
        if (range[0] < extent[0] || range[1] > extent[1] || width <= 0) {
          if (!Number.isFinite(width) || width <= 0 || width >= extent[1] - extent[0]) bounded = extent;
          else if (range[0] < extent[0]) bounded = [extent[0], extent[0] + width];
          else bounded = [extent[1] - width, extent[1]];
        }
        visibleRange = [...bounded];
        synchronizing++;
        const targets = bounded !== range || change["xaxis.autorange"] ? activeNodes : activeNodes.filter((other) => other !== node);
        Promise.all(targets
          .map((other) => Plotly.relayout(other, { "xaxis.range": [...bounded] })))
          .catch(() => { if (current === generation) failed(); }).finally(() => { synchronizing--; });
      });
    }
  }
  function failed() {
    $("plot-error").hidden = false;
    chartsReady = false;
    activeNodes = [];
    for (const node of nodes) node.hidden = true;
    quotes.disabled = $("reset").disabled = true;
    $("plot-error").textContent = "Charts unavailable. Open Observation values by step to inspect the data.";
  }
  async function refresh() {
    const current = ++generation;
    $("plot-error").hidden = true;
    await plots;
    if (current !== generation) return;
    if (typeof Plotly === "undefined") return failed();
    draw(current).catch(() => { if (current === generation) failed(); });
  }
  function selectedRows() {
    return rowsByInstrument.get(selector.value);
  }
  function refreshPrice() {
    if (!chartsReady || typeof Plotly === "undefined") return;
    const current = generation;
    const instrument = input.instruments[selector.selectedIndex];
    const [node, traces, settings] = priceChart(reportPlotColors(), instrument, selectedRows());
    Plotly.react(node, traces, settings, config).catch(() => { if (current === generation) failed(); });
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
    // Both instruments share the same step grid, including the current page.
    showValues(pageStart);
    updatePauseList();
    refresh();
  }
  watchReportTheme(refresh);
  selector.addEventListener("change", changeInstrument);
  quotes.addEventListener("change", refreshPrice);
  pauseToggle.addEventListener("change", () => {
    updatePauseList();
    const pauses = data.report.trend_pauses[selector.selectedIndex];
    if (!pauses.length || !chartsReady) return;
    const overlay = trendPauseOverlay(pauseToggle.checked ? pauses : [], times.length,
      coordinate, reportPlotColors().sideways);
    const current = generation;
    updateTrendPauseOverlay($("price"), overlay, observationHover("Last price", "price_state", overlay.notes))
      .catch(() => { if (current === generation) failed(); });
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
      .catch(() => { if (current === generation) failed(); }).finally(() => { synchronizing--; });
  }
  function selectInterval(instrument, start, stop) {
    const range = [coordinate(start), coordinate(stop)];
    pageStart = Math.floor(start / pageSize) * pageSize;
    if (!chartsReady) values.open = true;
    if (selector.value === instrument) {
      showValues(pageStart);
      if (chartsReady) setRange(range);
    } else {
      selector.value = instrument;
      visibleRange = range;
      changeInstrument();
    }
    if (!chartsReady) values.querySelector("summary").focus();
  }
  for (const row of $("intervals").rows) {
    const instrument = input.instruments[Number(row.dataset.instrument)].instrument_id;
    const bounds = row.cells[1];
    const button = document.createElement("button");
    button.type = "button";
    button.className = "interval-link";
    button.textContent = bounds.textContent;
    button.setAttribute("aria-label", `Inspect ${instrument} steps ${bounds.textContent}`);
    bounds.replaceChildren(button);
  }
  $("intervals").addEventListener("click", event => {
    const row = event.target.closest("button.interval-link")?.closest("tr");
    if (!row) return;
    const instrument = input.instruments[Number(row.dataset.instrument)].instrument_id;
    selectInterval(instrument, Number(row.dataset.start), Number(row.dataset.stop));
    if (chartsReady) {
      selector.focus({preventScroll: true});
      $("observations").scrollIntoView({block: "start"});
    }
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
    link.download = "regimex-report-data-" + result.analysis_id + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  changeInstrument();
})();
