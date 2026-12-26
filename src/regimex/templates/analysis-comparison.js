"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  watchReportTheme();
  const data = JSON.parse($("comparison-data").textContent);
  const svg = $("chart");
  const width = 1000;
  let left = 82;
  const right = 976;
  const top = 24;
  const priceBottom = 192;
  const laneY = [232, 280];
  const differenceY = 328;
  const grid = data.time_grid;
  const axis = reportTimeAxis(grid, data.last_bin_fraction);
  const axisTitle = axis.relative || axis.unit === "simulation_step"
    ? timeUnitLabel(axis.unit) : `Time (${axis.unit})`;
  const count = grid.step_count;
  const states = {
    growth: {label: "Growth", symbol: "↑", fill: "light-dark(#d6eadc, #244c39)"},
    decline: {label: "Decline", symbol: "↓", fill: "light-dark(#f3d9ce, #57372f)"},
    sideways: {label: "Sideways", symbol: "→", fill: "light-dark(#e1e5ea, #394956)"},
    no_trades: {label: "No trades", symbol: "Ø", fill: "url(#unavailable)"},
    insufficient_data: {label: "Insufficient data", symbol: "?", fill: "var(--surface)"},
  };
  let selected = 0;
  let start = 0;
  let stop = count;
  let drag = null;
  let brush = null;
  let cursor = null;
  let inspected = null;
  function visibleDuration() {
    return stop === count ? count - 1 - start + axis.lastBinFraction : stop - start;
  }
  function x(step) {
    if (step === stop) return right;
    if (step === start) return left;
    return left + (step - start) / visibleDuration() * (right - left);
  }
  function center(step) {
    return (x(step) + x(step + 1)) / 2;
  }
  const stateLabel = (state) => `${states[state].symbol} ${states[state].label}`;

  function element(tag, attributes = {}, text = null) {
    const result = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attributes).forEach(([name, value]) => result.setAttribute(name, String(value)));
    if (text !== null) result.textContent = text;
    return result;
  }
  function text(value, attributes) {
    svg.append(element("text", attributes, value));
  }
  function line(x1, y1, x2, y2, className) {
    svg.append(element("line", {x1, y1, x2, y2, class: className}));
  }
  function* visibleIntervals(items) {
    let low = 0, high = items.length;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (items[mid].stop <= start) low = mid + 1;
      else high = mid;
    }
    for (let i = low; i < items.length && items[i].start < stop; i++) yield items[i];
  }
  function band(item, y, height, fill, className = "") {
    const a = Math.max(start, item.start);
    const b = Math.min(stop, item.stop);
    const rect = element("rect", {
      x: x(a), y, width: x(b) - x(a), height, fill, class: className,
    });
    svg.append(rect);
    return rect;
  }
  function definePatterns() {
    const pattern = element("pattern", {id: "unavailable", width: 8, height: 8, patternUnits: "userSpaceOnUse"});
    pattern.append(
      element("rect", {width: 8, height: 8, fill: "var(--surface)"}),
      element("path", {d: "M-2 2 L2 -2 M0 8 L8 0 M6 10 L10 6", stroke: "var(--field-border)", "stroke-width": 1}),
    );
    const defs = element("defs");
    defs.append(pattern);
    svg.append(defs);
  }
  function paintPrices(series) {
    left = 82;
    let low = Infinity, high = -Infinity;
    for (let step = start; step < stop; step++) {
      const price = series.prices[step];
      if (price !== null) {
        low = Math.min(low, price);
        high = Math.max(high, price);
      }
    }
    if (high === -Infinity) {
      text("No observed prices in this range", {x: (left + right) / 2, y: 108, "text-anchor": "middle"});
      return;
    }
    if (low === high) {
      const padding = Math.max(low * 0.01, Number.MIN_VALUE);
      low = Math.max(0, low - padding);
      high = Math.min(Number.MAX_VALUE, high + padding);
    }
    const span = high - low;
    const y = (value) => priceBottom - (value - low) / span * (priceBottom - top);
    const precision = Math.max(2, Math.min(17, 2 + Math.ceil(Math.log10(high) - Math.log10(span))));
    const formatTick = new Intl.NumberFormat(undefined, {
      maximumSignificantDigits: precision, useGrouping: false,
      notation: high < 1e-5 || high >= 1e10 ? "scientific" : "standard",
    });
    const labels = Array.from({length: 5}, (_, tick) =>
      formatTick.format(tick === 4 ? high : low + span * (tick / 4)));
    const ticks = labels.map((label, tick) => {
      if (label === labels[tick - 1]) return null;
      const position = priceBottom - tick / 4 * (priceBottom - top);
      const node = element("text", {y: position + 5, class: "price-tick", "text-anchor": "end"}, label);
      svg.append(node);
      return {position, node};
    }).filter(Boolean);
    left = Math.max(left, ...ticks.map(({node}) => 12 + Math.ceil(node.getComputedTextLength())));
    for (const {node, position} of ticks) {
      node.setAttribute("x", left - 8);
      line(left, position, right, position, "grid");
    }
    const paths = {observed: [], carried: []};
    let previous = null;
    for (let step = start; step < stop; step++) {
      const price = series.prices[step];
      if (price === null) {
        previous = null;
        continue;
      }
      const position = center(step);
      const point = `${position} ${y(price)}`;
      const state = series.price_states[step] === "carried" ? "carried" : "observed";
      if (previous !== null) paths[state].push(`M${previous} L${point}`);
      else svg.append(element("circle", {cx: position, cy: y(price), r: 2.5,
        fill: state === "carried" ? "var(--paper)" : "var(--ink)",
        stroke: state === "carried" ? "var(--muted)" : "none"}));
      previous = point;
    }
    for (const [state, segments] of Object.entries(paths)) {
      if (segments.length) svg.append(element("path", {d: segments.join(" "), class: `price ${state}`}));
    }
  }
  function paintIntervals(series) {
    series.intervals.forEach((intervals, index) => {
      text(index === 0 ? "A" : "B", {x: left - 18, y: laneY[index] + 23, "text-anchor": "end"});
      for (const interval of visibleIntervals(intervals)) {
        const style = states[interval.state];
        const rect = band(interval, laneY[index], 34, style.fill);
        rect.setAttribute("stroke", "var(--paper)");
        rect.append(element("title", {}, `${stateLabel(interval.state)} · [${interval.start}, ${interval.stop})`));
        const a = Math.max(start, interval.start);
        const b = Math.min(stop, interval.stop);
        if (x(b) - x(a) > 24)
          text(style.symbol, {x: (x(a) + x(b)) / 2, y: laneY[index] + 23, "text-anchor": "middle"});
      }
    });
  }
  function differences(series) {
    const items = Array.from(visibleIntervals(series.differences), item => ({
      ...item, start: Math.max(start, item.start), stop: Math.min(stop, item.stop),
    }));
    const totals = {direction: 0, availability: 0};
    for (const item of items) {
      totals[item.kind] += item.stop - item.start;
      const fill = item.kind === "direction" ? "light-dark(#e9bc68, #916d31)" : "url(#unavailable)";
      const rect = band(item, differenceY, 18, fill);
      rect.append(element("title", {}, `${item.kind} difference · [${item.start}, ${item.stop})`));
    }
    displayedDifferences = items;
    differencePage = 0;
    showDifferencePage();
    $("differences-empty").hidden = items.length > 0;
    $("differences-table").hidden = items.length === 0;
    $("difference-summary").textContent = items.length
      ? `${totals.direction.toLocaleString()} steps with different directions · ${totals.availability.toLocaleString()} with different availability`
      : "Predictions agree in this range.";
  }
  const differencesPerPage = 50;
  let displayedDifferences = [], differencePage = 0;
  function showDifferencePage() {
    const first = differencePage * differencesPerPage;
    const items = displayedDifferences.slice(first, first + differencesPerPage);
    $("difference-pages").hidden = displayedDifferences.length <= differencesPerPage;
    $("difference-previous").disabled = differencePage === 0;
    $("difference-next").disabled = first + items.length >= displayedDifferences.length;
    $("difference-page").textContent = `${first + 1}–${first + items.length} of ${displayedDifferences.length}`;
    $("differences").replaceChildren();
    for (const item of items) {
      const row = document.createElement("tr");
      const range = document.createElement("button");
      range.type = "button";
      range.className = "range-link";
      range.textContent = `[${item.start}, ${item.stop})`;
      range.setAttribute("aria-label", `Zoom to steps ${item.start} through ${item.stop - 1}`);
      range.addEventListener("click", () => {
        setRange(item.start, item.stop);
        $("chart-container").focus();
      });
      const steps = document.createElement("td");
      steps.append(range);
      row.append(steps);
      [stateLabel(item.first), stateLabel(item.second), item.kind].forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      });
      $("differences").append(row);
    }
    $("differences-table").scrollTo(0, 0);
  }
  for (const [id, delta] of [["difference-previous", -1], ["difference-next", 1]]) {
    $(id).addEventListener("click", () => {
      differencePage += delta;
      showDifferencePage();
      if ($(id).disabled) $(delta > 0 ? "difference-previous" : "difference-next").focus();
    });
  }
  function stateAt(intervals, step) {
    // Intervals are ordered and cover the grid. Pointer moves only need one interval per lane.
    let low = 0, high = intervals.length - 1;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (intervals[middle].stop <= step) low = middle + 1;
      else high = middle;
    }
    return intervals[low].state;
  }
  function inspect(step) {
    const series = data.series[selected];
    step = Math.max(start, Math.min(stop - 1, step));
    if (inspected === step) return;
    inspected = step;
    $("inspect-step").value = String(step);
    const labels = series.intervals.map((intervals) =>
      stateLabel(stateAt(intervals, step)));
    const price = series.prices[step];
    const priceState = series.price_states[step].replaceAll("_", " ");
    const priceText = `${price ?? "unavailable"} (${priceState})`;
    const bounds = `[${axis.boundary(step)}, ${axis.boundary(step + 1)})`;
    const interval = axis.relative ? `${axis.unit} ${bounds}` : `Time ${bounds} ${timeUnitLabel(axis.unit)}`;
    $("inspection").textContent =
      `Step ${step} · ${interval} · Price ${priceText}` +
      ` · A: ${labels[0]} · B: ${labels[1]}`;
    $("inspect-step").setAttribute("aria-valuetext", $("inspection").textContent);
    if (cursor) {
      cursor.setAttribute("x1", center(step));
      cursor.setAttribute("x2", center(step));
    }
  }
  function render(step = start) {
    const series = data.series[selected];
    const instrument = series.instrument;
    svg.replaceChildren(
      element("title", {id: "svg-title"}, `${instrument.instrument_id}: prices and analysis intervals`),
      element("desc", {id: "svg-description"}, "The original price grid is shared by predictions A and B. The bottom row marks differences."),
    );
    definePatterns();
    $("units").textContent =
      `Price: ${instrument.quote_asset} / ${instrument.base_asset} · Time: ${timeUnitLabel(grid.unit)}` +
      (axis.relative ? ` · Origin: ${grid.origin} · Bin width: ${grid.bin_width}` : "") +
      ` · Step range [${start}, ${stop})`;
    paintPrices(series);
    paintIntervals(series);
    text("Differences", {x: left - 10, y: differenceY + 14, "text-anchor": "end", class: "small-label"});
    differences(series);
    line(left, priceBottom, right, priceBottom, "axis");
    const first = axis.boundary(start);
    const last = axis.boundary(stop);
    const ticks = reportTimeTicks(first, last);
    ticks.forEach((coordinate, tick) => {
      if (tick > 0 && tick < 4 && (coordinate === ticks[tick - 1] || coordinate === last)) return;
      const fraction = tick / 4;
      const position = left + fraction * (right - left);
      line(position, 351, position, 357, "axis");
      text(String(coordinate), {x: position, y: 377, "text-anchor": tick === 4 ? "end" : tick === 0 ? "start" : "middle"});
    });
    text(axisTitle, {x: (left + right) / 2, y: 399, "text-anchor": "middle"});
    cursor = element("line", {x1: left, x2: left, y1: top, y2: 347, class: "cursor"});
    svg.append(cursor);
    $("range-start").value = String(start);
    $("range-stop").value = String(stop);
    $("range-start").max = String(count - 1);
    $("range-stop").max = String(count);
    $("inspect-step").min = String(start);
    $("inspect-step").max = String(stop - 1);
    $("range-error").hidden = true;
    for (const id of ["range-start", "range-stop"]) $(id).removeAttribute("aria-invalid");
    inspected = null;
    inspect(step);
  }
  function setRange(a, b) {
    if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || b > count || a >= b) {
      $("range-error").textContent = `Choose integer steps with 0 ≤ start < stop ≤ ${count}.`;
      $("range-error").hidden = false;
      const invalid = !Number.isInteger(a) || a < 0 || a >= count ? $("range-start") : $("range-stop");
      for (const id of ["range-start", "range-stop"]) $(id).removeAttribute("aria-invalid");
      invalid.setAttribute("aria-invalid", "true");
      invalid.focus();
      return;
    }
    start = a;
    stop = b;
    render();
  }
  function pointerX(event, clamp = true) {
    const box = svg.getBoundingClientRect();
    const position = (event.clientX - box.left) / box.width * width;
    return clamp ? Math.max(left, Math.min(right, position)) : position;
  }
  function stepAt(position) {
    if (position === right) return stop;
    const fraction = (position - left) / (right - left);
    if (stop === count && start === count - 1) return start + fraction;
    const offset = fraction * visibleDuration();
    const fullBins = count - 1 - start;
    if (stop === count && offset > fullBins)
      return count - 1 + (offset - fullBins) / axis.lastBinFraction;
    return start + offset;
  }
  svg.addEventListener("pointerdown", (event) => {
    if (drag || event.button !== 0 || event.pointerType === "touch") return;
    const point = pointerX(event, false);
    if (point < left || point > right) return;
    drag = {x: pointerX(event), pointer: event.pointerId};
    svg.setPointerCapture(event.pointerId);
    brush = element("rect", {x: drag.x, y: top, width: 0, height: 323, class: "brush"});
    svg.append(brush);
  });
  svg.addEventListener("pointermove", (event) => {
    if (event.pointerType === "touch" || (drag && event.pointerId !== drag.pointer)) return;
    const position = pointerX(event, Boolean(drag));
    if (position < left || position > right) return;
    if (drag) {
      brush.setAttribute("x", Math.min(position, drag.x));
      brush.setAttribute("width", Math.abs(position - drag.x));
    } else inspect(Math.floor(stepAt(position)));
  });
  svg.addEventListener("pointerup", (event) => {
    if (!drag && event.pointerType === "touch" && event.isPrimary)
      inspect(Math.floor(stepAt(pointerX(event))));
    if (!drag || event.pointerId !== drag.pointer) return;
    const first = drag.x;
    const last = pointerX(event);
    drag = null;
    brush.remove();
    brush = null;
    svg.releasePointerCapture(event.pointerId);
    if (Math.abs(first - last) >= 4)
      setRange(Math.floor(stepAt(Math.min(first, last))), Math.ceil(stepAt(Math.max(first, last))));
    else inspect(Math.floor(stepAt(last)));
  });
  function cancelDrag(event) {
    if (event.pointerId !== drag?.pointer) return;
    drag = null;
    brush.remove();
    brush = null;
  }
  svg.addEventListener("pointercancel", cancelDrag);
  svg.addEventListener("lostpointercapture", cancelDrag);
  $("instrument").addEventListener("change", () => {
    selected = Number($("instrument").value);
    render(inspected ?? start);
  });
  $("range-form").addEventListener("submit", (event) => {
    event.preventDefault();
    setRange($("range-start").valueAsNumber, $("range-stop").valueAsNumber);
  });
  $("reset-range").addEventListener("click", () => setRange(0, count));
  $("inspect-step").addEventListener("input", () => inspect(Number($("inspect-step").value)));
  data.series.forEach((series, index) => {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = series.instrument.instrument_id;
    $("instrument").append(option);
  });
  const provenance = [
    ["Source", `${data.source.source_id} · ${data.source.source_version}`],
    ["Run", data.source.run_id],
    ["Snapshot", data.snapshot_id],
    ["Input SHA-256", data.snapshot_sha256],
    ["Renderer", data.renderer_version],
  ];
  if (Object.entries(data.analyses[0].analysis).some(([key, value]) => value !== data.analyses[1].analysis[key])) {
    $("policy-note").textContent = "These analyses use different interval settings; availability and minimum interval length can differ.";
    $("policy-note").hidden = false;
  }
  data.analyses.forEach((analysis, index) => {
    const label = index === 0 ? "A" : "B";
    const architecture = analysis.architecture_id === "segment-moe" ? "Segment MoE" : analysis.architecture_id;
    provenance.push(
      [`${label} analysis`, analysis.analysis_id],
      [`${label} model`, `${analysis.model.model_version_id} · ${architecture}`],
      [`${label} model SHA-256`, analysis.model.bundle_sha256],
      [`${label} result SHA-256`, analysis.result_sha256],
      [`${label} decoder / profile`, `${analysis.decoder_version} · ${analysis.analysis_profile_id}`],
      [`${label} interval settings`, `${analysis.analysis.min_duration} minimum steps · ${analysis.analysis.minimum_observations} required prices · ${analysis.analysis.minimum_price_coverage.toLocaleString(undefined, {style: "percent", maximumSignificantDigits: 6})} price coverage`],
    );
  });
  provenance.forEach(([key, value]) => {
    const term = document.createElement("dt");
    term.textContent = key;
    const description = document.createElement("dd");
    description.textContent = value;
    $("provenance").append(term, description);
  });
  render();
})();
