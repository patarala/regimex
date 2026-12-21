import {element} from "./ui.js";
import {svgNode} from "./training-elements.js";

const labels = {
  growth: "Growth", decline: "Decline", sideways: "Sideways",
  no_trades: "No trades", insufficient_data: "Insufficient data",
};
const colors = {
  growth: "var(--success)", decline: "var(--danger)", sideways: "var(--focus)",
  no_trades: "var(--muted)", insufficient_data: "var(--border)",
};

function layer(length, height, sample) {
  const chart = svgNode("svg", {
    viewBox: `0 0 ${length} ${height}`, preserveAspectRatio: "none",
    height, width: "100%", "aria-hidden": true,
  });
  chart.append(svgNode("rect", {
    x: sample.missed_start - sample.window_start, width: sample.missed_stop - sample.missed_start,
    y: 0, height, fill: "var(--hover)",
  }));
  return chart;
}

function priceLine(sample, description) {
  const height = 76;
  const chart = layer(sample.prices.length, height, sample);
  const values = sample.prices.filter(Number.isFinite);
  if (!values.length) {
    description.textContent = "No observed prices in this window";
    return chart;
  }
  const low = Math.min(...values), high = Math.max(...values);
  const range = element("span", low === high ? String(low) : `${low} – ${high}`, "validation-value");
  range.append(" ", element("bdi", sample.price_unit, "validation-value"));
  description.append(element("span", low === high ? "Observed price" : "Observed price range"), " ", range);
  const points = [];
  sample.prices.forEach((price, index) => {
    if (!Number.isFinite(price)) return;
    const x = index + 0.5;
    const y = high === low ? height / 2 : 4 + (high - price) / (high - low) * (height - 8);
    // A zero-length round stroke keeps an isolated observation visible across a gap.
    points.push(Number.isFinite(sample.prices[index - 1]) ? `L${x} ${y}` : `M${x} ${y}l0 0`);
  });
  chart.append(svgNode("path", {
    d: points.join(" "), fill: "none", stroke: "currentColor",
    "stroke-width": 2, "stroke-linecap": "round", "vector-effect": "non-scaling-stroke",
  }));
  return chart;
}

function intervalTrack(spans, sample) {
  const chart = layer(sample.prices.length, 14, sample);
  const paths = new Map();
  const end = sample.window_start + sample.prices.length;
  for (const span of spans) {
    const start = Math.max(span.start, sample.window_start);
    const stop = Math.min(span.stop, end);
    if (stop <= start) continue;
    const rect = `M${start - sample.window_start} 2h${stop - start}v10H${start - sample.window_start}Z`;
    if (!paths.has(span.label)) paths.set(span.label, []);
    paths.get(span.label).push(rect);
  }
  for (const [label, rects] of paths)
    chart.append(svgNode("path", {d: rects.join(" "), fill: colors[label] || "var(--muted)"}));
  return chart;
}

export function validationExample(direction, sample, kind) {
  const title = `Missed ${direction} interval`;
  return validationFigure(sample, title, kind === "human" ? "Human labels" : "Auto labels",
    [["Prediction", sample.prediction]]);
}

export function validationFigure(sample, title, reference, predictions, interactive = false) {
  const figure = element("figure", undefined, "validation-example");
  const start = sample.window_start, stop = start + sample.prices.length;
  const range = span => `[${span.start}, ${span.stop})`;
  const caption = element("figcaption");
  caption.append(element("bdi", sample.instrument_id), interactive ? " " : " · ");
  caption.append(element("span", `${title} [${sample.missed_start}, ${sample.missed_stop})`, "validation-value"));
  const description = element("small", "", "hint");
  const grid = element("div", undefined, "validation-example-grid");
  const tracks = [[reference, sample.reference], ...predictions];
  grid.append(element("span", "Price"), priceLine(sample, description));
  for (const [label, spans] of tracks)
    grid.append(element("span", label), intervalTrack(spans, sample));
  const axis = element("div", undefined, "validation-example-axis");
  axis.append(element("span", String(start)), element("span", "Step"), element("span", String(stop)));
  grid.append(element("span"), axis);
  const legend = element("div", undefined, "validation-example-legend");
  for (const label of new Set(tracks.flatMap(([, spans]) => spans.map(span => span.label)))) {
    const item = element("span");
    const swatch = svgNode("svg", {width: 10, height: 10, "aria-hidden": true});
    swatch.append(svgNode("rect", {width: 10, height: 10, fill: colors[label] || "var(--muted)"}));
    item.append(swatch, document.createTextNode(labels[label] || label));
    legend.append(item);
  }
  const details = element("details");
  details.append(element("summary", "Interval boundaries"));
  for (const [title, spans] of tracks) {
    const row = element("p", title + " · ");
    spans.forEach((span, index) => {
      if (index) row.append(", ");
      row.append(element("span", (labels[span.label] || span.label) + " " + range(span), "validation-value"));
    });
    details.append(row);
  }
  details.append(element("p", "Experiment · " + sample.experiment_id, "hint"));
  const prices = element(interactive ? "div" : "details"), select = element("input");
  if (!interactive) prices.append(element("summary", "Price at a step"));
  select.type = "number";
  select.min = String(start);
  select.max = String(stop - 1);
  select.value = String(Math.max(start, sample.missed_start));
  const label = element("label", "Step ");
  label.append(select);
  const reading = element("output");
  reading.setAttribute("aria-live", "polite");
  const markers = [];
  const read = () => {
    const step = select.valueAsNumber;
    if (!Number.isInteger(step) || step < start || step >= stop) {
      reading.textContent = `Choose a step from ${start} to ${stop - 1}.`;
      for (const marker of markers) marker.setAttribute("visibility", "hidden");
      return;
    }
    const value = sample.prices[step - start];
    reading.replaceChildren(Number.isFinite(value)
      ? element("bdi", `${value} ${sample.price_unit}`, "validation-value") : "Unavailable");
    if (interactive) {
      for (const marker of markers) {
        marker.setAttribute("visibility", "visible");
        marker.setAttribute("transform", `translate(${step - start + 0.5} 0)`);
      }
      for (const [name, spans] of tracks) {
        const label = spans.find(item => item.start <= step && item.stop > step)?.label;
        reading.append(element("span", name + " · " + (labels[label] || "Unavailable")));
      }
    }
  };
  if (interactive) {
    prices.className = "review-step";
    for (const chart of grid.querySelectorAll("svg")) {
      const marker = svgNode("line", {y2: chart.getAttribute("height"),
        stroke: "var(--ink)", "vector-effect": "non-scaling-stroke", "pointer-events": "none"});
      chart.append(marker);
      markers.push(marker);
      const inspect = event => {
        const box = chart.getBoundingClientRect();
        const offset = Math.floor((event.clientX - box.left) * sample.prices.length / box.width);
        const step = Math.max(start, Math.min(stop - 1, start + offset));
        if (select.valueAsNumber === step) return;
        select.value = String(step);
        read();
      };
      chart.addEventListener("pointermove", event => { if (event.pointerType === "mouse") inspect(event); });
      chart.addEventListener("click", inspect);
    }
  }
  select.addEventListener("input", read);
  read();
  prices.append(label, interactive ? "" : " · ", reading);
  figure.append(caption, description, grid, legend);
  if (interactive) figure.append(prices, details);
  else figure.append(details, prices);
  return figure;
}
