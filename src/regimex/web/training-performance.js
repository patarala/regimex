import {element} from "./ui.js";
import {svgNode} from "./elements.js";

const milliseconds = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 4});

export function duration(seconds) {
  if (seconds > 0 && seconds < 1) return "<1 s";
  const whole = Math.floor(seconds);
  if (whole < 60) return whole + " s";
  const minutes = Math.floor(whole / 60);
  if (minutes < 60) return minutes + " min " + whole % 60 + " s";
  return Math.floor(minutes / 60) + " h " + minutes % 60 + " min";
}

export function predictionTime(stats) {
  const seconds = stats?.verification_predict_seconds;
  if (!Number.isFinite(seconds) || seconds < 0 || !(stats.validation_rows > 0)) return null;
  return 1e6 * seconds / stats.validation_rows;
}

export function predictionLabel(stats) {
  const time = predictionTime(stats);
  return time === null ? null : milliseconds.format(time) + " ms";
}

export function warmPredictionLabel(stats) {
  const warm = stats?.warm_inference;
  if (warm?.status === "time_budget") return "Insufficient time remaining";
  if (warm?.status === "failed") return "Measurement failed";
  if (warm?.status !== "measured" || !Number.isFinite(warm.median_ms) || warm.median_ms < 0 ||
      !Number.isFinite(warm.p95_ms) || warm.p95_ms < warm.median_ms || warm.timed_passes !== 20 ||
      warm.warmup_passes !== 1 || !Number.isInteger(warm.sample_rows) || warm.sample_rows < 1) return null;
  return "Median " + milliseconds.format(warm.median_ms) + " ms · p95 " + milliseconds.format(warm.p95_ms) +
    " ms · " + warm.timed_passes + " passes after 1 warm-up on the first validation instrument (" +
    warm.sample_rows.toLocaleString() + " steps)";
}

export function peakMemory(stats) {
  return stats?.peak_rss_bytes ? Math.ceil(stats.peak_rss_bytes / 2 ** 20).toLocaleString() + " MiB" : null;
}

// Label crowded points without displacing their measurements. The table keeps
// every value readable even when multiple runs land at the exact same position.
function pointLabel(point, points, labels, width, height) {
  const {x, y, radius} = point;
  for (let distance = radius + 12; distance < height; distance += 14) {
    for (let direction = 0; direction < 12; direction++) {
      const angle = direction * Math.PI / 6;
      const left = x + Math.cos(angle) * distance, top = y + Math.sin(angle) * distance;
      if (left < 58 || left > width - 10 || top < 11 || top > height - 31) continue;
      if (points.some(p => Math.hypot(p.x - left, p.y - top) < p.radius + 9) ||
          labels.some(p => Math.hypot(p.x - left, p.y - top) < 18)) continue;
      return {x: left, y: top};
    }
  }
  return null;
}

function draw(chart, rows) {
  const width = Math.max(220, chart.clientWidth), height = 220;
  const left = 51, top = 18, bottom = height - 26, right = width - 20;
  const slowest = Math.max(...rows.map(p => p.time));
  const xmax = Math.max(0.001, slowest);
  const low = Math.max(0, Math.floor(Math.min(...rows.map(p => p.f1)) * 50 - 0.5) / 50);
  const high = Math.min(1, Math.ceil(Math.max(...rows.map(p => p.f1)) * 50 + 0.5) / 50);
  const maxBytes = Math.max(1, ...rows.map(p => p.memory ?? 0));
  const points = rows.map(row => ({...row,
    x: left + (right - left) * row.time / xmax, y: top + (bottom - top) * (high - row.f1) / (high - low),
    radius: row.memory ? 14 * Math.sqrt(row.memory / maxBytes) : 6,
  }));
  function tick(x, y, value, anchor = "middle") {
    return svgNode("text", {x, y, "text-anchor": anchor, fill: "var(--muted)", "font-size": 12}, value);
  }
  const axes = [];
  for (let i = 0; i <= 4; i++) {
    const y = top + (bottom - top) * i / 4;
    axes.push(svgNode("line", {x1: left, y1: y, x2: width, y2: y, stroke: "var(--border)"}),
      tick(left - 8, y + 4, (high - (high - low) * i / 4).toFixed(3), "end"));
  }
  const count = width < 440 ? 2 : 4;
  for (let i = 0; i <= count; i++) {
    axes.push(tick(left + (right - left) * i / count, height - 4,
      milliseconds.format(xmax * i / count), i === count ? "end" : "middle"));
  }
  const markers = [], labels = [];
  for (const point of points) {
    const label = pointLabel(point, points, labels, width, height);
    const {x, y, radius, memory, index} = point;
    if (label) {
      labels.push(label);
      axes.push(svgNode("line", {x1: x, y1: y, x2: label.x, y2: label.y, stroke: "var(--muted)"}));
      markers.push(svgNode("text", {...label, dy: 4, "text-anchor": "middle", fill: "var(--ink)",
        stroke: "var(--paper)", "paint-order": "stroke", "stroke-width": 5, "font-size": 13, "font-weight": 600}, index));
    }
    const dot = svgNode("circle", {cx: x, cy: y, r: radius, stroke: "var(--accent)", "stroke-width": 1.5,
      fill: memory ? "var(--accent)" : "var(--paper)", "fill-opacity": memory ? 0.3 : 1});
    dot.append(svgNode("title", {}, "Run " + index + " · " + point.f1.toFixed(4) + " · " +
      milliseconds.format(point.time) + " ms"));
    markers.push(dot);
  }
  chart.replaceChildren(...axes, ...markers);
}

export function createPerformancePlot(container) {
  const chart = svgNode("svg", {width: "100%", height: 220, "aria-hidden": true});
  let points = [], last = "";
  const resize = new ResizeObserver(() => { if (points.length) draw(chart, points); });
  function close() {
    points = [];
    last = "";
    resize.disconnect();
    container.replaceChildren();
    container.hidden = true;
  }
  function show(items) {
    const rows = items.map((run, index) => ({
      index: index + 1, f1: run.output?.validation_segment_macro_f1,
      time: predictionTime(run.statistics), memory: run.statistics?.peak_rss_bytes,
    })).filter(p => Number.isFinite(p.f1) && p.time !== null);
    if (rows.length < 2) return close();
    const signature = JSON.stringify(rows);
    if (last === signature) return;
    points = rows;
    last = signature;
    const metric = items[0].training.selection_protocol ? "Equal-source validation interval macro-F1" : "Validation interval macro-F1";
    const caption = element("p", "Prediction time (ms per 1k steps)", "group-x-axis");
    const resource = rows.some(p => p.memory) ? " Circle area shows peak worker memory during training." : "";
    const help = element("p", "One prediction pass with restored weights, excluding model loading and decoding." + resource, "hint");
    if (items.some(r => r.training.inference_runtime?.threads !== items[0].training.inference_runtime?.threads))
      help.append(" Runs used different thread counts.");
    container.hidden = false;
    container.replaceChildren(element("h3", metric), chart, caption, help);
    draw(chart, points);
    resize.observe(chart);
  }
  return {close, show};
}
