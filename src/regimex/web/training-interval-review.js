import {element, option} from "./ui.js";
import {validationFigure} from "./training-validation-example.js";
import {setText} from "./training-elements.js";

const reasons = {
  split: "Split across predictions", merged: "Merged with another interval",
  low_overlap: "Too little overlap", wrong_direction: "Different direction",
  absorbed_by_trend: "Absorbed by a trend", unavailable: "No direction predicted",
  matched: "Matched", extra: "Extra prediction",
};
const scored = new Set(["growth", "decline", "sideways"]);
const percent = new Intl.NumberFormat(undefined, {style: "percent", maximumFractionDigits: 1});

function sameGrid(a, b) {
  return a.price_unit === b.price_unit && a.prices.length === b.prices.length &&
    a.prices.every((v, i) => v === b.prices[i]) && a.reference.length === b.reference.length &&
    a.reference.every((s, i) => ["label", "start", "stop"].every(k => s[k] === b.reference[i][k]));
}

function pairedSeries(first, second) {
  if (!second) return first.series.map(item => [item]);
  const key = row => JSON.stringify([row.experiment_id, row.instrument_id]);
  const other = new Map(second.series.map(row => [key(row), row]));
  const pairs = [];
  for (const series of first.series) {
    const right = other.get(key(series));
    if (!right) continue;
    if (!sameGrid(series, right)) throw new Error("The recorded prices or labels differ between evaluations.");
    pairs.push([series, right]);
  }
  return pairs;
}

// Move forward through each ordered track once, even for many short intervals.
function trackCursor(spans) {
  let index = 0;
  return step => {
    while (spans[index]?.stop <= step) index++;
    const span = spans[index];
    return span?.start <= step ? span : null;
  };
}

export function sharedDisagreements(pairs) {
  const items = [];
  for (const tracks of pairs) {
    const [left, right] = tracks;
    const referenceAt = trackCursor(left.reference);
    const a = trackCursor(left.prediction), b = trackCursor(right.prediction);
    let current;
    for (let step = 0; step < left.prices.length; step++) {
      if (!Number.isFinite(left.prices[step])) continue;
      const reference = referenceAt(step), label = a(step)?.label;
      if (!scored.has(reference?.label) || !scored.has(label) ||
          label === reference.label || label !== b(step)?.label) continue;
      if (current?.reference === reference && current.span.label === label && current.span.stop === step) {
        current.span.stop++;
      } else {
        current = {tracks, reference, span: {label, start: step, stop: step + 1}};
        items.push(current);
      }
    }
  }
  const duration = item => item.span.stop - item.span.start;
  return items.sort((a, b) => duration(b) - duration(a));
}

function categories(pairs, distinctModels) {
  const groups = new Map();
  function add(name, item) {
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(item);
  }
  for (const tracks of pairs) {
    const [left, right] = tracks;
    for (const [index, span] of left.reference.entries()) {
      if (!scored.has(span.label)) continue;
      const item = {tracks, index, span};
      const a = span.outcome, b = right?.reference[index].outcome;
      if (right) {
        if (a !== "matched" && b === "matched") add("Only A missed", item);
        if (a === "matched" && b !== "matched") add("Only B missed", item);
        if (a !== "matched" && b !== "matched") add("Both missed", item);
        if (a === "matched" && b === "matched") {
          const x = left.prediction[span.match], y = right.prediction[right.reference[index].match];
          if (x.start !== y.start || x.stop !== y.stop) add("Different boundaries", item);
        }
      } else if (a !== "matched") add("All misses", item);
      for (const reason of new Set([a, b]))
        if (reason && reason !== "matched") add(reasons[reason], item);
      if (span.price_steps || span.duration_steps) add("Sensitive labels", item);
      add("All reference intervals", item);
    }
    tracks.forEach((track, i) => {
      for (const j of track.extras) {
        const name = right ? "Extra predictions in " + (i ? "B" : "A") : "Extra predictions";
        add(name, {tracks, span: track.prediction[j], extra: i});
      }
    });
  }
  if (distinctModels) {
    const items = sharedDisagreements(pairs);
    if (items.length) groups.set("Shared disagreements", items);
  }
  return groups;
}

function explain(span, track) {
  if (span.outcome !== "matched") return reasons[span.outcome];
  const prediction = track.prediction[span.match];
  return `Matched [${prediction.start}, ${prediction.stop})`;
}

function windowFigure(item, kind, context) {
  const {tracks, span, index, extra, reference} = item;
  const [first, second] = tracks;
  const margin = Math.max(context, Math.ceil((span.stop - span.start) / 2));
  const start = Math.max(0, span.start - margin);
  const stop = Math.min(first.prices.length, span.stop + margin);
  const visible = spans => spans.filter(s => s.start < stop && s.stop > start);
  const sample = {
    ...first, prices: first.prices.slice(start, stop), reference: visible(first.reference),
    window_start: start, missed_start: span.start, missed_stop: span.stop,
  };
  const names = second ? ["A", "B"] : ["Prediction"];
  const title = extra != null ? "Extra prediction" + (second ? " in " + names[extra] : "")
    : reference ? "A and B" : "Reference";
  const caption = `${title} · ${span.label}`;
  const figure = validationFigure(sample, caption, kind === "human" ? "Human labels" : "Reference",
    tracks.map((track, i) => [names[i], visible(track.prediction)]), true);
  if (reference) {
    const steps = span.stop - span.start;
    const summary = element("div", "", "review-outcomes");
    summary.append(element("span", `Reference · ${reference.label} [${reference.start}, ${reference.stop})`),
      element("span", `${steps} observed ${steps === 1 ? "step" : "steps"}`));
    figure.querySelector("figcaption").after(summary);
    summary.after(element("p", "Longest spans first. Both models can make the same mistake. Check the prices and labeling rules.", "hint"));
  } else if (extra == null) {
    const outcomes = element("div", "", "review-outcomes");
    const results = tracks.map(track => explain(track.reference[index], track));
    if (second && results[0] === results[1])
      outcomes.append(element("span", "Both · " + results[0]));
    else results.forEach((result, i) =>
      outcomes.append(element("span", (second ? names[i] + " · " : "") + result)));
    figure.querySelector("figcaption").after(outcomes);
    if (span.price_steps || span.duration_steps) {
      const text = [
        span.price_steps && `Price or threshold changes affected ${span.price_steps} of ${span.stop - span.start} steps.`,
        span.duration_steps && `Changing minimum duration affected ${span.duration_steps} of ${span.stop - span.start} steps.`,
      ].filter(Boolean);
      outcomes.after(element("p", text.join(" "), "hint"));
    }
  }
  return figure;
}

function totals(outcomes) {
  const {matched = 0, extra = 0, ...rest} = outcomes;
  const missed = Object.values(rest).reduce((a, b) => a + b, 0);
  return `${matched} matched · ${missed} missed · ${extra} extra`;
}

export function reviewExplorer(referenceKind, first, second = null, headings = [], distinctModels = false) {
  const panel = element("section", "", "interval-review");
  panel.setAttribute("aria-label", "Interval review");
  panel.append(element("h3", "Interval review"));
  const summary = element("div", "", "review-outcomes");
  if (second) {
    for (const [i, report] of [first, second].entries()) {
      const counts = element("div");
      counts.append(element("strong", headings[i].name), element("span", totals(report.outcomes)));
      summary.append(counts);
    }
  } else summary.textContent = totals(first.outcomes);
  panel.append(summary);
  const pairs = pairedSeries(first, second);
  const groups = categories(pairs, distinctModels);
  if (!groups.size) {
    panel.append(element("p", "No intervals available to inspect.", "hint"));
    return panel;
  }
  if (pairs.length < first.total_series)
    panel.append(element("p", `Charts cover ${pairs.length} of ${first.total_series} series. Counts above cover all series.`, "hint"));
  const filter = element("select");
  filter.setAttribute("aria-label", "Intervals to inspect");
  const priority = ["Only A missed", "Only B missed", "Different boundaries", "Both missed", "All misses",
    "Shared disagreements", "Sensitive labels", "Extra predictions", "Extra predictions in A",
    "Extra predictions in B", ...Object.values(reasons), "All reference intervals"];
  for (const name of priority)
    if (groups.has(name)) filter.append(option(name, `${name} (${groups.get(name).length})`));
  const previous = element("button", "Previous", "quiet"), next = element("button", "Next", "quiet");
  previous.type = next.type = "button";
  previous.setAttribute("aria-label", "Previous interval");
  next.setAttribute("aria-label", "Next interval");
  const number = element("input");
  number.type = "number";
  number.min = "1";
  number.setAttribute("aria-label", "Interval number");
  const count = element("span");
  const toolbar = element("div", "", "review-controls");
  const navigation = element("div");
  navigation.append(previous, number, count, next);
  toolbar.append(filter, navigation);
  const content = element("div");
  panel.append(toolbar, content);
  let current = 0;
  function show(index) {
    const items = groups.get(filter.value);
    current = index;
    const item = items[index];
    previous.disabled = !index;
    next.disabled = index === items.length - 1;
    navigation.hidden = items.length === 1;
    number.value = String(index + 1);
    number.max = String(items.length);
    count.textContent = `of ${items.length}`;
    content.replaceChildren(windowFigure(item, referenceKind, first.context_steps || 32));
  }
  function jump() {
    const index = number.valueAsNumber - 1;
    if (number.validity.valid && Number.isInteger(index) && index !== current) show(index);
    else number.value = String(current + 1);
  }
  previous.addEventListener("click", () => show(current - 1));
  next.addEventListener("click", () => show(current + 1));
  number.addEventListener("change", jump);
  number.addEventListener("keydown", event => {
    if (event.key === "Escape") number.value = String(current + 1);
    if (event.key === "Enter") jump();
  });
  filter.addEventListener("change", () => show(0));
  show(0);
  return panel;
}

export function calibrationDetails(diagnostic) {
  const details = element("details", "", "review-calibration");
  details.append(element("summary", "Confidence before interval decoding"));
  details.append(element("p", `Across ${diagnostic.step_count.toLocaleString()} labeled steps · ` +
    `Calibration error ${percent.format(diagnostic.expected_calibration_error)} · ` +
    `Brier score ${diagnostic.brier.toFixed(4)}`, "hint"));
  const table = element("table");
  const row = table.createTHead().insertRow();
  for (const name of ["Confidence range", "Steps", "Mean confidence", "Correct"])
    row.append(element("th", name));
  const body = table.createTBody();
  for (const bin of diagnostic.bins) {
    const record = body.insertRow();
    record.append(element("th", percent.format(bin.lower) + "–" + percent.format(bin.upper)));
    for (const text of [bin.steps.toLocaleString(), percent.format(bin.confidence), percent.format(bin.accuracy)])
      record.insertCell().textContent = text;
  }
  const wrapper = element("div", "", "training-values");
  wrapper.append(table);
  details.append(wrapper);
  return details;
}

export function pairedReview(session, ids, runs, headings) {
  const panel = element("div");
  const button = element("button", "Compare intervals", "quiet");
  button.type = "button";
  button.setAttribute("aria-expanded", "false");
  const status = element("p", "", "hint");
  status.setAttribute("role", "status");
  status.hidden = true;
  const content = element("div");
  panel.append(button, status, content);
  let request;
  button.addEventListener("click", async () => {
    if (request) return;
    if (content.childElementCount) {
      content.hidden = !content.hidden;
      button.textContent = content.hidden ? "Compare intervals" : "Hide intervals";
      button.setAttribute("aria-expanded", String(!content.hidden));
      return;
    }
    request = new AbortController();
    const timer = setTimeout(() => request.abort(), 30000);
    button.disabled = true;
    status.hidden = false;
    status.textContent = "Loading validation intervals…";
    try {
      const reports = await Promise.all(ids.map(id => session.json(
        "/api/v1/evaluations/" + encodeURIComponent(id) + "/result", {signal: request.signal})));
      if (!panel.isConnected) return;
      const [a, b] = reports;
      if (reports.some((report, i) => report.scope !== "fixed_model_validation" || report.benchmark_id != null ||
          !report.model_version_id || report.model_version_id !== runs[i].training.model_version_id) ||
          ["reference_kind", "dataset_sha256", "reference_sha256"].some(key => !a[key] || a[key] !== b[key]))
        throw new Error("The returned evaluations do not match these runs and validation labels.");
      const left = a.validation_examples?.review, right = b.validation_examples?.review;
      if (!left || !right) {
        status.textContent = "One or both evaluations were saved without interval tracks.";
        button.hidden = true;
        return;
      }
      const distinctModels = a.model_version_id !== b.model_version_id &&
        (!a.bundle_sha256 || a.bundle_sha256 !== b.bundle_sha256);
      content.append(reviewExplorer(a.reference_kind, left, right, headings, distinctModels));
      status.hidden = true;
      button.textContent = "Hide intervals";
      button.setAttribute("aria-expanded", "true");
    } catch (error) {
      if (panel.isConnected)
        status.textContent = request.signal.aborted ? "Interval comparison timed out. Try again." : error.message;
      request.abort();
    } finally {
      clearTimeout(timer);
      request = null;
      button.disabled = false;
    }
  });
  function updateHeadings(names) {
    headings = names;
    content.querySelectorAll(".review-outcomes strong").forEach((node, i) => setText(node, names[i].name));
  }
  return {panel, updateHeadings, dispose() { request?.abort(); panel.remove(); }};
}
