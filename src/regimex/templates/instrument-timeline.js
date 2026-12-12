"use strict";

const directionSymbols = { growth: "↗", decline: "↘", sideways: "→", no_trades: "—", insufficient_data: "—" };

// Plotly clamps linear axes to its FP_SAFE limit before drawing.
const plotlyAxisLimit = Number.MAX_VALUE * 1e-4;

function needsObservationScaling(values) {
  return values.some(value => value > plotlyAxisLimit / 2);
}

function prepareObservationAxis(traces, axis, revision) {
  // Leave room for autorange padding. Even the smallest positive observation
  // allowed by the 18-place export precision stays normal after this scaling.
  const scaled = traces.some(trace => trace.visible !== false && needsObservationScaling(trace.y));
  const divisor = 1e280;
  // A zoom in scaled units cannot survive a change back to the original units.
  axis.uirevision = JSON.stringify([revision, scaled]);
  if (scaled) axis.title.text = `${divisor} × ${axis.title.text}`;
  for (const trace of traces) {
    // Axis tick formatting can turn distinct prices into identical hover labels.
    if (trace.hovertemplate)
      trace.hovertext = trace.y.map(value => value == null ? "" : String(value));
    if (scaled) trace.y = trace.y.map(value => value == null ? null : value / divisor);
  }
}

function plotLabel(value) {
  return String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

function instrumentLanes(sequences, selected, colors, boundary, timeUnit) {
  const states = new Map();
  const labels = [];
  sequences.forEach((sequence, lane) => {
    const id = sequence.instrument_id;
    const characters = Array.from(id);
    const short = plotLabel(characters.length > 10 ? characters.slice(0, 9).join("") + "…" : id);
    labels.push(sequences.length === 1 ? "Prediction" : id === selected ? "<b>" + short + "</b>" : short);
    for (const interval of sequence.intervals) {
      const state = interval.direction || interval.status;
      if (!states.has(state)) states.set(state, []);
      states.get(state).push({ lane, interval });
    }
  });
  const traces = [];
  for (const [state, symbol] of Object.entries(directionSymbols)) {
    const pieces = states.get(state);
    if (!pieces) continue;
    const name = symbol + " " + state.replaceAll("_", " ");
    traces.push({
      type: "bar", orientation: "h", name, meta: "instrument-lane",
      y: pieces.map(({ lane }) => lane),
      base: pieces.map(({ interval }) => boundary(interval.start)),
      x: pieces.map(({ interval }) => boundary(interval.stop) - boundary(interval.start)),
      customdata: pieces.map(({ interval }) => [interval.start, interval.stop]),
      width: 0.65, marker: { color: colors[state], line: { color: colors.paper, width: 1 } },
      text: pieces.map(() => symbol), textposition: "inside", insidetextanchor: "middle",
      hovertext: pieces.map(({ lane, interval }) => {
        const time = timeUnit ? "<br>" + plotLabel(timeUnit) + " [" +
          boundary(interval.start) + ", " + boundary(interval.stop) + ")" : "";
        return plotLabel(sequences[lane].instrument_id) + " · " + name +
          "<br>Steps [" + interval.start + ", " + interval.stop + ")" + time;
      }),
      hovertemplate: "%{hovertext}<extra></extra>",
    });
  }
  return {
    traces,
    axis: {
      type: "linear", fixedrange: true, showgrid: false, zeroline: false,
      tickmode: "array", tickvals: labels.map((_, index) => index), ticktext: labels,
      range: [labels.length - 0.5, -0.5],
    },
  };
}

function instrumentLanePoint(event) {
  return event.points.find((point) => point.data.meta === "instrument-lane");
}

function isolatedObservationSteps(values) {
  const steps = [];
  for (let i = 0; i < values.length; i++) {
    if (values[i] != null && values[i - 1] == null && values[i + 1] == null) steps.push(i);
  }
  return steps;
}

function unavailableLanes(fields, stepCount, valueAt, boundary, colors) {
  const traces = [];
  const stateFields = {last_price: "price_state", best_bid: "bid_state", best_ask: "ask_state"};
  const knownAbsence = {empty: "Empty book side", no_execution: "No execution in this bin"};
  fields.forEach((field, lane) => {
    const name = field.replaceAll("_", " ");
    const trace = {
      type: "bar", orientation: "h", name, showlegend: false, width: 0.6,
      x: [], y: [], base: [], hovertext: [],
      marker: {color: [], pattern: {shape: [], solidity: 0.45}},
      hovertemplate: "%{hovertext}<extra></extra>",
    };
    const stateField = stateFields[field];
    let start = 0;
    while (start < stepCount) {
      if (valueAt(field, start) !== null) {
        start++;
        continue;
      }
      const state = stateField ? valueAt(stateField, start) : null;
      let stop = start + 1;
      while (stop < stepCount && valueAt(field, stop) === null &&
          (!stateField || valueAt(stateField, stop) === state)) {
        stop++;
      }
      const absence = knownAbsence[state];
      trace.base.push(boundary(start));
      trace.x.push(boundary(stop) - boundary(start));
      trace.y.push(lane);
      trace.marker.color.push(absence ? colors.no_trades : colors.unknown);
      trace.marker.pattern.shape.push(absence ? "/" : "");
      trace.hovertext.push(name + "<br>Steps [" + start + ", " + stop + ")<br>" +
        (absence || "Unknown observation"));
      start = stop;
    }
    traces.push(trace);
  });
  return traces;
}
