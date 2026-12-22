"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const {repeatLabel, repeatSummary} = require("../src/regimex/web/training-repeats.js");

const policy = {seeds: [11, 23, 47]};
const summary = {count: 3, minimum: 0, median: 0.6, maximum: 0.9};
const metrics = {validation_segment_macro_f1: 0.9, repeat_summary: summary};

test("a compact summary displays without loading the training history", () => {
  for (const architecture of ["tcn", "segment-moe", "routed-experts"]) {
    assert.deepEqual(repeatSummary(metrics, policy, architecture), summary);
    assert.deepEqual(repeatSummary({...metrics, history: {epochs: []}}, policy, architecture), summary);
  }
  const updates = {budget: "updates", seeds: [0, 23]};
  const result = {...metrics, repeat_summary: {...summary, count: 2, median: 0.45}};
  assert.deepEqual(repeatSummary(result, updates, "tcn"), result.repeat_summary);
  assert.equal(repeatSummary(result, updates, "segment-moe"), null);
});

test("old responses, unsupported models and inconsistent summaries stay hidden", () => {
  for (const repeat_summary of [
    undefined, null, {}, {...summary, count: 2}, {...summary, maximum: 0.95},
    {...summary, median: 1}, {...summary, minimum: 0.7}, {...summary, minimum: -0.01},
    ...[undefined, null, false, "0", Infinity, NaN].map(median => ({...summary, median})),
  ]) assert.equal(repeatSummary({...metrics, repeat_summary}, policy, "tcn"), null);
  const invalid = {validation_segment_macro_f1: 1.1, repeat_summary: {...summary, maximum: 1.1}};
  assert.equal(repeatSummary(invalid, policy, "tcn"), null);
  for (const architecture of ["adaptive", "baseline", "custom", "persistence"])
    assert.equal(repeatSummary(metrics, policy, architecture), null);
  for (const seeds of [[23], [11, 23, 11], [11, 23, 47, 53], [11, 23, -1]])
    assert.equal(repeatSummary(metrics, {seeds}, "tcn"), null);
});

test("small differences between seeds remain visible", () => {
  assert.equal(repeatLabel({count: 3, minimum: 0.54321, median: 0.54322, maximum: 0.54323}),
    "3 seeds · median 0.54322 · range 0.54321 to 0.54323");
});
