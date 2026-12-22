"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const {repeatLabel, repeatSummary} = require("../src/regimex/web/training-repeats.js");

const policy = {epochs: 4, validation_interval: 2, patience: 1, seeds: [11, 23, 47]};
function epochs(seed, scores) {
  return scores.map((value, i) => ({seed, epoch: i + 1, validation_segment_macro_f1: value}));
}
const metrics = {
  selected_seed: 23, validation_segment_macro_f1: 0.9,
  history: {epochs: [
    ...epochs(11, [0.6, 0.5]),
    ...epochs(23, [0.7, 0.9, null, 0.8]),
    ...epochs(47, [0, 0]),
  ]},
  repeat_outcomes: [
    {seed: 11, step: 2, reason: "early_stopping", best_step: 1},
    {seed: 23, step: 4, reason: "epoch_limit", best_step: 2},
    {seed: 47, step: 2, reason: "early_stopping", best_step: 1},
  ],
};

test("each completed seed contributes its first best validation checkpoint, including zero", () => {
  for (const architecture of ["tcn", "segment-moe", "persistence", "routed-experts"]) {
    const expected = {count: 3, minimum: 0, median: 0.6, maximum: 0.9};
    assert.deepEqual(repeatSummary(metrics, policy, architecture), expected);
    const legacy = structuredClone(metrics);
    for (const outcome of legacy.repeat_outcomes) delete outcome.best_step;
    assert.deepEqual(repeatSummary(legacy, policy, architecture), expected);
    delete legacy.repeat_outcomes;
    assert.deepEqual(repeatSummary(legacy, policy, architecture), expected);
  }
});

test("fixed-update TCN uses scheduled checks only and averages the two middle scores", () => {
  const budget = {budget: "updates", seeds: [0, 23], updates: 3, validation_updates: [2, 3]};
  const result = {
    selected_seed: 0, validation_segment_macro_f1: 0.75,
    history: {updates: [
      {seed: 0, update: 1}, {seed: 0, update: 2, validation_segment_macro_f1: 0.75},
      {seed: 0, update: 3, validation_segment_macro_f1: 0.5},
      {seed: 23, update: 1}, {seed: 23, update: 2, validation_segment_macro_f1: 0.125},
      {seed: 23, update: 3, validation_segment_macro_f1: 0.25},
    ]},
  };
  assert.deepEqual(repeatSummary(result, budget, "tcn"),
    {count: 2, minimum: 0.25, median: 0.5, maximum: 0.75});
  assert.equal(repeatSummary(result, budget, "segment-moe"), null);
  result.history.updates.pop();
  assert.equal(repeatSummary(result, budget, "tcn"), null);
});

test("partial, undefined or inconsistent measurements never produce a range", () => {
  for (const change of [
    m => { m.history = null; },
    m => { m.history.epochs.pop(); },
    m => { m.history.epochs.splice(4, 1); },
    m => { m.history.epochs[4].validation_segment_macro_f1 = 0.25; },
    m => { m.history.epochs[4].seed = 11; },
    m => { m.history.epochs[1].epoch = 1; },
    m => { m.repeat_outcomes.pop(); },
    m => { m.repeat_outcomes[0].reason = "epoch_limit"; },
    m => { m.repeat_outcomes[2].best_step = 2; },
    m => { m.selected_seed = 11; },
    m => { m.validation_segment_macro_f1 = 0.99; },
    m => { m.mixed_validation = {equal_source_macro_f1: null}; },
    ...[undefined, null, false, "0", -1, 1.01, Infinity, NaN].map(value =>
      m => { m.history.epochs.at(-1).validation_segment_macro_f1 = value; }),
  ]) {
    const result = structuredClone(metrics);
    change(result);
    assert.equal(repeatSummary(result, policy, "tcn"), null, String(change));
  }
  for (const architecture of ["adaptive", "baseline", "custom"])
    assert.equal(repeatSummary(metrics, policy, architecture), null);
  for (const seeds of [[23], [11, 23, 11], [11, 23, 47, 53]])
    assert.equal(repeatSummary(metrics, {...policy, seeds}, "tcn"), null);
});

test("small differences between seeds remain visible", () => {
  assert.equal(repeatLabel({count: 3, minimum: 0.54321, median: 0.54322, maximum: 0.54323}),
    "3 seeds · median 0.54322 · range 0.54321 to 0.54323");
});
