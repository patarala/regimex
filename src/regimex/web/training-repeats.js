import {canonicalArchitectureId} from "./training-architectures.js";

export function hasTrainingRepeats(policy, architecture) {
  const seeds = policy?.seeds;
  return ["tcn", "segment-moe", "routed-experts"].includes(canonicalArchitectureId(architecture)) &&
    Array.isArray(seeds) && seeds.length > 1 && new Set(seeds).size === seeds.length &&
    seeds.every(seed => Number.isInteger(seed) && seed >= 0 && seed < 2 ** 32);
}

const positive = value => Number.isSafeInteger(value) && value > 0;

// Each seed contributes one checkpoint, even when patience gives the repeats different lengths.
// Older saved histories can lack a best step or the entire list of stopping reasons.
export function repeatSummary(metrics, policy, architecture) {
  if (!metrics?.history || !hasTrainingRepeats(policy, architecture)) return null;
  const updates = policy.budget === "updates", unit = updates ? "update" : "epoch";
  const budget = updates ? policy.updates : policy.epochs;
  const rows = metrics.history[unit + "s"], outcomes = metrics.repeat_outcomes ?? [];
  if (!positive(budget) || !Array.isArray(rows) ||
      !Array.isArray(outcomes) || (outcomes.length && outcomes.length !== policy.seeds.length)) return null;
  if (metrics.mixed_validation &&
      metrics.mixed_validation.equal_source_macro_f1 !== metrics.validation_segment_macro_f1) return null;
  if (updates) {
    const steps = policy.validation_updates;
    if (architecture !== "tcn" || !Array.isArray(steps) || steps.at(-1) !== budget ||
        steps.some((step, i) => !positive(step) || (i && step <= steps[i - 1]))) return null;
  } else if (!positive(policy.validation_interval) || !positive(policy.patience)) return null;
  const checks = updates ? new Set(policy.validation_updates) : null;
  const scores = [];
  let index = 0;
  for (const seed of policy.seeds) {
    let best = -1, bestStep, missed = 0;
    for (let step = 1; step <= budget; step++) {
      const row = rows[index++];
      if (row?.seed !== seed || row[unit] !== step) return null;
      const value = row.validation_segment_macro_f1;
      const scheduled = updates ? checks.has(step)
        : step === 1 || step === budget || step % policy.validation_interval === 0;
      if (scheduled) {
        if (!Number.isFinite(value) || value < 0 || value > 1) return null;
        if (value > best) {
          best = value;
          bestStep = step;
          missed = 0;
        } else missed++;
      } else if (value != null) return null;
      if (step === budget || (!updates && missed >= policy.patience)) {
        const outcome = outcomes[scores.length];
        const reason = step < budget ? "early_stopping" : unit + "_limit";
        if (outcomes.length && (outcome?.seed !== seed || outcome.step !== step || outcome.reason !== reason ||
            (outcome.best_step != null && outcome.best_step !== bestStep))) return null;
        break;
      }
    }
    scores.push(best);
  }
  const maximum = Math.max(...scores);
  if (index !== rows.length || maximum !== metrics.validation_segment_macro_f1 ||
      policy.seeds[scores.indexOf(maximum)] !== metrics.selected_seed) return null;
  scores.sort((a, b) => a - b);
  const count = scores.length, middle = Math.floor(count / 2);
  const median = count % 2 ? scores[middle] : (scores[middle - 1] + scores[middle]) / 2;
  return {count, minimum: scores[0], median, maximum};
}

// Preserve nonzero differences and avoid rounding imperfect scores to one.
export function scoreLabels(values) {
  const labels = values.map(value => {
    const text = value.toFixed(4);
    return (value > 0 && text === "0.0000") || (value < 1 && text === "1.0000") ? String(value) : text;
  });
  return new Set(values).size === new Set(labels).size ? labels : values.map(String);
}

export function repeatLabel({count, minimum, median, maximum}) {
  const [low, center, high] = scoreLabels([minimum, median, maximum]);
  return `${count} seeds · median ${center} · range ${low} to ${high}`;
}
