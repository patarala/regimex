import {canonicalArchitectureId} from "./training-architectures.js";

export function hasTrainingRepeats(policy, architecture) {
  const seeds = policy?.seeds;
  if (policy?.budget === "updates" && architecture !== "tcn") return false;
  return ["tcn", "segment-moe", "routed-experts"].includes(canonicalArchitectureId(architecture)) &&
    Array.isArray(seeds) && seeds.length > 1 && new Set(seeds).size === seeds.length &&
    seeds.every(seed => Number.isInteger(seed) && seed >= 0 && seed < 2 ** 32);
}

// The service verifies the full schedule. Older APIs can omit the summary.
export function repeatSummary(metrics, policy, architecture) {
  const summary = metrics?.repeat_summary;
  if (!summary || !hasTrainingRepeats(policy, architecture)) return null;
  const {count, minimum, median, maximum} = summary;
  if (count !== policy.seeds.length || maximum !== metrics.validation_segment_macro_f1 ||
      ![minimum, median, maximum].every(Number.isFinite) ||
      !(0 <= minimum && minimum <= median && median <= maximum && maximum <= 1)) return null;
  return summary;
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
