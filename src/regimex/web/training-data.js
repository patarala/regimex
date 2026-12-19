export const defaultProfile = "direction-32/2.2";
export const trainingProfiles = new Map([
  [defaultProfile, "Standard (2.2)"],
  ["direction-32/2.3", "Exact (2.3)"],
]);

export function shortId(id) {
  const hex = /^(?:dataset|reference)-([0-9a-f]+)$/.exec(id)?.[1];
  return hex && (hex.length === 32 || hex.length === 40) ? hex.slice(0, 8) : id;
}

export function datasetName(id) {
  const key = shortId(id);
  return key === id ? id : "Dataset\u00a0" + key;
}

function referenceProfile(row) {
  return row.analysis_profile_id ?? (row.current_training_profile ? defaultProfile : null);
}

function referenceChoices(rows, partition, profile) {
  return rows.filter(row => row.partition === partition && referenceProfile(row) === profile)
    .map(row => [row.reference_set_id, [
      row.kind === "automatic" ? "Automatic" : "Human", row.policy, row.reviewer, shortId(row.reference_set_id),
    ].filter(Boolean).join(" · ")]);
}

export async function datasetOptions({session, eachPage}, dataset, valid, preferred) {
  const query = "?dataset_id=" + encodeURIComponent(dataset);
  function benchmarks(profile) {
    const filter = profile === defaultProfile ? "" : "&analysis_profile_id=" + encodeURIComponent(profile);
    return session.json("/api/v1/training-options/benchmarks" + query + filter);
  }
  // Start the usual pair of reads together. A newly selected dataset can
  // require a different decoder than the one the user was working with.
  const initial = trainingProfiles.has(preferred) ? preferred : defaultProfile;
  const [references, first] = await Promise.all([
    eachPage("/api/v1/reference-sets" + query, valid), benchmarks(initial),
  ]);
  if (!valid()) return;
  const partitions = new Map();
  for (const row of references) {
    const profile = referenceProfile(row);
    if (!trainingProfiles.has(profile) || !["train", "validation"].includes(row.partition)) continue;
    if (!partitions.has(profile)) partitions.set(profile, new Set());
    partitions.get(profile).add(row.partition);
  }
  const profiles = Array.from(trainingProfiles).filter(([id]) => partitions.has(id));
  const complete = profiles.find(([id]) => partitions.get(id).size === 2);
  const profile = partitions.has(preferred) ? preferred : complete?.[0] ?? profiles[0]?.[0] ?? defaultProfile;
  const result = profile === initial ? first : await benchmarks(profile);
  if ((result.analysis_profile_id ?? defaultProfile) !== profile)
    throw new Error("The reserved benchmarks use a different interval decoder. Refresh the training options.");
  return {
    profile, profiles,
    "training-labels": referenceChoices(references, "train", profile),
    "training-validation": referenceChoices(references, "validation", profile),
    "training-benchmark": result.benchmark_ids.map(id => [id, id]),
  };
}
