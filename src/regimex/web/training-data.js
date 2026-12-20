import {shortId} from "./choices.js";

export const defaultProfile = "direction-32/2.2";
export const trainingProfiles = new Map([
  [defaultProfile, "Standard (2.2)"],
  ["direction-32/2.3", "Exact (2.3)"],
]);

export function datasetName(id) {
  const key = shortId(id);
  return key === id ? id : "Dataset\u00a0" + key;
}

export function datasetChoice({dataset_id: id, partitions}) {
  const counts = partitions.train + " train · " + partitions.validation + " validation";
  return [id, shortId(id) + " · " + counts, counts + "\n" + id];
}

function referenceProfile(row) {
  return row.analysis_profile_id ?? (row.current_training_profile ? defaultProfile : null);
}

function referenceChoices(rows, partition, profile) {
  return rows.filter(row => row.partition === partition && referenceProfile(row) === profile)
    .map(row => {
      const kind = row.kind === "automatic" ? "Automatic" : "Human";
      const source = [kind, row.policy, row.reviewer].filter(Boolean).join(" · ");
      return [row.reference_set_id, shortId(row.reference_set_id) + " · " + kind,
        source + "\n" + row.reference_set_id];
    });
}

function decoderChoices(references, selected) {
  const partitions = new Map();
  for (const row of references) {
    const profile = referenceProfile(row);
    if (!trainingProfiles.has(profile) || !["train", "validation"].includes(row.partition)) continue;
    if (!partitions.has(profile)) partitions.set(profile, new Set());
    partitions.get(profile).add(row.partition);
  }
  const profiles = Array.from(trainingProfiles).filter(([id]) => id === selected || partitions.has(id));
  // Keep the user's choice even if a reference disappeared while the form was closed.
  if (selected) return {profiles, candidates: [selected]};
  const complete = profiles.map(([id]) => id).filter(id => partitions.get(id).size === 2);
  return {profiles, candidates: complete.length ? complete : [profiles[0]?.[0] ?? defaultProfile]};
}

export async function datasetOptions({session, eachPage}, dataset, valid, preferred) {
  const query = "?dataset_id=" + encodeURIComponent(dataset);
  async function benchmarks(profile) {
    const filter = profile === defaultProfile ? "" : "&analysis_profile_id=" + encodeURIComponent(profile);
    const result = await session.json("/api/v1/training-options/benchmarks" + query + filter);
    if (result.analysis_profile_id == null && profile !== defaultProfile)
      throw new Error("The requested interval decoder is unavailable on this server.");
    if ((result.analysis_profile_id ?? defaultProfile) !== profile)
      throw new Error("The reserved benchmarks use a different interval decoder. Refresh the training options.");
    return result.benchmark_ids;
  }
  const selected = trainingProfiles.has(preferred) ? preferred : undefined;
  const initial = selected ?? defaultProfile;
  const [references, first] = await Promise.all([
    eachPage("/api/v1/reference-sets" + query, valid), benchmarks(initial),
  ]);
  if (!valid()) return;
  const {profiles, candidates} = decoderChoices(references, selected);
  // Query another compatible decoder only if the first has no open reservation.
  let profile = candidates[0], ids = [];
  for (const id of candidates) {
    ids = id === initial ? first : await benchmarks(id);
    if (!valid()) return;
    if (ids.length) {
      profile = id;
      break;
    }
  }
  return {
    profile, profiles,
    "training-labels": referenceChoices(references, "train", profile),
    "training-validation": referenceChoices(references, "validation", profile),
    "training-benchmark": ids.map(id => [id, shortId(id)]),
  };
}
