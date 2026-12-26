import {knownJobState} from "./job-state.js";
import {InvalidResponse} from "./request-retry.js";

function matches(expected, actual, keys) {
  return keys.every(key => expected?.[key] == null || actual?.[key] === expected[key]);
}

function sameAnalysisInputs(previous, next) {
  return matches(previous, next, ["snapshot_id", "snapshot_sha256", "source_id", "run_id", "source_snapshot_id"]) &&
    matches(previous.job, next.job, ["operation_id"]) &&
    matches(previous.job?.model, next.job?.model, ["model_version_id", "bundle_sha256", "inference_policy_sha256"]);
}

export function checkedAnalysisJob(value, id, previous) {
  const job = value?.job;
  if (!value || (value.analysis_id != null && value.analysis_id !== id) ||
      (job?.resource_id != null && job.resource_id !== id) ||
      (job?.kind != null && job.kind !== "analysis") ||
      (previous && !sameAnalysisInputs(previous, value)))
    throw new InvalidResponse("The service returned a different analysis. Refresh to try again.");
  if (!knownJobState(job) || (job.state !== "succeeded" && (value.result_available || value.report_available)))
    throw new InvalidResponse("The service returned an inconsistent analysis status. Refresh to try again.");
  return job;
}
