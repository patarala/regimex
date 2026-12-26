import {knownJobState} from "./job-state.js";
import {uuid} from "./workspace-location.js";
import {trainingRequestKey} from "./training-json.js";
import {createSubmissionStore} from "./submission-store.js";

// Keep the replay key until both job identifiers confirm the same run.
export function confirmsRun(record, kind) {
  const id = record?.run_id, job = record?.job;
  return typeof id === "string" && uuid.test(id) && job?.kind === kind && knownJobState(job) &&
    job.operation_id === id && job.resource_id === id;
}

// The exact JSON preserves digest-bound numbers on replay. A group uses its
// client-generated UUID as a resource ID across all retries of the same PUT.
export function createTrainingSubmissions() {
  const store = createSubmissionStore("regimex.training-submissions.v1.", item => {
    try {
      if (typeof item?.key !== "string" || typeof item.body !== "string") return false;
      const request = JSON.parse(item.body);
      if (!Array.isArray(request.runs)) return typeof request.architecture_id === "string";
      return uuid.test(item.key) &&
        request.runs.length > 1 && request.runs.every(run => typeof run?.architecture_id === "string");
    } catch { return false; }
  });
  function begin(owner, body, previousKey, inFlight) {
    const records = store.entries(owner), fingerprint = trainingRequestKey(body);
    const saved = records.find(item => previousKey ? item.key === previousKey :
      !inFlight.has(item.key) && trainingRequestKey(item.body) === fingerprint);
    if (saved) return saved;
    const record = {key: previousKey || crypto.randomUUID(), body};
    store.add(owner, record);
    return record;
  }
  return {...store, begin};
}
