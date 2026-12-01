import {trainingRequestKey} from "./training-json.js";
import {createSubmissionStore} from "./submission-store.js";

// Only unconfirmed POSTs belong here. The exact JSON preserves digest-bound numbers on replay.
export function createTrainingSubmissions() {
  const store = createSubmissionStore("regimex.training-submissions.v1.", item => {
    try {
      return typeof item?.key === "string" && typeof item.body === "string" &&
        typeof JSON.parse(item.body)?.architecture_id === "string";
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
