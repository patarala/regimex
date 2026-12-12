import {isTransientRequestError, retryWait} from "./request-retry.js";
import {shortRecordId} from "./record-id.js";

export function labelSubmissions(records, describe) {
  const groups = new Map();
  const rows = records.map(record => {
    const request = JSON.parse(record.body);
    const label = describe(request, record);
    const row = {record, request, label};
    const name = label.normalize("NFC").trim().replace(/\s+/g, " ");
    if (!groups.has(name)) groups.set(name, []);
    groups.get(name).push(row);
    return row;
  });
  for (const group of groups.values()) {
    if (group.length < 2) continue;
    // Two batch files may refer to the same snapshot. Their requests still have distinct keys.
    const snapshots = group.map(row => row.request.snapshot_id);
    const distinct = snapshots.every(id => typeof id === "string" && id) &&
      new Set(snapshots).size === group.length;
    const ids = distinct ? snapshots : group.map(row => row.record.key);
    group.forEach((row, i) => {
      row.label += ` · ${distinct ? "Experiment" : "Request"} #${shortRecordId(ids[i], ids)}`;
    });
  }
  return rows;
}

// An open tab may have loaded the previous submission store through another section.
export function checkSubmissionReady(record) {
  const wait = record.retryAt - Date.now();
  if (Number.isSafeInteger(wait) && wait > 0 && wait <= 2147483647) {
    const error = new Error(`The service asked this request to wait. Retry in ${retryWait(wait)}.`);
    throw Object.assign(error, {retryAfter: wait});
  }
}

export function recordSubmissionError(store, owner, record, error) {
  if (error.retryAfter) store.defer(owner, record, error.retryAfter);
  else if (!isTransientRequestError(error) && error.status !== 401) store.confirm(owner, record.key);
}
