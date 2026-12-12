import {isTransientRequestError, retryWait} from "./request-retry.js";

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
