export class InvalidResponse extends Error {}

export function createBackoff(initialMs) {
  let wait = initialMs;
  return {
    next(error) {
      // The local cap limits exponential backoff, never the server's Retry-After.
      const delay = Math.max(wait, error.retryAfter ?? 0);
      wait = Math.min(30000, wait * 2);
      return delay;
    },
    reset() { wait = initialMs; },
  };
}

function temporaryStatus(status) {
  return status === 408 || status === 429 || status >= 500;
}

export function isTransientRequestError(error) {
  if (error instanceof InvalidResponse) return false;
  return error.status ? temporaryStatus(error.status) : !error.invalidSession;
}

// A malformed receipt stops automatic polling. The write may still have
// committed, so a manual retry must keep its original idempotency key.
export function submissionRejected({status}) {
  return status >= 400 && status !== 401 && !temporaryStatus(status);
}

export function retryWait(milliseconds) {
  const seconds = Math.ceil(milliseconds / 1000);
  return `${seconds.toLocaleString()} ${seconds === 1 ? "second" : "seconds"}`;
}

export function automaticRetryMessage(error) {
  return error.retryReason ? `${error.retryReason} Waiting at least ${retryWait(error.retryAfter)} before retrying.`
    : error.message + " Retrying automatically…";
}
