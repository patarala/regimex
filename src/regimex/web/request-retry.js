// Retrying a verified response for a different resource cannot repair it.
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

export function isTransientRequestError(error) {
  if (error instanceof InvalidResponse) return false;
  return (!error.status && !error.invalidSession) || error.status === 408 || error.status === 429 || error.status >= 500;
}

export function retryWait(milliseconds) {
  const seconds = Math.ceil(milliseconds / 1000);
  return `${seconds.toLocaleString()} ${seconds === 1 ? "second" : "seconds"}`;
}

export function automaticRetryMessage(error) {
  return error.retryReason ? `${error.retryReason} Waiting at least ${retryWait(error.retryAfter)} before retrying.`
    : error.message + " Retrying automatically…";
}
