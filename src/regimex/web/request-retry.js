export function isTransientRequestError(error) {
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
