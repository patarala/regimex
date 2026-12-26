const active = new Map([
  ["queued", "Queued"], ["running", "Running"], ["cancel_requested", "Cancelling"],
]);
const terminal = new Map([
  ["cancelled", "Cancelled"], ["succeeded", "Complete"], ["failed", "Failed"],
]);

export const inProgress = job => active.has(job?.state);
export const finished = job => terminal.has(job?.state);
export const knownJobState = job => inProgress(job) || finished(job);

export function jobStateLabel(state) {
  return active.get(state) ?? terminal.get(state) ?? "Unknown";
}

export function launchSourceLabel(source) {
  switch (source?.channel) {
    case "web": return "Web interface";
    case "cli": return source.command || "Command line";
    case "api": return "API";
    case "integration": return "Integration";
    default: return "Not recorded";
  }
}
