import { fail, sleep } from "k6";
import crypto from "k6/crypto";
import http from "k6/http";
import exec from "k6/execution";
import { SharedArray } from "k6/data";
import { Counter, Trend } from "k6/metrics";
import { checkResult, checkStatus, expectedBundle, expectedPolicy, integer, loadTarget, sameMetadata } from "./load_checks.js";
import { checkPreview, openShell, packedObservationDigest } from "./load_workspace_shell.js";

const base = loadTarget();
const origin = base.slice(0, -"/api/v1".length);
const model = __ENV.REGIMEX_LOAD_MODEL;
const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/;
const pinned = { model_version_id: model, bundle_sha256: expectedBundle, inference_policy_sha256: expectedPolicy };
const users = new SharedArray("workspace sessions", () => JSON.parse(open(__ENV.REGIMEX_LOAD_SESSIONS)));
const [input] = new SharedArray("workspace input", () => {
  const snapshot = JSON.parse(open(__ENV.REGIMEX_LOAD_INPUT));
  const { source, instruments, time_grid: grid, content_sha256: digest } = snapshot;
  return [{ source, instruments, grid, digest, observations: packedObservationDigest(snapshot) }];
});
const duration = integer("REGIMEX_LOAD_DURATION_SECONDS", 120, 600, 30);
const owners = users.length;
const writers = Math.ceil(owners / 10);
const done = new Counter("workspace_users_completed");
const visits = new Counter("workspace_visits_completed");
const completedJobs = new Counter("workspace_new_results_verified");
const previews = new Counter("workspace_previews_verified");
const openLatency = new Trend("workspace_cold_open_ms", true);
const firstPreview = new Trend("workspace_first_preview_ms", true);
const readLatency = new Trend("workspace_read_ms", true);
const submitToResult = new Trend("workspace_submit_to_result_ms", true);
const drainSeconds = 180;

export const options = {
  maxRedirects: 0, batchPerHost: 6,
  systemTags: ["method", "status", "name", "scenario", "expected_response"],
  summaryTrendStats: ["avg", "min", "med", "max", "p(90)", "p(95)", "count"],
  scenarios: {
    workspace: { executor: "per-vu-iterations", vus: owners, iterations: 1, maxDuration: `${duration + drainSeconds + 15}s` },
  },
  thresholds: {
    http_req_failed: ["rate==0"],
    workspace_users_completed: [`count==${owners}`],
    workspace_new_results_verified: [`count==${writers}`],
    workspace_previews_verified: [`count==${owners + writers}`],
    workspace_plotly_downloads: [`count==${owners}`],
    workspace_read_ms: ["p(95)<1000"],
    workspace_cold_open_ms: ["p(95)<5000"],
    "workspace_read_ms{name:workspace}": ["p(95)<1000"],
    "workspace_read_ms{name:experiments}": ["p(95)<1000"],
    "workspace_read_ms{name:history}": ["p(95)<1000"],
    "workspace_read_ms{name:status}": ["p(95)<1000"],
    "workspace_read_ms{name:result}": ["p(95)<1000"],
    "workspace_read_ms{name:preview}": ["p(95)<1000"],
  },
};

function request(user, name, path, body) {
  const headers = { Cookie: user.cookie };
  const expected = body === undefined ? 200 : 202;
  if (body !== undefined) {
    Object.assign(headers, {
      Origin: origin, "X-CSRF-Token": user.csrf, "Content-Type": "application/json", "Idempotency-Key": "interactive-analysis",
    });
  }
  const start = Date.now();
  const response = http.request(body === undefined ? "GET" : "POST", base + path, body, {
    headers, tags: { name }, timeout: "10s", responseCallback: http.expectedStatuses(expected),
  });
  // Include connection waits and slow reads that finish late. Setup and drain
  // requests start outside the visit window and must not dilute its percentiles.
  if (body === undefined && start < user.readUntil) readLatency.add(Date.now() - start, { name });
  if (response.status !== expected) fail(`${name} returned HTTP ${response.status}, expected ${expected}`);
  const mime = name === "preview" ? "text/html" : "application/json";
  if (response.headers["Content-Type"]?.split(";")[0] !== mime) fail(`Unexpected media type for ${name}`);
  return response;
}

function jobFor(user, id, operation) {
  if (typeof id !== "string" || !uuid.test(id) || typeof operation !== "string" || !uuid.test(operation)) {
    fail("Analysis or operation ID is not a UUID");
  }
  return { id, operation, snapshot: { id: user.snapshot, ...input }, pinned };
}

function status(view, job, pending = false) {
  checkStatus(view, job, "web");
  const state = view.job.state;
  const ready = state === "succeeded";
  if (!ready && !(pending && !job.ready && ["queued", "running"].includes(state))) fail("Unexpected analysis state");
  if (view.result_available !== ready || view.report_available !== ready) fail("Analysis state and outputs disagree");
  job.ready = ready;
  return state;
}

function readStatus(user, job, pending = false) {
  return status(request(user, "status", `/analyses/${job.id}`).json(), job, pending);
}

function download(user, job) {
  const response = request(user, "result", `/analyses/${job.id}/result`);
  if (response.headers["Content-Disposition"] !== `attachment; filename="${job.id}.json"`) {
    fail("The result download has the wrong attachment identity");
  }
  return response.body;
}

function prediction(body, job) {
  const result = JSON.parse(body);
  checkResult(result, job.id, job.snapshot, pinned, model);
  // All users submit the same export to the same deployment. Only the two
  // owner-specific IDs may differ. Preserve the saved JSON number spellings.
  const comparable = body.replace(`"analysis_id":"${job.id}"`, '"analysis_id":""')
    .replace(`"snapshot_id":"${job.snapshot.id}"`, '"snapshot_id":""');
  return { result, digest: crypto.sha256(comparable, "hex") };
}

export function setup() {
  for (const counter of [done, visits, completedJobs, previews]) counter.add(0);
  // Read one prepared result before the clock starts. No HTML, JavaScript,
  // CSS or report preview is requested until the virtual users arrive.
  const user = users[0], job = jobFor(user, user.analysis, user.operation);
  return prediction(download(user, job), job).digest;
}

function readResult(user, job, reference) {
  const body = download(user, job);
  const digest = crypto.sha256(body, "hex");
  if (job.resultDigest) {
    if (digest !== job.resultDigest) fail("Repeated download changed the saved result");
    return;
  }
  const checked = prediction(body, job);
  if (checked.digest !== reference) fail("Prediction differs from the prepared reference");
  const start = Date.now();
  const preview = request(user, "preview", `/analyses/${job.id}/report/preview`);
  checkPreview(preview, checked.result, digest, input, origin, !user.hasPlotly);
  if (!user.hasPlotly) {
    user.hasPlotly = true;
    firstPreview.add(Date.now() - start);
  }
  job.resultDigest = digest;
  previews.add(1);
}

function checkExperiments(page, user, latest, count) {
  const entries = page?.items;
  const item = entries?.[0];
  if (!Array.isArray(entries) || entries.length !== 1 || item.snapshot_id !== user.snapshot ||
      item.source_id !== input.source.source_id || item.run_id !== input.source.run_id ||
      item.step_count !== input.grid.step_count || !sameMetadata(item.instrument_ids, input.instruments.map(i => i.instrument_id)) ||
      item.analysis_count !== count || item.successful_analysis_count !== count || item.matching_analysis_count !== count ||
      !item.latest_analysis) fail("The experiment list differs from the completed analyses");
  status(item.latest_analysis, latest);
}

function openWorkspace(user, anchor) {
  const since = Date.now();
  const panels = openShell(origin, user, () => {
    const response = request(user, "workspace", "/session?include=workspace");
    const session = response.json();
    if (session.principal?.owner_id !== user.owner || session.principal.role !== "user" ||
        session.csrf_token !== user.csrf) fail("The browser session belongs to a different owner");
    if (response.headers["Cache-Control"] !== "private, no-store" || response.headers["Set-Cookie"] ||
        session.expires_at !== user.expires_at) fail("Session restore changed its privacy or expiry");
    if (!session.workspace) fail("Missing workspace in the restored session");
    return session.workspace;
  });
  const { experiments, models, storage, deletions } = panels;
  checkExperiments(experiments, user, anchor, 1);
  if (!(storage?.used_bytes > 0) || !Array.isArray(deletions?.items) || deletions.items.length ||
      models?.active_model_version_id !== model || !models.items?.some(item => item.model_version_id === model &&
        item.bundle_sha256 === expectedBundle && item.inference_policy_sha256 === expectedPolicy)) {
    fail("Cold workspace panels differ from the prepared data");
  }
  openLatency.add(Date.now() - since);
}

function analysisRows(user, jobs) {
  const rows = request(user, "history", `/analyses?snapshot_id=${user.snapshot}&limit=21&offset=0`).json().items;
  if (!Array.isArray(rows) || rows.length !== jobs.length) fail("Unexpected entries in owner history");
  jobs.forEach((job, index) => status(rows[index], job));
}

function history(user, anchor, current) {
  const jobs = current ? [current, anchor] : [anchor];
  const page = request(user, "experiments", "/experiments?limit=21&offset=0").json();
  checkExperiments(page, user, jobs[0], jobs.length);
  analysisRows(user, jobs);
}

export default function (reference) {
  const index = exec.vu.idInTest - 1;
  const start = exec.scenario.startTime + 1500 + Math.floor(1500 * index / owners);
  const user = { ...users[index], readUntil: start + duration * 1000, hasPlotly: false };
  sleep(Math.max(0, start - Date.now()) / 1000);

  const anchor = jobFor(user, user.analysis, user.operation);
  openWorkspace(user, anchor);
  analysisRows(user, [anchor]);
  readStatus(user, anchor);
  // One owner in ten submits. Spread these requests across the first half of the session.
  const submitAt = start + duration * 500 * index / owners;
  let current = null;
  let submittedAt;
  let reads = 0;
  let reload = index === 0 && __ENV.REGIMEX_LOAD_RELOAD_API === "1";
  let nextQueueCheck = 0;
  function verifyNewResult() {
    if (Date.now() - submittedAt >= drainSeconds * 1000) fail("New analysis exceeded its result deadline");
    const state = readStatus(user, current, true);
    if (state === "queued" && Date.now() >= nextQueueCheck) {
      nextQueueCheck = Date.now() + 15000;
      const queue = request(user, "worker availability", "/service-status").json();
      if (!["available", "busy", "unavailable", "unknown"].includes(queue.state)) fail("Unrecognized queue state");
    }
    if (state === "succeeded") {
      readResult(user, current, reference);
      const elapsed = Date.now() - submittedAt;
      if (elapsed >= drainSeconds * 1000) fail("Result verification exceeded its deadline");
      submitToResult.add(elapsed);
      completedJobs.add(1);
    }
  }

  while (Date.now() < user.readUntil) {
    if (index % 10 === 0 && !current && Date.now() >= submitAt) {
      submittedAt = Date.now();
      const accepted = request(user, "submit", "/analyses", JSON.stringify({
        snapshot_id: user.snapshot, model_version_id: model,
      })).json();
      current = jobFor(user, accepted.analysis_id, accepted.job?.operation_id);
      if (current.id === anchor.id || current.operation === anchor.operation) fail("New submission reused its predecessor");
      status(accepted, current, true);
    }
    const turn = (index + reads) % 12;
    // Spread first previews across six visits, even when a writer is polling.
    if (!anchor.resultDigest && turn % 6 === 0) readResult(user, anchor, reference);
    else if (current && !current.resultDigest) verifyNewResult();
    else if (turn === 0) readResult(user, current || anchor, reference);
    else if (turn % 3 === 0) history(user, anchor, current);
    else readStatus(user, current || anchor);
    const remaining = user.readUntil - Date.now();
    if (remaining < 0) break;
    reads++;
    // Signal only after a checked visit, using the earliest end of active browsing.
    if (reload && remaining > 0 && remaining <= duration * 1000 * 2 / 3) {
      console.log(`REGIMEX_API_RELOAD ${user.readUntil}`);
      reload = false;
    }
    sleep(Math.min(1.5, remaining / 1000));
  }
  if (!anchor.resultDigest || reads < Math.ceil(duration / 3)) fail("The session completed too few reads in its time window");
  if (index % 10 === 0 && !current) fail("The scheduled submission was missed");
  while (current && !current.resultDigest) {
    verifyNewResult();
    if (!current.resultDigest) sleep(1.5);
  }
  history(user, anchor, current);
  // k6 VUs do not share mutable state. Reconcile only the public identifiers
  // and counts in the supervisor, never the session or the result body.
  console.log(`REGIMEX_WORKSPACE ${JSON.stringify({ index, reads, analysis: current?.id, operation: current?.operation })}`);
  visits.add(reads);
  done.add(1);
}
