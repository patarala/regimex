import { fail, sleep } from "k6";
import http from "k6/http";
import exec from "k6/execution";
import { SharedArray } from "k6/data";
import { Counter, Trend } from "k6/metrics";
import { checkResult, checkStatus, expectedBundle, expectedPolicy, integer, loadTarget } from "./load_checks.js";

import { openShell } from "./load_workspace_shell.js";

const base = loadTarget();
const origin = base.slice(0, -"/api/v1".length);
const model = __ENV.REGIMEX_LOAD_MODEL;
const users = new SharedArray("workspace sessions", () => JSON.parse(open(__ENV.REGIMEX_LOAD_SESSIONS)));
const [input] = new SharedArray("workspace input", () => {
  const { source, instruments, time_grid: grid, content_sha256: digest } = JSON.parse(open(__ENV.REGIMEX_LOAD_INPUT));
  return [{ source, instruments, grid, digest }];
});
const duration = integer("REGIMEX_LOAD_DURATION_SECONDS", 120, 600, 30);
const owners = users.length;
const writers = Math.ceil(owners / 10);
const done = new Counter("workspace_users_completed");
const completedJobs = new Counter("workspace_new_results_verified");
const openLatency = new Trend("workspace_cold_open_ms", true);
const readLatency = new Trend("workspace_read_ms", true);
const submitToResult = new Trend("workspace_submit_to_result_ms", true);
const drainSeconds = 180;

export const options = {
  maxRedirects: 0, batchPerHost: 6,
  systemTags: ["method", "status", "name", "scenario", "expected_response"],
  scenarios: {
    workspace: { executor: "per-vu-iterations", vus: owners, iterations: 1, maxDuration: `${duration + drainSeconds + 15}s` },
  },
  thresholds: {
    http_req_failed: ["rate==0"],
    workspace_users_completed: [`count==${owners}`],
    workspace_new_results_verified: [`count==${writers}`],
    workspace_read_ms: ["p(95)<1000"],
    workspace_cold_open_ms: ["p(95)<5000"],
    "workspace_read_ms{name:experiments}": ["p(95)<1000"],
    "workspace_read_ms{name:history}": ["p(95)<1000"],
    "workspace_read_ms{name:status}": ["p(95)<1000"],
    "workspace_read_ms{name:result}": ["p(95)<1000"],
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
  const response = http.request(body === undefined ? "GET" : "POST", base + path, body, {
    headers, tags: { name }, timeout: "10s", responseCallback: http.expectedStatuses(expected),
  });
  if (body === undefined) readLatency.add(response.timings.duration, { name });
  if (response.status !== expected) fail(`${name} returned HTTP ${response.status}, expected ${expected}`);
  return response.json();
}

function tracked(view, user) {
  const pinned = view.job?.model;
  if (!view.analysis_id || !view.job?.operation_id || pinned?.model_version_id !== model ||
      pinned.bundle_sha256 !== expectedBundle || pinned.inference_policy_sha256 !== expectedPolicy) {
    fail("Analysis has a different operation or deployed model");
  }
  const job = {
    id: view.analysis_id, operation: view.job.operation_id, snapshot: { id: user.snapshot, ...input }, pinned,
  };
  checkStatus(view, job, "web");
  return job;
}

function readStatus(user, job) {
  const view = request(user, "status", `/analyses/${job.id}`);
  checkStatus(view, job, "web");
  if (view.job.state === "succeeded") {
    if (!view.result_available || !view.report_available) fail("Completed analysis is missing output");
    return view.job.state;
  }
  if (!["queued", "running"].includes(view.job.state)) fail(`Analysis reached ${view.job.state}`);
  return view.job.state;
}

function readResult(user, job) {
  const result = request(user, "result", `/analyses/${job.id}/result`);
  checkResult(result, job.id, job.snapshot, job.pinned, model);
}

function openedHistory(user, data, expected, count) {
  const entries = data?.items;
  if (!Array.isArray(entries) || entries.length !== 1 || entries[0].snapshot_id !== user.snapshot ||
      entries[0].analysis_count !== count || entries[0].latest_analysis?.analysis_id !== expected) {
    fail("The experiment list belongs to a different owner or analysis");
  }
}

function openWorkspace(user) {
  const since = Date.now();
  openShell(origin, user, () => {
    const session = request(user, "session", "/session");
    if (session.principal?.owner_id !== user.owner || session.principal.role !== "user" ||
        session.csrf_token !== user.csrf) fail("The browser session belongs to a different owner");
  });
  // The home screen loads history first. Its secondary panels share a single
  // request lane so a wave of arriving users cannot fan out four API calls each.
  openedHistory(user, request(user, "experiments", "/experiments?limit=21&offset=0"), user.analysis, 1);
  const models = request(user, "models", "/models?published_only=true&limit=51&offset=0");
  const storage = request(user, "storage", "/storage");
  const deletions = request(user, "deletions", "/deletions?limit=21&offset=0");
  if (!(storage.used_bytes > 0) || !Array.isArray(deletions.items) || deletions.items.length ||
      models.active_model_version_id !== model || !models.items?.some(item => item.model_version_id === model)) {
    fail("Cold workspace panels differ from the prepared data");
  }
  openLatency.add(Date.now() - since);
}

function history(user, anchor, current) {
  openedHistory(user, request(user, "experiments", "/experiments?limit=21&offset=0"), current?.id ?? anchor.id, current ? 2 : 1);
  const rows = request(user, "history", `/analyses?snapshot_id=${user.snapshot}&limit=21&offset=0`).items;
  const jobs = current ? [anchor, current] : [anchor];
  if (!Array.isArray(rows) || rows.length !== jobs.length) fail("Unexpected entries in owner history");
  for (const job of jobs) {
    const row = rows.find(item => item.analysis_id === job.id);
    if (!row) fail("History is missing an expected job");
    checkStatus(row, job, "web");
  }
}

export default function () {
  const index = exec.vu.idInTest - 1;
  const user = users[index];
  const start = exec.scenario.startTime + 1500;
  sleep(Math.max(0, start + 1500 * index / owners - Date.now()) / 1000);

  openWorkspace(user);
  const first = request(user, "status", `/analyses/${user.analysis}`);
  const anchor = tracked(first, user);
  if (anchor.id !== user.analysis || anchor.operation !== user.operation ||
      first.job.state !== "succeeded" || !first.result_available) fail("Prepared history changed");
  // One owner in ten submits. Spread these requests across the first half of the session.
  const submitAt = start + duration * 500 * index / owners;
  let current = null;
  let verified = false;
  let submittedAt;
  let reads = 0;
  let nextQueueCheck = 0;
  function verifyNewResult() {
    if (Date.now() - submittedAt >= drainSeconds * 1000) fail("New analysis exceeded its result deadline");
    const state = readStatus(user, current);
    if (state === "queued" && Date.now() >= nextQueueCheck) {
      nextQueueCheck = Date.now() + 15000;
      const queue = request(user, "worker availability", "/service-status");
      if (!["available", "busy", "unavailable", "unknown"].includes(queue.state)) fail("Unrecognized queue state");
    }
    if (state === "succeeded") {
      readResult(user, current);
      if (Date.now() - submittedAt >= drainSeconds * 1000) fail("Result download exceeded its deadline");
      submitToResult.add(Date.now() - submittedAt);
      completedJobs.add(1);
      verified = true;
    }
  }

  while (Date.now() < start + duration * 1000) {
    if (index % 10 === 0 && !current && Date.now() >= submitAt) {
      submittedAt = Date.now();
      current = tracked(request(user, "submit", "/analyses", JSON.stringify({
        snapshot_id: user.snapshot, model_version_id: model,
      })), user);
      if (current.id === anchor.id || current.operation === anchor.operation) fail("New submission reused its predecessor");
    }
    const turn = (index + reads) % 12;
    if (current && !verified) verifyNewResult();
    else if (turn === 0) readResult(user, current || anchor);
    else if (turn % 3 === 0) history(user, anchor, current);
    else if (readStatus(user, current || anchor) !== "succeeded") fail("Completed analysis returned to a pending state");
    reads++;
    sleep(1.5);
  }
  if (reads < Math.floor(duration / 3)) fail("The session completed too few reads in its time window");
  if (index % 10 === 0 && !current) fail("The scheduled submission was missed");
  while (current && !verified) {
    verifyNewResult();
    if (!verified) sleep(1.5);
  }
  history(user, anchor, current);
  done.add(1);
}
