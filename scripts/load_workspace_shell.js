import { fail } from "k6";
import http from "k6/http";
import crypto from "k6/crypto";
import { SharedArray } from "k6/data";
import { Counter } from "k6/metrics";
import { sameMetadata } from "./load_checks.js";

const [digests] = new SharedArray("installed shell digests", () => [JSON.parse(open(__ENV.REGIMEX_LOAD_ASSETS))]);
const assetBytes = new Counter("workspace_asset_bytes");
const assetRequests = new Counter("workspace_asset_requests");
const plotlyDownloads = new Counter("workspace_plotly_downloads");
const encodings = { "Accept-Encoding": "gzip" };
const staticDependencies = /^\s*(?:import\s*|(?:import|export)\b[\w$\s{},*]+\bfrom\s*)["']\.\/([\w-]+\.js)["']/gm;

function checked(response, name, mime) {
  if (response.status !== 200 || response.headers["Content-Type"]?.split(";")[0] !== mime ||
      !Object.hasOwn(digests, name) || crypto.sha256(response.body, "hex") !== digests[name]) {
    fail(`Cold open received an unexpected ${name} (HTTP ${response.status})`);
  }
  // k6 decodes the body for the digest. Content-Length measures the encoded bytes.
  const length = Number(response.headers["Content-Length"]);
  if (!Number.isSafeInteger(length) || length < 1) fail(`Missing transfer size for ${name}`);
  if (["index.html", "app.js", "app.css", "plotly.min.js"].includes(name) &&
      response.headers["Content-Encoding"] !== "gzip") fail(`Expected gzip for ${name}`);
  assetBytes.add(length);
  assetRequests.add(1);
}

// Load static imports by dependency level, including any section the browser
// already requested through a preload hint.
function fetchGraph(origin, user, roots, loaded) {
  let pending = roots;
  while (pending.length) {
    const names = [...new Set(pending)].filter(name => !loaded.has(name));
    if (!names.length) break;
    const responses = http.batch(names.map(name => ({
      method: "GET", url: `${origin}/assets/${name}`,
      params: { headers: { ...encodings, Cookie: user.cookie }, tags: { name: "shell asset" }, timeout: "10s" },
    })));
    pending = [];
    responses.forEach((response, i) => {
      const name = names[i];
      const isScript = name.endsWith(".js");
      checked(response, name, isScript ? "text/javascript" : "text/css");
      loaded.add(name);
      if (isScript) {
        for (const match of response.body.matchAll(staticDependencies)) pending.push(match[1]);
      }
    });
  }
}

export function openShell(origin, user, restoreSession) {
  const page = http.get(origin + "/", {
    headers: { ...encodings, Cookie: user.cookie }, tags: { name: "workspace HTML" }, timeout: "10s",
  });
  checked(page, "index.html", "text/html");
  const document = page.html();
  const roots = [];
  for (const [selector, attribute] of [
    ["script[src]", "src"],
    ['link[rel="stylesheet"]', "href"],
    ['link[rel="modulepreload"]', "href"],
  ]) {
    document.find(selector).each((_index, element) => {
      const path = element.getAttribute(attribute);
      const asset = /^\/assets\/([\w-]+\.(?:js|css))$/.exec(path);
      if (!asset) fail("Unexpected shell asset URL");
      roots.push(asset[1]);
    });
  }
  if (!roots.includes("app.js")) fail("Missing workspace entry module");
  if (page.headers.Link) {
    if (page.headers.Link !== "</assets/analysis-workspace.js>; rel=modulepreload")
      fail("Unexpected workspace preload");
    roots.push("analysis-workspace.js");
  }
  const loaded = new Set();
  fetchGraph(origin, user, roots, loaded);
  const panels = restoreSession();
  fetchGraph(origin, user, ["analysis-workspace.js"], loaded);
  return panels;
}

function gridDigest(fields, rows) {
  return crypto.sha256(JSON.stringify([fields, rows]), "hex");
}

// The renderer stores the instrument index once per row, followed by values
// in the declared field order. Compute this fingerprint once in the shared fixture.
export function packedObservationDigest({ instruments, observations }) {
  const fields = Object.keys(observations[0]).filter(key => key !== "instrument_id");
  const ids = instruments.map(item => item.instrument_id);
  return gridDigest(fields, observations.map(row => [ids.indexOf(row.instrument_id), ...fields.map(key => row[key])]));
}

export function checkPreview(response, result, digest, input, origin, fetchPlotly) {
  const body = response.body;
  const path = `/assets/plotly/${digests["plotly.min.js"]}.js`;
  const tag = `<script src="${path}" integrity="${__ENV.REGIMEX_LOAD_PLOTLY_INTEGRITY}" crossorigin="anonymous"></script>`;
  const runtime = `<template id="plotly-runtime">${tag}</template>`;
  const marker = '<script id="analysis-data" type="application/json">';
  const start = body.indexOf(marker);
  const end = body.indexOf("</script>", start + marker.length);
  if (response.headers["Content-Disposition"] || !body.startsWith("<!doctype html>") || !body.trimEnd().endsWith("</html>") ||
      !body.includes(`<title>Regimex analysis ${result.analysis_id}</title>`) ||
      !body.includes(runtime) || start < 0 || end < 0) fail("Missing or unexpected report preview");
  const payload = body.slice(start + marker.length, end);
  const script = /<script>([\s\S]+?)<\/script>/.exec(body.slice(end))?.[1];
  const policy = /<meta http-equiv="Content-Security-Policy" content="[^"]*script-src ([^"]+)">/.exec(body)?.[1];
  const hash = source => "sha256-" + crypto.sha256(source, "base64");
  if (!script || !policy || ![__ENV.REGIMEX_LOAD_PLOTLY_INTEGRITY, hash(payload), hash(script)]
    .every(value => policy.includes(`&#x27;${value}&#x27;`))) fail("Report scripts do not match the preview policy");
  const data = JSON.parse(payload);
  const { sequences, ...header } = result;
  // The chart stores each interval's instrument on the enclosing sequence.
  const compact = sequences.map(sequence => ({
    ...sequence, intervals: sequence.intervals.map(({ instrument_id, ...interval }) => interval),
  }));
  if (data.report?.result_sha256 !== digest || data.export?.content_sha256 !== input.digest ||
      !sameMetadata(data.export.source, input.source) || !sameMetadata(data.export.time_grid, input.grid) ||
      !sameMetadata(data.export.instruments, input.instruments) ||
      gridDigest(data.observation_fields, data.observations) !== input.observations ||
      !sameMetadata(data.result, header) || !sameMetadata(data.sequences, compact)) {
    fail("Preview data differs from the submitted export or the downloaded result");
  }
  // A workspace shares one verified library across its sandboxed reports.
  if (fetchPlotly) {
    const asset = http.get(origin + path, {
      headers: encodings, tags: { name: "plotly" }, timeout: "10s", responseType: "binary",
    });
    checked(asset, "plotly.min.js", "text/javascript");
    if (asset.headers["Access-Control-Allow-Origin"] !== "*") fail("Plotly cannot load in the sandboxed preview");
    plotlyDownloads.add(1);
  }
}
