import { fail } from "k6";
import http from "k6/http";
import crypto from "k6/crypto";
import { SharedArray } from "k6/data";

const [digests] = new SharedArray("installed shell digests", () => [JSON.parse(open(__ENV.REGIMEX_LOAD_ASSETS))]);
const staticDependencies = /^\s*(?:import\s*|(?:import|export)\b[\w$\s{},*]+\bfrom\s*)["']\.\/([\w-]+\.js)["']/gm;

function checked(response, name, mime) {
  if (response.status !== 200 || response.headers["Content-Type"]?.split(";")[0] !== mime ||
      !Object.hasOwn(digests, name) || crypto.sha256(response.body, "hex") !== digests[name]) {
    fail(`Cold open received an unexpected ${name} (HTTP ${response.status})`);
  }
}

// Load static imports by dependency level. A real navigation loads the Analyses
// entry after restoring the session, while Training and Connections stay lazy.
function fetchGraph(origin, user, roots, loaded) {
  let pending = roots;
  while (pending.length) {
    const names = [...new Set(pending)].filter(name => !loaded.has(name));
    if (!names.length) break;
    const responses = http.batch(names.map(name => ({
      method: "GET", url: `${origin}/assets/${name}`,
      params: { headers: { Cookie: user.cookie }, tags: { name: "shell asset" }, timeout: "10s" },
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
    headers: { Cookie: user.cookie }, tags: { name: "workspace HTML" }, timeout: "10s",
  });
  checked(page, "index.html", "text/html");
  const document = page.html();
  const roots = [];
  for (const [selector, attribute] of [["script[src]", "src"], ['link[rel="stylesheet"]', "href"]]) {
    document.find(selector).each((_index, element) => {
      const path = element.getAttribute(attribute);
      const asset = /^\/assets\/([\w-]+\.(?:js|css))$/.exec(path);
      if (!asset) fail("Unexpected shell asset URL");
      roots.push(asset[1]);
    });
  }
  if (!roots.includes("app.js")) fail("Missing workspace entry module");
  const loaded = new Set();
  fetchGraph(origin, user, roots, loaded);
  restoreSession();
  fetchGraph(origin, user, ["analysis-workspace.js"], loaded);
}
