export const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;

function identifier(params, key) {
  const values = params.getAll(key);
  if (!values.length) return null;
  // A repeated key can make two clients open different records from the same link.
  const [value] = values;
  if (values.length !== 1 || !uuid.test(value)) {
    params.delete(key);
    return null;
  }
  const id = value.toLowerCase();
  if (value !== id) params.set(key, id);
  return id;
}

function reportIds(params) {
  const analysis = identifier(params, "analysis");
  const compare = identifier(params, "compare");
  if (compare && (!analysis || analysis === compare)) params.delete("compare");
  return analysis;
}

// Return to the selected report without putting its IDs in a shared admin link.
export function reportQuery(home) {
  const params = new URLSearchParams(home.search);
  const analysis = reportIds(params);
  if (!analysis) return null;
  const query = new URLSearchParams({analysis});
  if (params.has("compare")) query.set("compare", params.get("compare"));
  return query.toString();
}

export function trainingView(params) {
  const values = params.getAll("view");
  return values.length === 1 && ["archived", "all"].includes(values[0]) ? values[0] : "active";
}

export function trainingPath(id, view = "active", pair = [], preparation = null) {
  const query = new URLSearchParams();
  if (view !== "active") query.set("view", view);
  if (id === "compare" && pair.length === 2) {
    query.set("left", pair[0]);
    query.set("right", pair[1]);
  }
  if (id === "new" && preparation) query.set("preparation", preparation);
  const path = id?.startsWith("groups/") ? id : encodeURIComponent(id);
  return "/training" + (id ? "/" + path : "") + (query.size ? "?" + query : "");
}

// A bookmarked fragment can still carry the previous report in its query.
function fragmentPage(url) {
  const match = url.pathname === "/" && /^#(training|connections)(?:\/([^/?]+))?(?:\?(.*))?$/.exec(url.hash);
  if (!match) return url;
  const [, section, id, query] = match;
  const target = new URL("/" + section, url);
  if (id && (uuid.test(id) || (section === "training" && id === "new"))) target.pathname += "/" + id;
  const view = trainingView(new URLSearchParams(query));
  if (section === "training" && view !== "active") target.searchParams.set("view", view);
  return target;
}

export function workspaceLocation(href) {
  const original = new URL(href);
  const url = fragmentPage(original);
  const params = url.searchParams;
  const match = /^\/(training|connections)(?:\/((?:groups\/)?[^/]+))?$/.exec(url.pathname);
  if (!match) {
    reportIds(params);
    return {url, section: "analyses", id: null};
  }
  const section = match[1], id = match[2]?.toLowerCase() ?? null;
  if (id && id !== match[2]) url.pathname = "/" + section + "/" + id;
  const bookmark = url === original ? null : original;
  if (section === "connections") return {url, section, id, bookmark};

  const view = trainingView(params);
  if (view === "active" && params.has("view")) params.delete("view");
  const preparation = id === "new" ? identifier(params, "preparation") : null;
  const pair = [];
  if (id === "compare") {
    const left = identifier(params, "left"), right = identifier(params, "right");
    if (left && right && left !== right) pair.push(left, right);
    else {
      params.delete("left");
      params.delete("right");
    }
  }
  return {url, section, id, bookmark, view, pair, preparation};
}
