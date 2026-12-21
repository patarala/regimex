import {uuid} from "./record-id.js";
import {$, isPlainLinkClick, notice} from "./ui.js";
import {createSession} from "./session.js";
import {createDeletion} from "./deletion.js";
import {createDestinations} from "./destinations.js";

const destinations = createDestinations((path, onShow) =>
  navigate(path, false, {newAnalysis: path === "/", onShow}));
const session = createSession({
  onActivate: signedIn => restoreLocation({signedIn}),
  onReset: () => {
    navigationRevision++;
    screen = null;
    destinations.close();
    lastLocation = null;
    $("open-analyses").href = "/";
    $("open-training").href = "/training";
    $("open-connections").href = "/connections";
    integrations?.reset();
    training?.reset();
    $("workspace-loading").hidden = $("workspace-load-error").hidden = true;
    deletion.reset();
    analyses?.reset();
  },
});
const deletion = createDeletion({session, onApplied: (target, receipt) => {
  if (target.kind === "model_weights") {
    training?.weightsRemoved(target.id, receipt.deletion_id);
  }
  analyses?.deleted(target);
}});
let analyses, integrations, training;

let screen = null, lastLocation = null;
let navigationRevision = 0;

function navigate(path, replace = false, {newAnalysis = false, onShow} = {}) {
  const url = new URL(path, location.href);
  if (url.href !== location.href) {
    let state = newAnalysis ? {newAnalysis: true} : null;
    if (url.pathname !== "/") state = reportTabState(new URL($("open-analyses").href, url));
    window.history[replace ? "replaceState" : "pushState"](state, "", url);
  }
  return restoreLocation({onShow});
}

// Keep the Analyses tab on its selected report after a reload without putting
// those report IDs in a training or connection link someone might share.
function reportTabState(home) {
  const analysis = home.searchParams.get("analysis"), compare = home.searchParams.get("compare");
  if (!uuid.test(analysis)) return null;
  const search = new URLSearchParams({analysis});
  if (uuid.test(compare)) search.set("compare", compare);
  return {reportQuery: search.toString(), owner: session.value?.principal.owner_id ?? null};
}

// Bookmarks from the fragment router may also contain the last open analysis.
function restoreBookmark(url) {
  const match = url.pathname === "/" && /^#(training|connections)(?:\/([^/?]+))?(?:\?(.*))?$/.exec(url.hash);
  if (!match) return url;
  const [, section, id, query] = match;
  const target = new URL("/" + section, url);
  if (id && (uuid.test(id) || (section === "training" && id === "new"))) target.pathname += "/" + id;
  const view = new URLSearchParams(query).get("view");
  if (section === "training" && ["archived", "all"].includes(view)) target.searchParams.set("view", view);
  window.history.replaceState(reportTabState(url), "", target);
  return target;
}

function saveReportLocation(url, replace) {
  if (url.href === location.href) return;
  if (!replace && window.history.state?.newAnalysis)
    window.history.replaceState(null, "", location.href);
  window.history[replace ? "replaceState" : "pushState"](null, "", url);
  lastLocation = url.href;
  $("open-analyses").href = url.href;
}

function rememberAnalysis(id, submittedFrom) {
  const active = screen === "analyses";
  const url = new URL(active ? location.href : $("open-analyses").href, location.href);
  if (!active && url.href !== submittedFrom) return;
  if (id) url.searchParams.set("analysis", id);
  else url.searchParams.delete("analysis");
  url.searchParams.delete("compare");
  if (active) saveReportLocation(url, !id);
  else {
    // Keep the tab link valid for reloads and opening in a new tab without leaving this section.
    $("open-analyses").href = url.href;
    window.history.replaceState(reportTabState(url), "", location.href);
  }
}

function rememberComparison(id, replace = false) {
  if (screen !== "analyses") return;
  const url = new URL(location.href);
  if (id) url.searchParams.set("compare", id);
  else url.searchParams.delete("compare");
  saveReportLocation(url, replace);
}

function canonicalLocation(url) {
  const before = url.href;
  const route = /^\/(training(?:\/groups)?|connections)\/([^/]+)$/.exec(url.pathname);
  if (route && uuid.test(route[2])) url.pathname = "/" + route[1] + "/" + route[2].toLowerCase();
  const ids = url.pathname === "/" ? ["analysis", "compare"] : url.pathname === "/training/compare"
    ? ["left", "right"] : url.pathname === "/training/new" ? ["preparation"] : [];
  for (const key of ids) {
    const id = url.searchParams.get(key);
    if (id !== null && !uuid.test(id)) url.searchParams.delete(key);
    else if (id && id !== id.toLowerCase()) url.searchParams.set(key, id.toLowerCase());
  }
  if (url.pathname === "/" && !url.searchParams.has("analysis")) url.searchParams.delete("compare");
  if (url.href !== before) window.history.replaceState(window.history.state, "", url);
  return url;
}

async function restoreLocation({signedIn = false, fromHistory = false, onShow} = {}) {
  let url = canonicalLocation(restoreBookmark(new URL(location.href)));
  if (!session.value || lastLocation === url.href) return;
  destinations.close();
  const match = /^\/(training|connections)(?:\/((?:groups\/)?[^/]+))?$/.exec(url.pathname);
  const admin = session.value.principal.role === "admin";
  if (match) {
    const home = new URL("/", url), state = window.history.state;
    if (admin && state?.reportQuery && (state.owner === null || state.owner === session.value.principal.owner_id)) {
      home.search = state.reportQuery;
      if (state.owner === null) window.history.replaceState(reportTabState(home), "", url);
    }
    $("open-analyses").href = home.href;
    if (!admin) {
      url = home;
      window.history.replaceState(null, "", url);
      notice((match[1] === "training" ? "Training" : "Connections") + " is available to administrators.");
    }
  }
  const section = admin && match ? match[1] : "analyses";
  const id = match?.[2] || null;
  const previous = screen;
  const sameTrainingRun = previous === "training" && section === previous && uuid.test(id) &&
    new URL(lastLocation).pathname === url.pathname;
  if (previous !== section) {
    if (admin && (previous === "training" || previous === "connections")) {
      const last = new URL(lastLocation);
      $("open-" + previous).href = last.pathname + last.search;
    }
    if (previous === "analyses" || previous === "training") deletion.close();
    if (previous === "analyses") analyses?.close();
    if (previous === "training") training?.close();
    if (previous === "connections") integrations?.close?.();
  }
  lastLocation = url.href;
  screen = section;
  $("workspace-loading").hidden = $("workspace-load-error").hidden = true;
  const heading = $(section + "-title");
  const trainingTitle = id === "new" ? "training-config-title" : id === "compare" ? "training-comparison-title" :
    id?.startsWith("groups/") ? "training-group-title" : null;
  const subheading = section === "training" && trainingTitle ? $(trainingTitle) : heading;
  if (!sameTrainingRun) document.title = subheading.textContent + " · Regimex";
  $("workspace").hidden = section !== "analyses" || !analyses;
  for (const name of ["analyses", "training", "connections"]) {
    const link = $("open-" + name);
    link.hidden = name !== "analyses" && !admin;
    if (section === name && name !== "analyses") link.href = "/" + name;
    if (section === name) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  const revision = ++navigationRevision;
  const epoch = session.epoch;
  const current = () => revision === navigationRevision && epoch === session.epoch && lastLocation === url.href;
  const controllers = {analyses, connections: integrations, training};
  if (!controllers[section]) {
    const loading = $("workspace-loading");
    loading.textContent = "Opening " + heading.textContent.toLowerCase() + "…";
    loading.hidden = false;
    try {
      if (section === "training") {
        const {createTraining} = await import("./training.js");
        if (!current()) return;
        training ??= createTraining({session, navigate, deletion, onPublication: () => analyses?.refreshModels()});
      } else if (section === "connections") {
        const {createIntegrations} = await import("./integrations.js");
        if (!current()) return;
        integrations ??= createIntegrations({session, navigate});
      } else {
        const {createAnalysisWorkspace} = await import("./analysis-workspace.js");
        if (!current()) return;
        analyses ??= createAnalysisWorkspace({session, deletion, navigate, rememberAnalysis, rememberComparison,
          isOpen: () => screen === "analyses", uuid});
      }
    } catch {
      if (current()) $("workspace-load-error").hidden = false;
      return;
    } finally {
      if (current()) loading.hidden = true;
    }
  }
  // Focus the destination as soon as its controls exist. A slow response
  // must not take focus back from a user who has already started typing.
  function shown(opening) {
    if (onShow && current()) onShow();
    return opening;
  }
  if (section === "connections") return shown(integrations.show(id));
  if (section === "training") {
    const view = url.searchParams.get("view");
    const pair = ["left", "right"].map(key => url.searchParams.get(key)).filter(id => uuid.test(id));
    const preparation = url.searchParams.get("preparation");
    return shown(training.show(id, ["archived", "all"].includes(view) ? view : "active", pair,
      id === "new" && uuid.test(preparation) ? preparation : null));
  }
  $("open-analyses").href = url.href;
  $("workspace").hidden = false;
  if ((previous && previous !== section) || (signedIn === true && document.activeElement === document.body))
    heading.focus();
  return shown(analyses.show(url, {
    restoreFocus: fromHistory && previous === section,
    newAnalysis: window.history.state?.newAnalysis === true,
  }));
}

window.addEventListener("click", event => {
  if (!isPlainLinkClick(event)) return;
  const link = event.target.closest?.("a[data-workspace-link]");
  if (!link || !session.value || link.target || link.hasAttribute("download")) return;
  event.preventDefault();
  void navigate(link.href);
});
window.addEventListener("popstate", () => {
  const previous = document.activeElement;
  const opening = restoreLocation({fromHistory: true});
  const focused = document.activeElement;
  // Browsers restore the old scroll position after popstate, even if a panel
  // disappeared. Reveal the new focus without moving it again after a slow read.
  if (focused && focused !== previous && focused !== document.body) {
    requestAnimationFrame(() => {
      if (document.activeElement === focused)
        focused.scrollIntoView({block: "nearest", inline: "nearest"});
    });
  }
  return opening;
});
window.addEventListener("hashchange", () => restoreLocation());
// A short list must still let the page scroll. Contain the wheel only when
// the list has its own scroll range, including when a filter changes its size.
if (window.ResizeObserver) {
  const listSizes = new ResizeObserver(entries => {
    for (const {target} of entries)
      target.style.overscrollBehaviorY = target.scrollHeight > target.clientHeight ? "contain" : "";
  });
  for (const id of ["history-list", "training-runs", "batch-files"]) listSizes.observe($(id));
}
// Headings receive focus on route changes. Mark them visually when navigating by keyboard.
window.addEventListener("keydown", event => {
  if (event.key === "Tab") document.documentElement.setAttribute("data-keyboard-navigation", "");
});
window.addEventListener("pointerdown", () => document.documentElement.removeAttribute("data-keyboard-navigation"));
// Returning from a terminal can focus an already-visible window or reveal a hidden tab.
let returnTimer;
function refreshOnReturn() {
  clearTimeout(returnTimer);
  if (document.hidden || !screen) return;
  returnTimer = setTimeout(() => {
    analyses?.refreshAfterReturn();
    if (screen === "training") training?.refreshAfterReturn();
    if (screen === "connections") integrations?.refreshAfterReturn();
  }, 80);
}
window.addEventListener("focus", refreshOnReturn);
document.addEventListener("visibilitychange", () => {
  refreshOnReturn();
  analyses?.visibilityChanged();
});
restoreBookmark(new URL(location.href));
$("skip-link").addEventListener("click", event => {
  event.preventDefault();
  $("main-content").focus();
});
$("analysis-history-jump").addEventListener("click", () => $("history-title").focus());
$("analysis-new").addEventListener("click", event => {
  if (!isPlainLinkClick(event)) return;
  event.preventDefault();
  analyses?.clearSelection();
  // The list and the upload form share a URL. Forward should reopen the form.
  void navigate("/", false, {newAnalysis: true});
  if (screen === "analyses") $("upload-title").focus();
});
void session.start();
