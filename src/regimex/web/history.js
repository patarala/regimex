import {$, notice} from "./ui.js";
import {createExperimentHistory, validHistoryAnalysis} from "./experiment-history.js";
import {bindSearch, matchCount} from "./list-search.js";
import {validPage} from "./list-page.js";

const HISTORY_PAGE_SIZE = 20;

function validExperiment(item) {
  const latest = item?.latest_analysis;
  return typeof item?.snapshot_id === "string" && item.snapshot_id.trim() !== "" &&
    (item.display_name == null || typeof item.display_name === "string") &&
    typeof item.run_id === "string" && Array.isArray(item.instrument_ids) &&
    item.instrument_ids.every(id => typeof id === "string") &&
    (latest == null || (validHistoryAnalysis(latest) && latest.snapshot_id === item.snapshot_id));
}

export function createHistory({session, getSelection, openAnalysis, chooseExperiment, compareAnalyses, deleteExperiment}) {
  let pageRequest = null;
  let historyOffset = 0;
  let historyHasMore = false;
  let historyQuery = "";
  let historyState = "";
  let historyItems = [];
  let historyPendingOffset = null;
  let records = new Map();
  const input = $("history-search");
  const status = $("history-state");
  const clear = $("history-clear");
  const matches = $("history-matches");
  const search = bindSearch({
    form: $("history-filters"), input,
    edit() { clear.hidden = !input.value && !status.value; },
    submit: applyHistoryFilters,
  });

  function close() {
    status.value = historyState;
    search.restore(historyQuery);
  }

  function reset() {
    pageRequest?.abort();
    pageRequest = null;
    historyOffset = 0;
    historyHasMore = false;
    historyQuery = historyState = "";
    historyItems = [];
    for (const record of records.values()) record.stopReading();
    records = new Map();
    historyPendingOffset = null;
    close();
    $("history-filters").hidden = false;
    $("history-loading").hidden = true;
    $("history-error").hidden = $("history-empty").hidden = true;
    $("history-list").setAttribute("aria-busy", "false");
    $("history-previous").disabled = true;
    $("history-next").disabled = true;
    $("history-range").textContent = "";
    $("history-pages").hidden = true;
    if (matches) matches.textContent = "";
    $("history-list").replaceChildren();
  }

  async function history(offset = historyPendingOffset ?? historyOffset, read = session.json,
    fallback = Math.max(0, offset - HISTORY_PAGE_SIZE)) {
    pageRequest?.abort();
    const request = new AbortController();
    pageRequest = request;
    const workspace = session.epoch;
    const current = () => !request.signal.aborted && workspace === session.epoch && session.value;
    historyPendingOffset = offset;
    $("history-previous").disabled = $("history-next").disabled = true;
    // Keep an already populated page in place during a refresh.
    $("history-loading").hidden = offset === historyOffset && historyItems.length > 0;
    $("history-error").hidden = $("history-empty").hidden = true;
    $("history-list").setAttribute("aria-busy", "true");
    try {
      // One lookahead item determines whether another bounded page exists.
      const query = new URLSearchParams({limit: HISTORY_PAGE_SIZE + 1, offset});
      if (historyQuery) query.set("q", historyQuery);
      if (historyState) query.set("state", historyState);
      const data = await read(`/api/v1/experiments?${query}`, {signal: request.signal});
      if (!current()) return;
      if (!validPage(data, HISTORY_PAGE_SIZE + 1, offset, "snapshot_id") ||
          !data.items.every(validExperiment))
        throw new Error("The service returned an inconsistent experiment list. Refresh to try again.");
      const items = data.items.slice(0, HISTORY_PAGE_SIZE);
      // Removing the final item can empty a page. Try its neighbor, then the first page.
      if (!items.length && offset > 0) return history(fallback, session.json, 0);
      if (offset !== historyOffset) $("history-list").scrollTop = 0;
      historyOffset = offset;
      historyHasMore = data.items.length > HISTORY_PAGE_SIZE;
      const singlePage = offset === 0 && !historyHasMore;
      const filtered = historyQuery || historyState;
      $("history-pages").hidden = singlePage;
      $("history-empty").hidden = items.length > 0;
      $("history-filters").hidden = !items.length && !offset && !filtered && !input.value;
      $("history-empty").textContent = filtered
        ? "No experiments match these filters." : "Uploaded experiments will appear here.";
      // The pager announces its range only when it is visible.
      if (matches) matches.textContent = singlePage && filtered && items.length ? matchCount(items.length) : "";
      $("history-range").textContent = items.length ? `${offset + 1}–${offset + items.length}` : "";
      historyItems = items;
      renderHistory();
    } catch (error) {
      if (!current()) return;
      if (error.status === 403 || error.status === 404) {
        historyItems = [];
        renderHistory();
        historyOffset = 0;
        historyHasMore = false;
        $("history-pages").hidden = true;
        if (matches) matches.textContent = "";
        $("history-range").textContent = "";
      }
      $("history-error").textContent = error.message;
      $("history-error").hidden = false;
      throw error;
    } finally {
      if (current()) {
        pageRequest = null;
        historyPendingOffset = null;
        $("history-loading").hidden = true;
        $("history-list").setAttribute("aria-busy", "false");
        $("history-previous").disabled = historyOffset === 0;
        $("history-next").disabled = !historyHasMore;
      }
    }
  }

  // Renaming needs to detect a failed refresh before accepting another edit.
  // Other callers display the error in this panel and keep the analysis open.
  function load(offset, read) {
    return history(offset, read).catch(() => {});
  }

  function labelExperiments() {
    // Include confirmed edits even if the follow-up list request fails or returns older names.
    const page = Array.from(records.values(), record => record.experiment);
    for (const record of records.values()) record.labelExperiment(page);
  }
  function renderHistory() {
    const list = $("history-list");
    const focused = document.activeElement;
    const hadFocus = focused && list.contains(focused);
    const scrollTop = list.scrollTop;
    const next = new Map();
    for (const item of historyItems) {
      let record = records.get(item.snapshot_id);
      if (record) record.update(item);
      else {
        record = createExperimentHistory({session, experiment: item,
          filters: {q: historyQuery, state: historyState}, getSelection, openAnalysis, chooseExperiment,
          compareAnalyses, deleteExperiment, labelExperiments,
          isActive: () => records.get(item.snapshot_id) === record,
          refresh: history,
        });
      }
      next.set(item.snapshot_id, record);
    }
    for (const [id, record] of records) if (!next.has(id)) record.stopReading();
    records = next;
    labelExperiments();
    const nodes = [...records.values()].map(record => record.node);
    if (nodes.length !== list.children.length || nodes.some((node, i) => node !== list.children[i])) {
      list.replaceChildren(...nodes);
      list.scrollTop = scrollTop;
      if (!hadFocus) return;
      if (list.contains(focused)) focused.focus({preventScroll: true});
      // A rename can take the row out of the current search.
      else if (historyQuery) input.focus();
      else if (historyState) status.focus();
      else $("history-title").focus();
    }
  }
  function applyHistoryFilters(query) {
    if (historyQuery === query && historyState === status.value && $("history-error").hidden) return;
    historyQuery = query;
    historyState = status.value;
    historyOffset = 0;
    historyHasMore = false;
    historyItems = [];
    renderHistory();
    $("history-empty").hidden = true;
    $("history-pages").hidden = true;
    if (matches) matches.textContent = "";
    notice();
    return load(0);
  }

  function updateHistory(value, changed) {
    const record = records.get(value.snapshot_id);
    const listed = record?.experiment.latest_analysis;
    record?.observe(value);
    if (changed) void record?.refreshRuns();
    // Refetch after a state transition so an older list response cannot undo it.
    if (changed && (historyState || historyPendingOffset !== null)) void load();
    return listed?.analysis_id === value.analysis_id ? listed.job.state : undefined;
  }
  function markSelectedHistory() {
    for (const record of records.values()) record.markSelected();
  }
  function focusAnalysis(id) {
    for (const record of records.values()) {
      if (record.focusAnalysis(id)) return;
    }
    $("history-title").focus();
  }
  function refreshAfterDeletion(target) {
    if (target.kind === "experiment") {
      historyItems = historyItems.filter(item => item.snapshot_id !== target.id);
      renderHistory();
    } else {
      for (const record of records.values()) record.forgetAnalysis(target.id);
    }
    return refresh();
  }
  function refresh() {
    const expandedPages = Array.from(records.values(), (record) => record.refreshRuns());
    return Promise.all([load(), ...expandedPages]);
  }
  status.addEventListener("change", search.apply);
  clear.addEventListener("click", () => {
    status.value = "";
    return search.clear();
  });
  $("history-previous").addEventListener("click", () =>
    load(Math.max(0, historyOffset - HISTORY_PAGE_SIZE)),
  );
  $("history-next").addEventListener("click", () =>
    load(historyOffset + HISTORY_PAGE_SIZE),
  );
  return {reset, close, load, refresh, update: updateHistory,
    markSelected: markSelectedHistory, focusAnalysis, refreshAfterDeletion};
}
