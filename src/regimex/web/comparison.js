import {choiceOptions, modelLabel} from "./choices.js";
import {validPage} from "./list-page.js";
import {$, notice, option, setPreview, shortDate} from "./ui.js";
import {createBackoff, isTransientRequestError} from "./request-retry.js";
import {shortRecordId} from "./record-id.js";

const COMPARISON_PAGE_SIZE = 20;
const RETRY_NOTICE = "Reconnecting to the comparison…";

export function createComparison({session, getSelection, openComparison, rememberComparison}) {
  let comparisonGeneration = 0;
  let comparedId = null, restoring = null, comparisonError = "";
  let comparisonOffset = 0;
  let comparisonHasMore = false;
  let comparisonItems = [];
  function eligible(item, selection) {
    return item?.analysis_id && item.analysis_id !== selection.id &&
      item.snapshot_id === selection.metadata.snapshot_id && item.job?.state === "succeeded" && item.result_available;
  }
  function cancelRestore() {
    if (!restoring) return;
    clearTimeout(restoring.timer);
    restoring.controller.abort();
    restoring = null;
    if ($("notice").textContent === RETRY_NOTICE) notice();
  }

  function reset() {
    cancelRestore();
    clearComparison();
    setPreview("report-preview");
    $("comparison-controls").hidden = true;
    $("comparison-controls").open = false;
    comparisonGeneration++;
    comparisonOffset = 0;
    comparisonHasMore = false;
    comparisonItems = [];
    $("comparison-target").replaceChildren();
    $("comparison-target").disabled = true;
    $("compare").disabled = true;
    $("comparison-previous").hidden = $("comparison-next").hidden = true;
    $("comparison-status").textContent = "";
  }

  function clearComparison() {
    comparedId = null;
    setPreview("comparison-preview");
    $("comparison-actions").hidden = true;
    $("download-comparison").removeAttribute("href");
  }

  async function comparisonPage(offset = comparisonOffset, refresh = false) {
    const selection = getSelection();
    if (!session.value || selection?.metadata?.job.state !== "succeeded"
      || !selection.metadata.snapshot_id) return;
    const generation = ++comparisonGeneration;
    const workspace = session.epoch;
    const active = () => workspace === session.epoch && getSelection() === selection
      && generation === comparisonGeneration;
    $("comparison-target").disabled = $("compare").disabled = true;
    $("comparison-previous").disabled = $("comparison-next").disabled = true;
    $("comparison-status").textContent = "Loading completed analyses…";
    try {
      const query = new URLSearchParams({
        snapshot_id: selection.metadata.snapshot_id,
        state: "succeeded", limit: COMPARISON_PAGE_SIZE + 1, offset,
      });
      const data = await session.json(`/api/v1/analyses?${query}`);
      if (!active()) return;
      if (!validPage(data, COMPARISON_PAGE_SIZE + 1, offset, "analysis_id"))
        throw new Error("The completed analyses page is inconsistent. Refresh to try again.");
      if (offset > 0 && !data.items.length) return comparisonPage(0, refresh);
      comparisonOffset = offset;
      comparisonHasMore = data.items.length > COMPARISON_PAGE_SIZE;
      comparisonItems = data.items.slice(0, COMPARISON_PAGE_SIZE).filter(item => eligible(item, selection));
      const picker = $("comparison-target");
      const previousTarget = picker.value;
      const ids = comparisonItems.map(item => item.analysis_id);
      const versions = comparisonItems.map(item => item.job.model?.model_version_id);
      const choices = comparisonItems.map(({analysis_id: id, job}) => {
        const version = job.model?.model_version_id;
        const date = shortDate(job.created_at);
        const label = modelLabel(version, versions) + " · " + date + " · #" + shortRecordId(id, ids);
        return [id, label, [version, date, id].filter(Boolean).join("\n")];
      });
      picker.replaceChildren(option("", "Choose an analysis"), ...choiceOptions(choices));
      const soleTarget = offset === 0 && !comparisonHasMore && comparisonItems.length === 1;
      const previousAvailable = comparisonItems.some(item => item.analysis_id === previousTarget);
      picker.value = previousAvailable ? previousTarget : soleTarget ? comparisonItems[0].analysis_id : "";
      $("compare").disabled = !picker.value;
      $("comparison-status").textContent = comparisonItems.length ? "" : offset || comparisonHasMore
        ? "No other completed analyses on this page."
        : "No other completed analyses of this experiment yet. Run it again to compare results.";
      $("comparison-previous").hidden = offset === 0;
      $("comparison-next").hidden = !comparisonHasMore;
      picker.disabled = comparisonItems.length === 0;
      selection.comparisonLoaded = true;
      const viewed = comparedId;
      if (refresh && viewed && !comparisonItems.some(item => item.analysis_id === viewed)) {
        // A paginated list cannot establish that the other run was deleted.
        if (offset || comparisonHasMore) {
          try {
            const row = await session.json("/api/v1/analyses/" + encodeURIComponent(viewed));
            if (!active() || comparedId !== viewed) return;
            if (row.analysis_id !== viewed)
              throw new Error("The service returned a different comparison target. Refresh to try again.");
            if (eligible(row, selection)) return;
          } catch (error) {
            if (!active() || comparedId !== viewed) return;
            if (error.status !== 404 && error.status !== 403) throw error;
          }
        }
        showReport();
        rememberComparison(null, true);
      }
    } catch (error) {
      if (!active()) return;
      $("comparison-status").textContent = error.message;
      if (selection.comparisonLoaded && isTransientRequestError(error)) {
        $("comparison-target").disabled = comparisonItems.length === 0;
        $("compare").disabled = !comparisonItems.some(item => item.analysis_id === $("comparison-target").value);
      }
    } finally {
      if (active()) {
        $("comparison-previous").disabled = comparisonOffset === 0;
        $("comparison-next").disabled = !comparisonHasMore;
      }
    }
  }

  function compare() {
    const selection = getSelection();
    const other = comparisonItems.find((item) => item.analysis_id === $("comparison-target").value);
    if (selection && other) return openComparison(selection.id, other.analysis_id);
  }
  function display(selection, other) {
    if (getSelection() !== selection || !selection?.metadata || !other
      || other.analysis_id === selection.id || other.snapshot_id !== selection.metadata.snapshot_id
      || selection.metadata.job.state !== "succeeded" || other.job.state !== "succeeded"
      || !selection.metadata.result_available || !other.result_available) return false;
    const path = `/api/v1/analyses/${selection.id}/comparison`;
    const query = `other=${encodeURIComponent(other.analysis_id)}`;
    setPreview("comparison-preview", `${path}/preview?${query}`);
    $("report-preview").hidden = true;
    $("download-comparison").href = `${path}?${query}`;
    $("download-comparison").download = `regimex-comparison-${selection.id}-${other.analysis_id}.html`;
    $("comparison-actions").hidden = false;
    comparedId = other.analysis_id;
    return true;
  }

  function showReport() {
    clearComparison();
    const report = $("download-report").getAttribute("href");
    setPreview("report-preview", report ? report + "/preview" : null);
  }

  function forgetAnalysis(id) {
    const selection = getSelection();
    if (!selection?.metadata?.result_available) return;
    if (id === comparedId || id === restoring?.id) {
      cancelRestore();
      showReport();
      rememberComparison(null, true);
    }
    if (selection.comparisonLoaded && !comparisonItems.some(item => item.analysis_id === id)) return;
    selection.comparisonLoaded = false;
    comparisonGeneration++;
    if ($("comparison-controls").open) void comparisonPage(comparisonOffset);
  }

  async function restore(id, isCurrent) {
    if (!isCurrent() || restoring?.id === id) return;
    cancelRestore();
    if (comparisonError && $("notice").textContent === comparisonError) notice();
    comparisonError = "";
    const selection = getSelection();
    if (!id || !selection?.metadata) return showReport();
    if (id === comparedId) return;
    clearComparison();
    // Keep an already-open report visible during navigation. A direct comparison
    // link only needs the comparison document and can leave the report unloaded.
    const frame = $("report-preview");
    frame.hidden = frame.getAttribute("src") === null;
    const request = {id, controller: new AbortController(), timer: null};
    restoring = request;
    const active = () => restoring === request && selection === getSelection() && isCurrent();
    const retry = createBackoff(1000);
    async function readTarget() {
      if (!active()) return;
      let other;
      try {
        other = await session.json("/api/v1/analyses/" + encodeURIComponent(id),
          {signal: request.controller.signal});
      } catch (error) {
        if (!active()) return;
        if (!isTransientRequestError(error)) {
          if (error.status === 404 || error.status === 403) forgetAnalysis(id);
          showReport();
          cancelRestore();
          comparisonError = error.message;
          notice(comparisonError, true);
          return;
        }
        showReport();
        notice(RETRY_NOTICE);
        request.timer = setTimeout(readTarget, retry.next(error));
        return;
      }
      if (!active()) return;
      cancelRestore();
      if (other?.analysis_id !== id || !display(selection, other)) {
        showReport();
        rememberComparison(null, true);
        comparisonError = "Choose another completed analysis of this experiment to compare.";
        notice(comparisonError, true);
      }
    }
    return readTarget();
  }
  $("comparison-controls").addEventListener("toggle", () => {
    if ($("comparison-controls").open && !getSelection()?.comparisonLoaded) return comparisonPage();
  });
  $("comparison-target").addEventListener("change", () => {
    $("compare").disabled = !comparisonItems.some((item) => item.analysis_id === $("comparison-target").value);
  });
  $("comparison-previous").addEventListener("click", () =>
    comparisonPage(Math.max(0, comparisonOffset - COMPARISON_PAGE_SIZE)));
  $("comparison-next").addEventListener("click", () =>
    comparisonPage(comparisonOffset + COMPARISON_PAGE_SIZE));
  $("comparison-refresh").addEventListener("click", () => comparisonPage(comparisonOffset, true));
  $("compare").addEventListener("click", compare);
  $("close-comparison").addEventListener("click", () => {
    cancelRestore();
    showReport();
    rememberComparison(null);
    const picker = $("comparison-target");
    if ($("comparison-controls").open && !picker.disabled) picker.focus();
    else $("analysis-title").focus();
  });
  return {reset, restore, cancelRestore, forgetAnalysis};
}
