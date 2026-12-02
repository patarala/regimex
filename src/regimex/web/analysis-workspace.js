import {createModels} from "./models.js";
import {createHistory} from "./history.js";
import {createComparison} from "./comparison.js";
import {createAnalysis} from "./analysis.js";
import {createStorage} from "./storage.js";
import {$} from "./ui.js";

export function createAnalysisWorkspace({session, deletion, navigate, rememberAnalysis, rememberComparison, isOpen, uuid}) {
  let opened = false, refreshOnOpen = null;
  const getSelection = () => analysis.current;
  const models = createModels({session, getSelection,
    getBusy: () => analysis.busy, getUploadReady: () => analysis.uploadReady,
    getBatchLocked: () => analysis.batchLocked});
  const history = createHistory({session, getSelection, openAnalysis: (id) => analysis.open(id),
    chooseExperiment: experiment => analysis.chooseExperiment(experiment),
    deleteExperiment: (id, title) => deletion.open("experiment", id, title),
    compareAnalyses: (first, second) => {
      const opening = openComparison(first.analysis_id, second.analysis_id);
      $("analysis-title").focus();
      return opening;
    }});
  const comparison = createComparison({session, getSelection, openComparison, rememberComparison});
  const storage = createStorage({session});
  const analysis = createAnalysis({session, models, history, comparison, showSetup: () => navigate("/"),
    onStorageChange: () => { void storage.load(); },
    onSelectionChange: () => deletion.close(),
    onResultReady: () => restoreComparison(new URL(location.href)),
    rememberAnalysis,
    deleteAnalysis: (id, title) => deletion.open("analysis", id, title)});

  function openComparison(analysis, compare) {
    return navigate("/?" + new URLSearchParams({analysis, compare}));
  }

  function restoreComparison(url) {
    const active = () => session.value && isOpen() && !document.hidden && location.href === url.href &&
      analysis.current?.id === url.searchParams.get("analysis");
    const other = url.searchParams.get("compare");
    const id = other && uuid.test(other) ? other : null;
    if (active()) return comparison.restore(id, active);
  }

  async function restoreAnalysis(url, resumed) {
    const analysisId = url.searchParams.get("analysis");
    if (analysisId && uuid.test(analysisId)) {
      if (analysis.current?.id !== analysisId) return analysis.open(analysisId, {restore: true});
      if (resumed) await resumed;
      else if (analysis.current.loading) await analysis.current.loading;
      if (analysis.current?.metadata) await restoreComparison(url);
    } else if (analysis.current) {
      deletion.close();
      analysis.clearSelection();
    }
  }

  function setVisible(visible, id = analysis.current?.id) {
    const resumed = analysis.setVisible(visible, id);
    if (!visible) comparison.cancelRestore();
    return resumed;
  }

  function refreshWorkspace(background = false) {
    void models.refresh(background);
    void storage.load();
    if (!background) void analysis.refreshSaved();
    return history.refresh();
  }

  $("refresh-analyses").addEventListener("click", () => {
    void deletion.load();
    return refreshWorkspace();
  });

  return {
    async show(url) {
      const resumed = setVisible(!document.hidden, url.searchParams.get("analysis"));
      let initialHistory;
      if (!opened) {
        opened = true;
        void storage.load();
        void deletion.load();
        void models.load();
        initialHistory = history.load();
      } else if (refreshOnOpen) {
        if (refreshOnOpen === "workspace") initialHistory = refreshWorkspace(true);
        else void models.refresh(true);
        refreshOnOpen = null;
      }
      await Promise.all([initialHistory, restoreAnalysis(url, resumed)]);
      if (isOpen() && analysis.current?.metadata && analysis.current.id === url.searchParams.get("analysis"))
        analysis.updateTitle();
    },
    clearSelection: analysis.clearSelection,
    close() {
      if (opened) refreshOnOpen ??= "models";
      setVisible(false);
    },
    visibilityChanged() {
      const visible = isOpen() && !document.hidden;
      const resumed = setVisible(visible);
      if (visible && !resumed && analysis.current?.metadata?.result_available)
        void restoreComparison(new URL(location.href));
    },
    refreshAfterReturn() {
      if (isOpen()) void refreshWorkspace(true);
      else if (opened) refreshOnOpen = "workspace";
    },
    refreshModels: () => models.load(),
    deleted(target) {
      if (target.kind !== "model_weights") {
        analysis.forgetDeleted(target);
        void history.refreshAfterDeletion(target);
      }
      void storage.load();
    },
    reset() {
      opened = false;
      refreshOnOpen = null;
      storage.reset();
      history.reset();
      models.reset();
      analysis.reset();
    },
  };
}
