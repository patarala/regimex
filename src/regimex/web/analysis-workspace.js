import {createModels} from "./models.js";
import {createHistory} from "./history.js";
import "./plotly-cache.js";
import {createComparison} from "./comparison.js";
import {createAnalysis} from "./analysis.js";
import {createStorage} from "./storage.js";
import {$} from "./ui.js";

const NAVIGATION_FRESH_MS = 5000;

export function createAnalysisWorkspace({session, deletion, navigate, rememberAnalysis, rememberComparison, isOpen, uuid}) {
  let opened = false, refreshOnOpen = false;
  let lastWorkspaceRead = -Infinity;
  let initialRead = null;
  const getSelection = () => analysis.current;
  const models = createModels({session, getSelection,
    getBusy: () => analysis.busy, getUploadReady: () => analysis.uploadReady,
    getBatchLocked: () => analysis.batchLocked});
  const history = createHistory({session, getSelection, openAnalysis: (id) => analysis.open(id),
    chooseExperiment: (experiment, snapshotLabel) => analysis.chooseExperiment(experiment, snapshotLabel),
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
    const pending = analysis.current;
    if (pending?.submittedFrom === url.href) {
      // Keep Back/Forward history intact when the confirmation arrived in another section.
      if (pending.acceptedId) return navigate("/?analysis=" + pending.acceptedId, true);
      if (pending.rejection) return analysis.restoreRejectedRerun(pending);
      return;
    }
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

  async function loadInitialPanels({workspace, retryAt} = {}) {
    const epoch = session.epoch;
    initialRead = epoch;
    // Older APIs omit the field. A null value means the server already tried the read.
    const snapshot = workspace === undefined ? session.json("/api/v1/workspace") : workspace;
    let fallback = Promise.resolve();

    // Start each panel's own request guard before waiting for the shared read.
    // A refresh, a submission or a sign-out can supersede individual panels.
    const panel = name => async (path, options) => {
      if (snapshot === null) {
        const error = new Error("The Analyses panels are temporarily unavailable.");
        const wait = retryAt - Date.now();
        if (wait > 0) throw session.delayRead(path, error, wait);
        throw error;
      }
      try {
        return (await snapshot)?.[name];
      } catch (error) {
        // A rolling upgrade can still route a request to an older API. Read
        // panels in order there, and never multiply a capacity or auth error.
        if (error.status !== 404 && error.status !== 500) throw error;
        const next = fallback.then(() => {
          if (initialRead !== epoch) throw error;
          if (!isOpen()) {
            opened = false;
            throw error;
          }
          return session.json(path, options);
        });
        fallback = next.catch(() => {});
        return next;
      }
    };
    try {
      await Promise.all([
        history.load(0, panel("experiments")),
        models.load(0, panel("models")),
        storage.load(panel("storage")),
        deletion.load(0, panel("deletions")),
      ]);
    } finally {
      if (initialRead === epoch) initialRead = null;
    }
  }

  function refreshWorkspace(background = false) {
    if (background && initialRead !== null) return;
    lastWorkspaceRead = Date.now();
    void models.refresh(background);
    void storage.load();
    void analysis.refreshSaved(background);
    void deletion.load();
    return history.refresh();
  }

  $("refresh-analyses").addEventListener("click", () => {
    return refreshWorkspace();
  });

  return {
    async show(url, {restoreFocus, newAnalysis, initialPanels} = {}) {
      const previousId = analysis.current?.id;
      const resumed = setVisible(!document.hidden, url.searchParams.get("analysis"));
      let initialHistory;
      if (!opened) {
        opened = true;
        refreshOnOpen = false;
        const now = Date.now();
        if (initialPanels?.workspace && now - initialPanels.receivedAt >= NAVIGATION_FRESH_MS)
          initialPanels = undefined;
        lastWorkspaceRead = initialPanels?.receivedAt ?? now;
        initialHistory = loadInitialPanels(initialPanels);
      } else if (refreshOnOpen) {
        if (Date.now() - lastWorkspaceRead >= NAVIGATION_FRESH_MS) initialHistory = refreshWorkspace(true);
        refreshOnOpen = false;
      }
      const opening = restoreAnalysis(url, resumed);
      if (restoreFocus) {
        if (url.searchParams.has("analysis")) $("analysis-title").focus();
        else if (newAnalysis) $("upload-title").focus();
        else if (previousId) history.focusAnalysis(previousId);
      }
      await Promise.all([initialHistory, opening]);
      if (isOpen() && analysis.current?.metadata && analysis.current.id === url.searchParams.get("analysis"))
        analysis.updateTitle();
    },
    clearSelection: analysis.clearSelection,
    close() {
      if (opened) refreshOnOpen = true;
      history.close();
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
      else if (opened) {
        refreshOnOpen = true;
        lastWorkspaceRead = -Infinity;
      }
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
      refreshOnOpen = false;
      initialRead = null;
      storage.reset();
      history.reset();
      models.reset();
      analysis.reset();
    },
  };
}
