import {finished} from "./job-state.js";
import {$, option, shortDate} from "./ui.js";
import {choiceOptions, installFieldHelp, shortId} from "./choices.js";
import {validPage} from "./list-page.js";
import {architectureName} from "./training-architectures.js";

const MODEL_PAGE_SIZE = 50;

function modelChoice({model_version_id: id, architecture_id, created_at}, useDefault = false) {
  const label = [shortId(id), architectureName(architecture_id, true)].filter(Boolean).join(" · ");
  const info = [architectureName(architecture_id), created_at && shortDate(created_at)].filter(Boolean);
  return [useDefault ? "active" : id, (useDefault ? "Default · " : "") + label, [...info, id].join("\n")];
}

export function createModels({session, getSelection, getBusy, getUploadReady, getBatchLocked}) {
  installFieldHelp($("workspace"));
  const knownModels = new Map();
  let models = [];
  let activeModelId = null;
  let modelOffset = 0;
  let modelHasMore = false;
  let modelGeneration = 0;
  let modelsReady = false;
  let modelsLoading = false;
  let changingPage = false;
  function reset() {
    modelGeneration++;
    models = [];
    knownModels.clear();
    activeModelId = null;
    modelOffset = 0;
    modelHasMore = modelsReady = modelsLoading = changingPage = false;
    $("upload-model").replaceChildren();
    $("rerun-model").replaceChildren();
    $("upload-model").value = $("rerun-model").value = "";
    $("rerun-controls").hidden = true;
  }

  function fillModelSelect(name, preferred = null) {
    const select = $(name);
    const selected = preferred ?? select.value;
    const useDefault = preferred != null || (!selected && select.children.length < 2);
    const choices = models.map(model => modelChoice(model));
    // A previously selected published version remains selectable while browsing another page.
    if ((modelOffset || modelHasMore) && selected && selected !== "active" && !choices.some(([id]) => id === selected))
      choices.unshift(modelChoice(knownModels.get(selected) ?? {model_version_id: selected}));
    if (activeModelId) {
      const active = knownModels.get(activeModelId);
      choices.unshift(modelChoice(active ?? {model_version_id: activeModelId}, true));
    }
    const placeholder = choices.length ? "Choose a published model"
      : modelOffset ? "No models on this page" : "No published models";
    select.replaceChildren(option("", placeholder), ...choiceOptions(choices));
    select.value = choices.some(([id]) => id === selected)
      ? selected : useDefault && activeModelId ? "active" : "";
  }

  function updateActions() {
    $("classify").disabled = changingPage || getBusy() || !session.value || !getUploadReady() || !modelsReady || !$("upload-model").value;
    $("export-file").disabled = getBusy() || getBatchLocked();
    $("try-example").disabled = $("export-file").disabled;
    const clear = $("clear-input");
    if (clear) {
      clear.hidden = $("file-details").hidden;
      clear.disabled = $("export-file").disabled;
    }
    const unavailable = getBusy() || modelsLoading || !modelsReady;
    $("upload-model").disabled = unavailable || getBatchLocked() || $("upload-model").children.length < 2;
    $("rerun-model").disabled = unavailable || $("rerun-model").children.length < 2;
    const saved = getSelection()?.metadata;
    const terminal = saved && finished(saved.job);
    $("rerun-controls").hidden = !terminal || !saved.snapshot_id;
    $("rerun").disabled = changingPage || getBusy() || !terminal || !modelsReady || !$("rerun-model").value;
    ["models-previous", "rerun-models-previous"].forEach((id) => {
      $(id).hidden = modelOffset === 0;
      $(id).disabled = getBusy() || modelsLoading;
    });
    ["models-next", "rerun-models-next"].forEach((id) => {
      $(id).hidden = !modelHasMore;
      $(id).disabled = getBusy() || modelsLoading;
    });
  }

  function modelStatus(message, linkToTraining = false) {
    for (const id of ["model-status", "rerun-model-status"]) {
      $(id).textContent = message;
      if (linkToTraining) {
        const link = document.createElement("a");
        link.href = "/training";
        link.dataset.workspaceLink = "";
        link.textContent = "Open Training";
        $(id).append(link);
      }
    }
  }

  async function loadModels(offset = 0, read = session.json, background = false) {
    const workspace = session.epoch;
    const generation = ++modelGeneration;
    modelsLoading = true;
    changingPage = offset !== modelOffset;
    if (!background || !modelsReady) {
      modelStatus("Loading models…");
      updateActions();
    }
    try {
      const data = await read(`/api/v1/models?published_only=true&limit=${MODEL_PAGE_SIZE + 1}&offset=${offset}`);
      if (workspace !== session.epoch || generation !== modelGeneration || !session.value) return;
      if (!validPage(data, MODEL_PAGE_SIZE + 1, offset, "model_version_id") ||
          data.items.some(model => model.model_version_id === "active") ||
          (data.active_model_version_id != null && (typeof data.active_model_version_id !== "string" ||
            !data.active_model_version_id || data.active_model_version_id === "active")))
        throw new Error("The service returned an inconsistent page of published models. Refresh to try again.");
      if (offset > 0 && !data.items.length) return loadModels(0);
      const page = data.items.slice(0, MODEL_PAGE_SIZE);
      const hasMore = data.items.length > MODEL_PAGE_SIZE;
      const initialRerun = modelsReady ? null : getSelection()?.metadata?.job.model?.model_version_id;
      const sameChoices = modelsReady && activeModelId === data.active_model_version_id &&
        modelOffset === offset && modelHasMore === hasMore && models.length === page.length &&
        models.every((model, index) => model.model_version_id === page[index].model_version_id);
      // Retain descriptors only for this page and the versions still on screen.
      const keep = new Set([data.active_model_version_id, $("upload-model").value, $("rerun-model").value]);
      for (const id of knownModels.keys()) if (!keep.has(id)) knownModels.delete(id);
      for (const model of page) knownModels.set(model.model_version_id, model);
      models = page;
      activeModelId = data.active_model_version_id;
      modelOffset = offset;
      modelHasMore = hasMore;
      modelsReady = true;
      if (!background || !sameChoices) {
        fillModelSelect("upload-model");
        fillModelSelect("rerun-model", initialRerun);
      }
      const empty = !models.length && !activeModelId;
      const admin = session.value.principal.role === "admin";
      modelStatus(!empty ? "" : offset ? "Return to the previous page for more models."
        : admin ? "Publish a model to start an analysis. " : "Ask your administrator to publish a model.",
        empty && !offset && admin);
    } catch (error) {
      if (workspace === session.epoch && generation === modelGeneration) {
        if (error.status === 403 || error.status === 404) reset();
        modelStatus(error.message);
        updateActions();
      }
    } finally {
      if (workspace === session.epoch && generation === modelGeneration) {
        modelsLoading = changingPage = false;
        updateActions();
      }
    }
  }

  function selectedModel(name) {
    return $(name).value;
  }
  $("upload-model").addEventListener("change", updateActions);
  $("rerun-model").addEventListener("change", updateActions);
  ["models-previous", "rerun-models-previous"].forEach((id) =>
    $(id).addEventListener("click", () => loadModels(Math.max(0, modelOffset - MODEL_PAGE_SIZE))));
  ["models-next", "rerun-models-next"].forEach((id) =>
    $(id).addEventListener("click", () => loadModels(modelOffset + MODEL_PAGE_SIZE)));
  function refresh(background = false) {
    if (!modelsLoading) return loadModels(modelOffset, session.json, background);
  }
  return {reset, load: loadModels,
    refresh, fillSelect: fillModelSelect, updateActions,
    selected: selectedModel, get ready() { return modelsReady; }};
}
