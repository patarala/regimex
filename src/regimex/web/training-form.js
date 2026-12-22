import {$, element, option} from "./ui.js";
import {choiceOptions, installFieldHelp} from "./choices.js";
import {displayName} from "./display-name.js";
import {parseTrainingJSON, readTrainingRequest, trainingFieldsBody, trainingRequestKey} from "./training-json.js";
import {createTrainingPolicy, policyDraft, validateTrainingLimits} from "./training-policy.js";
import {createSizePicker, validateModelFields} from "./training-size.js";
import {createDataPreparation} from "./training-preparation.js";
import {datasetChoice, datasetOptions, defaultProfile, trainingProfiles} from "./training-data.js";
import {architectureName, availableArchitectures, canonicalArchitectureId} from "./training-architectures.js";
import {createTrainingVariants} from "./training-variants.js";
import {createFitEstimate} from "./training-estimate.js";

const selectionFields = {
  "training-dataset": "dataset_id", "training-architecture": "architecture_id",
  "training-labels": "labels_reference_set_id", "training-validation": "validation_reference_set_id",
  "training-benchmark": "benchmark_selection_id",
};
const selectors = Object.keys(selectionFields);
const runtimes = ["training-runtime", "training-inference"];
const api = "/api/v1/";

function choices(id, items, empty) {
  const select = $(id);
  select.replaceChildren(...(items.length ? choiceOptions(items) : [option("", empty)]));
  select.disabled = !items.length;
}

function readSettings(id) {
  const field = $(id), input = field.value.trim();
  if (!input) return undefined;
  try {
    const value = JSON.parse(input);
    if (value && typeof value === "object" && !Array.isArray(value)) return input;
  } catch {
    // Use the same field-level message for malformed JSON and the wrong JSON type.
  }
  $("training-advanced-settings").open = true;
  field.setAttribute("aria-invalid", "true");
  field.focus();
  throw new Error("Enter a JSON object for " + field.labels[0].firstChild.textContent.trim() + ".");
}

function formBody(name, selections, profile, {policy, parameters, training_runtime, inference_runtime}) {
  return trainingFieldsBody({display_name: name?.trim() ? name : undefined, ...selections,
    analysis_profile_id: profile}, {policy, parameters, training_runtime, inference_runtime});
}

// A tab can open Training for the first time after an upgrade. Install these
// controls with the module that reads them, even if the page predates them.
function decoderField(id, help) {
  const field = element("div");
  const label = element("label", "Interval decoder");
  label.htmlFor = id;
  label.dataset.help = help;
  const select = element("select");
  select.id = id;
  field.append(label, select);
  return field;
}

export function createTrainingForm({session, eachPage, navigate, preparationPath, onEdit, onError, duration}) {
  let generation = 0, busy = false, architectures = new Map(), draft = null;
  let currentArchitecture = null;
  let sourceConfiguration = null;
  let jsonBase = null, importedBody = null, detachedJSON = false;
  let converting = false, loading = false, catalogReady = false, analysisProfile;
  let pendingPreparation = null;
  const jsonField = $("training-json");
  const architectureDrafts = new Map();
  const timingArchitectures = new Set();
  const timingField = element("div"), timingLabel = element("label");
  const timing = element("input");
  timing.type = "checkbox";
  timing.id = "training-warm-inference";
  const timingHelp = element("p",
    "Time 20 predictions on one validation instrument after training. Uses the run’s time budget.", "hint");
  timingHelp.id = "training-warm-inference-help";
  timing.setAttribute("aria-describedby", timingHelp.id);
  timingLabel.append(timing, " Measure warm inference");
  timingField.append(timingLabel, timingHelp);
  timingField.hidden = true;
  $("training-advanced-settings").append(timingField);
  const datasetsById = new Map();
  const policy = createTrainingPolicy($("training-policy"));
  const sizePicker = createSizePicker();
  // A tab can open Training after an update while its original form is still mounted.
  const variants = $("training-add-run") && createTrainingVariants({
    currentBody: payload, onEdit() { estimate?.reset(); onEdit(); }, onError,
    async loadBody(body) {
      if (jsonBase) {
        // The form still holds a different member. Only switch back after
        // applying the newly selected member, even if its JSON is unchanged.
        showEditor(body, body, true);
        return true;
      }
      const stamp = generation;
      await applyRequest(body, body);
      return stamp === generation;
    },
  });
  const requestBody = variants?.payload ?? payload;
  const estimateButton = $("training-estimate");
  const estimate = estimateButton && createFitEstimate({session, duration, body: requestBody, onError});
  const catalog = {session, eachPage};
  const datasetField = $("training-dataset").parentElement;
  const profileField = decoderField("training-profile",
    "Only labels and benchmarks prepared for this decoder are available. Exact favors fewer interval changes when costs tie.");
  profileField.hidden = true;
  datasetField.after(profileField);
  $("preparation-steps").parentElement.after(decoderField("preparation-profile",
    "The decoder turns predictions into intervals. Standard reproduces earlier runs. Exact sums costs precisely and favors fewer changes when costs tie. Both use the same labeling rules."));
  $("preparation-profile").required = true;
  choices("preparation-profile", Array.from(trainingProfiles));
  const preparation = createDataPreparation({session, navigate, preparationPath, onUse: usePreparedData});
  const hint = $("training-prerequisite");
  const firstDataset = $("training-prepare-first");
  firstDataset.addEventListener("click", () => {
    const panel = $("data-preparation");
    panel.open = true;
    panel.querySelector("summary").focus();
  });
  function architectureFor(id) {
    return architectures.get(canonicalArchitectureId(id));
  }
  function resolveArchitectureId(id) {
    return architectureFor(id)?.architecture_id ?? id;
  }
  function checkTiming(request) {
    if (request.measure_warm_inference && !timingArchitectures.has(canonicalArchitectureId(request.architecture_id)))
      throw new Error("Warm inference timing is unavailable for this model. Remove measure_warm_inference to continue.");
  }
  function showTiming(enabled) {
    timingField.hidden = !timingArchitectures.has(canonicalArchitectureId(currentArchitecture));
    timing.checked = !timingField.hidden && Boolean(enabled);
  }
  function feedback(message = "", ...actions) {
    hint.replaceChildren();
    hint.hidden = !message;
    if (!message) return;
    hint.append(message);
    for (const [action, handler] of actions) {
      const retry = typeof handler === "function";
      const el = document.createElement(retry ? "button" : "a");
      el.textContent = action;
      if (retry) {
        el.type = "button";
        el.className = "quiet";
        el.addEventListener("click", handler);
      } else {
        el.href = "/docs#/default/" + handler;
      }
      hint.append(" ", el);
    }
  }
  function updateSubmit() {
    const locked = busy || converting || pendingPreparation !== null;
    preparation.setFormReady(catalogReady && !loading && !locked);
    $("training-fields").disabled = Boolean(jsonBase || sourceConfiguration);
    $("training-parameters").disabled = !currentArchitecture;
    $("training-edit-mode").disabled = locked || loading;
    $("training-discard-json").disabled = locked;
    $("training-json").readOnly = locked;
    $("training-submit").disabled = locked || (!jsonBase && selectors.some(id => $(id).disabled || !$(id).value));
    variants?.setLocked(locked || loading);
    estimate?.setLocked($("training-submit").disabled);
  }
  function saveArchitecture() {
    if (currentArchitecture) architectureDrafts.set(currentArchitecture, {
      policy: policy.snapshot(), parameters: $("training-parameters").value,
      timing: timing.checked,
    });
  }
  function selectArchitecture() {
    saveArchitecture();
    const architecture = architectureFor($("training-architecture").value);
    currentArchitecture = architecture?.architecture_id;
    const saved = architectureDrafts.get(currentArchitecture);
    showTiming(saved?.timing);
    policy.select(architecture, saved?.policy);
    $("training-parameters").value = saved?.parameters ?? "{}";
    sizePicker.selectArchitecture(architecture);
    $("training-parameters").removeAttribute("aria-invalid");
    updateSubmit();
  }
  const dependent = ["training-labels", "training-validation", "training-benchmark"];
  function showDatasets() {
    choices("training-dataset", Array.from(datasetsById.values()), "No development datasets");
  }
  function restoreChoice(id, saved) {
    if (saved != null) $(id).value = saved;
  }
  function showProfiles({profiles = [], profile} = {}) {
    const show = profiles.length > 1 || (profile && profile !== defaultProfile);
    profileField.hidden = !show;
    datasetField.classList.toggle("training-wide", !show);
    choices("training-profile", profiles, "");
    $("training-profile").value = profile ?? "";
    $("training-profile").disabled = profiles.length < 2;
  }
  function setDatasetOptions(options) {
    estimate?.reset();
    showProfiles(options);
    for (const id of dependent)
      choices(id, options[id], id === "training-benchmark" ? "No eligible benchmarks" : "No matching references");
  }
  async function loadDataset() {
    pendingPreparation = null;
    const stamp = ++generation, valid = () => generation === stamp;
    const id = $("training-dataset").value;
    loading = Boolean(id);
    feedback();
    for (const key of dependent) choices(key, [], id ? "Loading…" : "Choose a dataset first");
    firstDataset.hidden = Boolean(id) || !$("training-dataset").disabled;
    updateSubmit();
    if (!id) {
      if (!$("training-dataset").disabled) feedback("The saved dataset is unavailable. Choose a development dataset to continue.");
      return;
    }
    try {
      const saved = draft?.["training-dataset"] === id && dependent.some(field => draft[field] != null);
      const savedProfile = saved ? draft.analysisProfile ?? defaultProfile : undefined;
      const selected = analysisProfile ?? savedProfile;
      const options = await datasetOptions(catalog, id, valid, selected);
      if (!valid()) return;
      setDatasetOptions(options);
      if (options.profile !== (analysisProfile ?? defaultProfile)) analysisProfile = options.profile;
      if (savedProfile === options.profile)
        for (const field of dependent) restoreChoice(field, draft[field]);
      if (!options["training-labels"].length || !options["training-validation"].length)
        feedback(options.profiles.length > 1 ?
          "Choose another decoder or add matching references for training and validation." :
          "This dataset needs compatible references for both training and validation.",
          ["Create references", "create_references_api_v1_reference_sets_post"]);
      else if (!options["training-benchmark"].length)
        feedback(options.profiles.length > 1 ?
          "No benchmark is open for this decoder. Choose another decoder or reserve a benchmark." :
          "This dataset has no benchmark open for model selection.",
          ["Reserve a benchmark", "reserve_api_v1_benchmarks_post"],
          ["Start benchmark selection", "selection_start_api_v1_benchmarks_selection_start_post"]);
      else if (!architectures.size) feedback("Install a training backend to start a run.");
      else if (!currentArchitecture) feedback("The saved architecture is unavailable. Choose an installed training backend.");
      else if (dependent.some(field => !$(field).value))
        feedback("A saved selection is unavailable. Choose the missing labels or benchmark to continue.");
    } catch (error) {
      if (valid()) feedback(error.message, ["Retry", loadDataset]);
    }
    if (valid()) { loading = false; updateSubmit(); }
  }
  async function usePreparedData(record, preparationCurrent) {
    if (jsonBase) throw new Error("Switch to the form to select the prepared data.");
    // Keep the old selection visible, but do not submit or copy it while its replacement loads.
    const valid = () => pendingPreparation === valid && preparationCurrent();
    pendingPreparation = valid;
    updateSubmit();
    try {
      return await applyPreparedData(record, valid);
    } catch (error) {
      if (valid()) throw error;
      return false;
    } finally {
      if (pendingPreparation === valid) {
        pendingPreparation = null;
        updateSubmit();
      }
    }
  }
  async function applyPreparedData({outputs, benchmark_id, request}, valid) {
    const [dataset, options] = await Promise.all([
      session.json(api + "datasets/" + encodeURIComponent(outputs.development)),
      datasetOptions(catalog, outputs.development, valid, request.analysis_profile_id ?? defaultProfile),
    ]);
    if (!valid() || jsonBase) return false;
    if (dataset.dataset_id !== outputs.development)
      throw new Error("The returned dataset does not match the prepared training data. Reload the preparation.");
    const selected = {"training-labels": outputs.train, "training-validation": outputs.validation,
      "training-benchmark": benchmark_id};
    if (options.profile !== (request.analysis_profile_id ?? defaultProfile) ||
        dependent.some(id => !options[id].some(([value]) => value === selected[id])))
      throw new Error("The prepared references or benchmark are no longer available for training.");
    datasetsById.set(dataset.dataset_id, datasetChoice(dataset));
    showDatasets();
    analysisProfile = request.analysis_profile_id;
    const picker = $("training-dataset");
    picker.value = dataset.dataset_id;
    firstDataset.hidden = true;
    setDatasetOptions(options);
    for (const id of dependent) $(id).value = selected[id];
    loading = false;
    feedback();
    picker.dispatchEvent(new Event("input", {bubbles: true}));
    return true;
  }
  async function open(preparationId = null) {
    installFieldHelp($("training-config"));
    if ($("training-config").hidden) {
      $("training-name").value = draft?.["training-name"] || "";
      for (const id of runtimes) $(id).value = draft?.[id] ?? "";
      $("training-form-settings").open = Boolean(draft?.policyExpanded);
      $("training-advanced-settings").open = Boolean(draft?.advancedExpanded);
      analysisProfile = draft?.analysisProfile;
      importedBody = draft?.importedBody;
      if (draft?.jsonBase) showEditor(draft.jsonBase, draft.jsonText, draft.detachedJSON);
    }
    $("training-config").hidden = false;
    preparation.open(preparationId);
    await loadCatalog();
  }
  async function loadCatalog() {
    const stamp = ++generation, valid = () => generation === stamp;
    firstDataset.hidden = true;
    catalogReady = false;
    loading = true;
    timingArchitectures.clear();
    feedback();
    showProfiles();
    for (const id of selectors) choices(id, [], "Loading…");
    updateSubmit();
    try {
      const [datasets, backends] = await Promise.all([
        eachPage(api + "datasets?development_only=true", valid,
          page => preparation.setExperimentLimit(page.max_generation_experiments)),
        eachPage(api + "architectures", valid, page => {
          variants?.setLimit(page.max_training_group_size);
          for (const id of page.warm_inference_architectures ?? [])
            timingArchitectures.add(canonicalArchitectureId(id));
          if (estimateButton) estimateButton.hidden = !page.max_training_group_size;
        }),
      ]);
      if (!valid()) return;
      catalogReady = true;
      datasetsById.clear();
      for (const row of datasets) {
        if (row.partitions.train && row.partitions.validation)
          datasetsById.set(row.dataset_id, datasetChoice(row));
      }
      showDatasets();
      architectures = availableArchitectures(backends);
      choices("training-architecture", Array.from(architectures.values(),
        row => [row.architecture_id, architectureName(row.architecture_id)]), "No training backends");
      restoreChoice("training-dataset", draft?.["training-dataset"]);
      restoreChoice("training-architecture", resolveArchitectureId(draft?.["training-architecture"]));
      selectArchitecture();
      if (sourceConfiguration) {
        const source = sourceConfiguration;
        try {
          await applyRequest(source, source, true);
        } catch (error) {
          if (!valid()) return;
          // Keep the saved settings editable when the current form cannot represent them.
          const fallback = loadDataset(), fallbackStamp = generation;
          await fallback;
          if (generation !== fallbackStamp) return;
          sourceConfiguration = null;
          showEditor(fieldsBody(), source);
          feedback(error.message);
          markJsonError("training-prerequisite");
          return;
        }
        if (valid()) {
          sourceConfiguration = null;
          loading = false;
          updateSubmit();
          if (document.activeElement === $("training-config-title")) $("training-name").focus();
        }
        return;
      }
      await loadDataset();
    } catch (error) {
      if (valid()) {
        loading = false;
        updateSubmit();
        feedback(error.message, ["Retry loading training options", loadCatalog]);
      }
    }
  }
  function close(remember = true) {
    estimate?.reset();
    if (estimateButton) estimateButton.hidden = true;
    pendingPreparation = null;
    preparation.close();
    if (!remember) {
      variants?.discard();
      draft = null;
      sourceConfiguration = null;
      architectureDrafts.clear();
    } else if (!$("training-config").hidden) {
      saveArchitecture();
      draft = {...draft};
      if (catalogReady) {
        const dataset = $("training-dataset").value;
        const sameDataset = draft["training-dataset"] === dataset &&
          (draft.analysisProfile ?? defaultProfile) === (analysisProfile ?? defaultProfile);
        if (!$("training-dataset").disabled) draft["training-dataset"] = dataset;
        if (!$("training-architecture").disabled) draft["training-architecture"] = $("training-architecture").value;
        for (const id of dependent) {
          // A disabled loading placeholder carries no selection for the draft.
          if (!$(id).disabled) draft[id] = $(id).value;
          else if (!sameDataset) delete draft[id];
        }
      }
      for (const id of runtimes) draft[id] = $(id).value;
      Object.assign(draft, {"training-name": $("training-name").value, analysisProfile,
        policyExpanded: $("training-form-settings").open, advancedExpanded: $("training-advanced-settings").open,
        importedBody, jsonBase, detachedJSON, jsonText: jsonField.value});
    }
    generation++;
    catalogReady = false;
    architectures.clear();
    loading = false;
    converting = false;
    analysisProfile = undefined;
    importedBody = null;
    showEditor(null);
    currentArchitecture = null;
    showTiming(false);
    policy.select(null);
    sizePicker.selectArchitecture(null);
    $("training-name").value = "";
    $("training-config").hidden = true;
    $("training-form-settings").open = false;
    $("training-advanced-settings").open = false;
    for (const id of ["training-parameters", ...runtimes]) {
      $(id).value = "";
      $(id).removeAttribute("aria-invalid");
    }
    datasetsById.clear();
    for (const id of selectors) $(id).replaceChildren();
    feedback();
  }
  $("training-dataset").addEventListener("change", () => {
    analysisProfile = undefined;
    showProfiles();
    return loadDataset();
  });
  $("training-profile").addEventListener("change", () => {
    analysisProfile = $("training-profile").value;
    return loadDataset();
  });
  $("training-architecture").addEventListener("change", () => {
    selectArchitecture();
    if (currentArchitecture && dependent.every(id => $(id).value)) feedback();
  });
  for (const id of dependent) $(id).addEventListener("change", () => {
    pendingPreparation = null;
    if (dependent.every(field => $(field).value) && architectures.size) feedback();
    updateSubmit();
  });
  $("training-policy").addEventListener("invalid", () => { $("training-form-settings").open = true; }, true);
  for (const id of ["training-parameters", ...runtimes])
    $(id).addEventListener("input", () => $(id).removeAttribute("aria-invalid"));
  function formJSON() {
    try { displayName($("training-name").value, "run"); }
    catch (error) { $("training-name").focus(); throw error; }
    sizePicker.validate();
    const parameters = readSettings("training-parameters") ?? "{}";
    try {
      validateModelFields(architectureFor(currentArchitecture), parameters);
    } catch (error) {
      $("training-advanced-settings").open = true;
      $("training-parameters").setAttribute("aria-invalid", "true");
      $("training-parameters").focus();
      throw error;
    }
    const policyFields = currentArchitecture ? policy.payload() : undefined;
    const originalPolicy = policyFields && importedBody?.architecture === currentArchitecture &&
      importedBody.policyKey === trainingRequestKey(policyFields) ? importedBody.policyText : undefined;
    const selections = Object.fromEntries(selectors.map(id => [selectionFields[id], $(id).value]));
    if (timing.checked) selections.measure_warm_inference = true;
    return formBody($("training-name").value, selections, analysisProfile, {
      policy: originalPolicy ?? JSON.stringify(policyFields),
      parameters,
      training_runtime: readSettings("training-runtime"),
      inference_runtime: readSettings("training-inference"),
    });
  }
  function showEditor(base, text = base ?? "", detached = false) {
    estimate?.reset();
    jsonBase = base;
    detachedJSON = detached;
    $("training-fields").hidden = Boolean(base);
    $("training-json-panel").hidden = !base;
    $("training-edit-mode").textContent = base ? "Use form" : "Edit JSON";
    jsonField.value = text;
    jsonField.removeAttribute("aria-invalid");
    jsonField.removeAttribute("aria-errormessage");
    $("training-discard-json").hidden = !base || text === base;
    updateSubmit();
  }
  function markJsonError(messageId) {
    jsonField.setAttribute("aria-invalid", "true");
    jsonField.setAttribute("aria-errormessage", messageId);
    jsonField.focus();
    if (messageId === hint.id) hint.scrollIntoView({block: "start"});
  }
  async function useForm() {
    if (!detachedJSON && jsonField.value === jsonBase) {
      showEditor(null);
      $("training-name").focus();
      return;
    }
    await applyRequest(jsonField.value, jsonBase);
  }
  async function applyRequest(text, base, fromRun = false) {
    const {request, settings, body} = parseTrainingJSON(text, base, {fromRun, resolveArchitectureId});
    checkTiming(request);
    if (/[\r\n]/.test(request.display_name ?? "")) throw new Error("Run name must be on one line.");
    const architecture = architectureFor(request.architecture_id);
    if (!architecture) throw new Error("The selected architecture is unavailable in this workspace.");
    const datasetReady = Array.from($("training-dataset").options).some(item => item.value === request.dataset_id);
    if (!datasetReady && !fromRun)
      throw new Error("Choose a development dataset available in this workspace.");
    const saved = currentArchitecture === request.architecture_id
      ? policy.snapshot() : architectureDrafts.get(request.architecture_id)?.policy;
    const imported = policyDraft(architecture, request.policy, saved);
    validateModelFields(architecture, settings.parameters);
    const stamp = generation, valid = () => generation === stamp;
    converting = true;
    updateSubmit();
    try {
      const requested = request.analysis_profile_id ?? defaultProfile;
      const options = datasetReady ? await datasetOptions(catalog, request.dataset_id, valid, requested)
        : Object.fromEntries(dependent.map(id => [id, []]));
      if (!valid()) return;
      if (!fromRun && (requested !== options.profile ||
          !options["training-labels"].length || !options["training-validation"].length))
        throw new Error("The requested interval decoder is unavailable for this dataset.");
      const selections = {dataset_id: datasetReady ? request.dataset_id : "", architecture_id: request.architecture_id};
      for (const id of dependent) {
        const key = selectionFields[id];
        selections[key] = options[id].some(([value]) => value === request[key]) ? request[key] : "";
        if (!fromRun && !selections[key]) throw new Error(key + " is unavailable for this dataset.");
      }
      const changedProfile = fromRun && options.profile && requested !== options.profile;
      const profile = fromRun && !datasetReady ? undefined :
        changedProfile ? options.profile : request.analysis_profile_id;
      const missing = Object.values(selections).some(value => !value);
      if (request.measure_warm_inference) selections.measure_warm_inference = true;
      // Preserve sparse policies and exact number literals until a field is edited.
      const fields = formBody(request.display_name, selections, profile, settings);
      const nextBody = {architecture: request.architecture_id, policyKey: trainingRequestKey(imported.policy),
        policyText: settings.policy, fields, text: missing || changedProfile ? fields : body};
      saveArchitecture();
      setDatasetOptions(options);
      for (const id of selectors) $(id).value = selections[selectionFields[id]];
      currentArchitecture = request.architecture_id;
      showTiming(request.measure_warm_inference);
      policy.select(architecture, imported.draft);
      $("training-name").value = request.display_name ?? "";
      $("training-parameters").value = settings.parameters;
      sizePicker.selectArchitecture(architecture);
      $("training-runtime").value = settings.training_runtime ?? "";
      $("training-inference").value = settings.inference_runtime ?? "";
      analysisProfile = profile;
      importedBody = nextBody;
      // An unavailable reference or closed reservation must be chosen again before submission.
      if (missing || changedProfile) {
        feedback([changedProfile && `The decoder changed from ${requested} to ${options.profile}.`,
          missing && "Choose the missing dataset, labels or benchmark to continue."].filter(Boolean).join(" "));
      }
      showEditor(null);
      if (!fromRun) $("training-name").focus();
    } catch (error) {
      if (valid()) throw error;
    } finally {
      if (valid()) { converting = false; updateSubmit(); }
    }
  }
  $("training-edit-mode").addEventListener("click", async () => {
    feedback();
    try {
      if (jsonBase) await useForm();
      else {
        const body = fieldsBody();
        showEditor(body);
        jsonField.focus();
      }
    } catch (error) {
      feedback(error.message);
      if (jsonBase) markJsonError("training-prerequisite");
    }
  });
  jsonField.addEventListener("input", () => {
    jsonField.removeAttribute("aria-invalid");
    jsonField.removeAttribute("aria-errormessage");
    $("training-discard-json").hidden = jsonField.value === jsonBase;
    feedback();
  });
  $("training-discard-json").addEventListener("click", () => {
    if (detachedJSON) {
      showEditor(jsonBase, jsonBase, true);
      feedback();
      jsonField.focus();
      return;
    }
    showEditor(null);
    feedback();
    $("training-name").focus();
  });
  function fieldsBody() {
    const fields = formJSON();
    return importedBody?.fields === fields ? importedBody.text : fields;
  }
  function payload() {
    if (!jsonBase) return fieldsBody();
    try {
      const {request, body} = readTrainingRequest(jsonField.value, jsonBase, {resolveArchitectureId});
      checkTiming(request);
      const architecture = architectureFor(request.architecture_id);
      if (architecture) validateTrainingLimits(architecture, request.policy);
      return body;
    } catch (error) {
      markJsonError("training-submit-status");
      throw error;
    }
  }
  return {
    open, close, payload: requestBody, updatePreparationLinks: preparation.updateLinks,
    selectPreparation(id) {
      pendingPreparation = null;
      preparation.select(id);
      updateSubmit();
    },
    useSavedRun(configuration) { sourceConfiguration = configuration; },
    discard() { close(false); },
    setBusy(value) { busy = value; updateSubmit(); },
  };
}
