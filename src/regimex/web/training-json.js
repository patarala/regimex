import {requiresPolicyInteger} from "./training-policy.js";
import {displayName} from "./display-name.js";
import {canonicalArchitectureId} from "./training-architectures.js";

const identifiers = [
  "dataset_id", "architecture_id", "labels_reference_set_id",
  "validation_reference_set_id", "benchmark_selection_id",
];
const requestFields = new Set([
  ...identifiers, "policy", "parameters", "display_name", "analysis_profile_id",
  "training_runtime", "inference_runtime", "measure_warm_inference",
]);
const stringsAndNumbers = /"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?/g;

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export function readTrainingRequest(text, base, {fromRun = false, forForm = false, resolveArchitectureId} = {}) {
  let input;
  try { input = JSON.parse(text); }
  catch { throw new Error("Enter valid JSON for the run configuration or training policy."); }
  if (!isObject(input)) throw new Error("Enter a JSON object for the run configuration or training policy.");

  // The API accepts fixed-update policies that omit the default budget and optimizer.
  const standalone = !Object.keys(input).some(key => requestFields.has(key)) &&
    ["optimizer", "budget", "updates", "validation_updates"].some(key => Object.hasOwn(input, key));
  const request = standalone ? {...JSON.parse(base), policy: input} : input;
  for (const key of Object.keys(request))
    if (!requestFields.has(key)) throw new Error("Unknown run configuration field: " + key + ".");
  for (const key of identifiers)
    if (!(fromRun && key === "benchmark_selection_id" && request[key] == null) &&
        (typeof request[key] !== "string" || !request[key].length))
      throw new Error("Provide a nonempty string for " + key + ".");
  for (const key of ["parameters", "policy", "training_runtime", "inference_runtime"]) {
    if (key.endsWith("_runtime") && request[key] === undefined) continue;
    if (!isObject(request[key])) throw new Error("Provide a JSON object for " + key + ".");
  }
  if (request.analysis_profile_id !== undefined &&
      (typeof request.analysis_profile_id !== "string" || !request.analysis_profile_id.length))
    throw new Error("Provide a nonempty string for analysis_profile_id.");
  if (request.measure_warm_inference !== undefined && typeof request.measure_warm_inference !== "boolean")
    throw new Error("Use true or false for measure_warm_inference.");
  if (request.display_name != null && typeof request.display_name !== "string")
    throw new Error("Provide a string or null for display_name.");
  if (request.display_name != null && !displayName(request.display_name, "run"))
    throw new Error("Use null or omit display_name to keep the default run name.");
  const inputTokens = JSON.parse(taggedTokens(text, true));
  checkPolicyNumbers(standalone ? inputTokens : inputTokens.spolicy, forForm);
  const id = resolveArchitectureId?.(request.architecture_id) ?? request.architecture_id;
  if (!standalone && id === request.architecture_id && request.measure_warm_inference !== false)
    return {request, body: text};
  const tagged = standalone ? JSON.parse(taggedTokens(base)) : inputTokens;
  if (standalone) tagged.spolicy = inputTokens;
  // Off is the original request, including its retry identity on older services.
  if (request.measure_warm_inference === false) {
    delete request.measure_warm_inference;
    delete tagged.smeasure_warm_inference;
  }
  request.architecture_id = id;
  tagged.sarchitecture_id = "s" + id;
  return {request, body: formatTagged(tagged)};
}

function decimalValue(token) {
  const [mantissa, exponent = "0"] = token.toLowerCase().split("e");
  const [whole, fraction = ""] = mantissa.split(".");
  const digits = (whole + fraction).replace(/^(-?)0+/, "$1");
  const significant = digits.replace(/0+$/, "");
  if (!significant || significant === "-") return significant + "0";
  const power = Number(exponent) - fraction.length + digits.length - significant.length;
  return Number.isSafeInteger(power) ? significant + "e" + power : token;
}

function taggedTokens(text, rejectDuplicates = false) {
  if (rejectDuplicates) {
    // JSON.parse keeps only the last occurrence, which would silently change an edited run.
    const objects = [];
    for (const [token] of text.matchAll(/"(?:\\.|[^"\\])*"\s*:?|[{}]/g)) {
      if (token === "{") objects.push(new Set());
      else if (token === "}") objects.pop();
      else if (token.endsWith(":")) {
        const name = JSON.parse(token.slice(0, -1));
        const fields = objects.at(-1);
        if (!fields || fields.has(name)) throw new Error("Duplicate or misplaced JSON field: " + name + ".");
        fields.add(name);
      }
    }
  }
  // Keep original number literals and distinguish them from user-supplied strings.
  return text.replace(stringsAndNumbers, token =>
    token.startsWith('"') ? '"s' + token.slice(1) : '"n' + token + '"');
}

export function integerParameterKeys(text) {
  const entries = Object.entries(JSON.parse(taggedTokens(text, true)));
  return new Set(entries.filter(([, token]) => typeof token === "string" && /^n-?\d+$/.test(token))
    .map(([key]) => key.slice(1)));
}

function formatTagged(value) {
  return JSON.stringify(value, null, 2).replace(stringsAndNumbers, token =>
    token.startsWith('"n') ? token.slice(2, -1) : '"' + token.slice(2));
}

export function prettyJSON(text) {
  return formatTagged(JSON.parse(taggedTokens(text)));
}

function normalizeArchitecture(record) {
  const id = record.sarchitecture_id;
  if (typeof id === "string" && id.startsWith("s"))
    record.sarchitecture_id = "s" + canonicalArchitectureId(id.slice(1));
}

// Keep the persisted request's number literals when a stored run becomes a new draft.
function savedConfiguration(row) {
  if (row.straining.sorigin === "sexternal") {
    const configuration = row.straining.sconfiguration;
    return configuration == null ? null : formatTagged(configuration);
  }
  const fields = Object.fromEntries([...requestFields]
    .filter(key => Object.hasOwn(row.straining, "s" + key))
    .map(key => ["s" + key, row.straining["s" + key]]));
  normalizeArchitecture(fields);
  if (row.sdisplay_name) fields.sdisplay_name = row.sdisplay_name;
  return formatTagged(fields);
}

function attachConfiguration(row, tagged) {
  // The sidebar only needs metadata. Format the exact numbers if this run is opened.
  Object.defineProperty(row, "configuration", {enumerable: true, configurable: true, get() {
    const value = savedConfiguration(tagged);
    Object.defineProperty(row, "configuration", {value, enumerable: true, writable: true, configurable: true});
    return value;
  }});
}

export function readTrainingRuns(text) {
  const data = JSON.parse(text);
  const tagged = JSON.parse(taggedTokens(text));
  if (Array.isArray(data.items)) {
    data.items.forEach((row, index) => attachConfiguration(row, tagged.sitems[index]));
  } else {
    data.configuration = savedConfiguration(tagged);
  }
  return data;
}

export function renamedConfiguration(text, name) {
  const fields = JSON.parse(taggedTokens(text));
  if (name) fields.sdisplay_name = "s" + name;
  else delete fields.sdisplay_name;
  return formatTagged(fields);
}

export function differentSettings(left, right) {
  const differences = [];
  function settings(text) {
    const record = JSON.parse(taggedTokens(text));
    normalizeArchitecture(record);
    return record;
  }
  function compare(a, b, path) {
    if (isObject(a) && isObject(b)) {
      const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
      for (const key of [...keys].sort()) {
        if (!path.length && key === "sdisplay_name") continue;
        compare(a[key], b[key], [...path, key.slice(1)]);
      }
      return;
    }
    if (fingerprint(a) === fingerprint(b)) return;
    const first = a === undefined ? "—" : formatTagged(a);
    const second = b === undefined ? "—" : formatTagged(b);
    if (first !== second) differences.push([path.join("."), first, second]);
  }
  compare(settings(left), settings(right), []);
  return differences;
}

export function trainingFieldsBody(fields, settings) {
  const tagged = JSON.parse(taggedTokens(JSON.stringify(fields)));
  for (const [key, text] of Object.entries(settings))
    if (text !== undefined) tagged["s" + key] = JSON.parse(taggedTokens(text, true));
  return formatTagged(tagged);
}

export function setParameterOverrides(text, overrides) {
  // Editing a preset must preserve the numeric literals of unrelated model settings.
  const parameters = JSON.parse(taggedTokens(text.trim() || "{}", true));
  if (!isObject(parameters)) throw new Error("Model configuration must be a JSON object.");
  for (const [key, value] of Object.entries(overrides)) {
    if (value === undefined) delete parameters["s" + key];
    else parameters["s" + key] = JSON.parse(taggedTokens(JSON.stringify(value)));
  }
  return formatTagged(parameters);
}

function checkPolicyNumbers(policy, forForm) {
  for (const [key, value] of Object.entries(policy)) {
    const field = key.slice(1);
    for (const token of Array.isArray(value) ? value : [value]) {
      if (typeof token !== "string" || !token.startsWith("n")) continue;
      const literal = token.slice(1);
      if (requiresPolicyInteger(field) && !/^-?\d+$/.test(literal))
        throw new Error(`Use a JSON integer for ${field}. Write whole numbers without a decimal point or exponent.`);
      const number = Number(literal);
      if (forForm && (!Number.isFinite(number) || decimalValue(literal) !== decimalValue(String(number))))
        throw new Error("A number would change precision in the form. Use Start training from the JSON editor to keep it exact.");
    }
  }
}

export function parseTrainingJSON(text, base, options) {
  const {request, body} = readTrainingRequest(text, base, {...options, forForm: true});
  const tagged = JSON.parse(taggedTokens(body));
  const settings = Object.fromEntries(["parameters", "training_runtime", "inference_runtime", "policy"]
    .filter(key => Object.hasOwn(tagged, "s" + key))
    .map(key => [key, formatTagged(tagged["s" + key])]));
  return {request, settings, body};
}

// Keep JSON integers distinct from floating-point parameters, including signed float zero.
// Equivalent decimal spellings must still recover the original submission key.
function fingerprint(tagged) {
  return JSON.stringify(tagged, (_, value) => {
    if (typeof value === "string" && value.startsWith("n")) {
      const literal = value.slice(1);
      return /^-?\d+$/.test(literal) ? "i" + (literal === "-0" ? "0" : literal)
        : "f" + decimalValue(literal);
    }
    if (!isObject(value)) return value;
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, value[key]]));
  });
}

export function trainingRequestKey(body) {
  const text = typeof body === "string" ? body : JSON.stringify(body);
  return fingerprint(JSON.parse(taggedTokens(text)));
}
