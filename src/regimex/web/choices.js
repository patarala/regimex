import {addFieldHelp, option} from "./ui.js";

// Only abbreviate the identifiers the service generates. Operators can supply
// their own version names, including names with hyphens.
export function shortId(id) {
  const hex = /^(?:dataset|reference|selection|model)-([0-9a-f]{32}(?:[0-9a-f]{8})?)$/.exec(id)?.[1];
  return hex ? hex.slice(0, 8) : id;
}

export function modelLabel(id, versions) {
  if (typeof id !== "string" || !id) return "Model unavailable";
  const key = shortId(id);
  if (!id.startsWith("model-") || id === key) return id;
  const label = "Model " + key;
  return versions.some(peer => peer !== id && (peer === label || shortId(peer) === key)) ? id : label;
}

let segmenter;

function characters(text) {
  if (/^[\x20-\xff]*$/.test(text) || !Intl.Segmenter) return Array.from(text);
  segmenter ??= new Intl.Segmenter();
  return Array.from(segmenter.segment(text), item => item.segment);
}

// A closed native select can clip the end of a label. Compare visible characters
// without changing the exact identifiers submitted to the service.
export function choiceOptions(items) {
  const starts = new Map(), ends = new Map();
  const keys = items.map(([value, label]) => {
    const start = characters(label.normalize()).slice(0, 8).join("");
    const end = characters(value.normalize()).slice(-8).join("");
    starts.set(start, (starts.get(start) ?? 0) + 1);
    ends.set(end, (ends.get(end) ?? 0) + 1);
    return {start, end};
  });
  return items.map(([value, label, details], index) => {
    const {start, end} = keys[index];
    if (starts.get(start) > 1) {
      label = (ends.get(end) === 1 ? "#" + end : index + 1) + " · " + label;
    }
    const item = option(value, label);
    item.title = details ?? value;
    return item;
  });
}

export function installFieldHelp(container) {
  for (const label of container.querySelectorAll("label[data-help]")) {
    addFieldHelp(label, label.control, label.dataset.help);
    delete label.dataset.help;
  }
}
