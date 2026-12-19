import {addFieldHelp, option} from "./ui.js";

// Only abbreviate the identifiers the service generates. Operators can supply
// their own version names, including names with hyphens.
export function shortId(id) {
  const hex = /^(?:dataset|reference|selection|model)-([0-9a-f]{32}(?:[0-9a-f]{8})?)$/.exec(id)?.[1];
  return hex ? hex.slice(0, 8) : id;
}

// A closed native select can clip the end of a label. Put any distinguishing
// text first and keep the original ID available through the field's help.
export function choiceOptions(items) {
  const starts = new Map(), ends = new Map();
  for (const [value, label] of items) {
    const start = label.slice(0, 8), end = value.slice(-8);
    starts.set(start, (starts.get(start) ?? 0) + 1);
    ends.set(end, (ends.get(end) ?? 0) + 1);
  }
  return items.map(([value, label, details], index) => {
    if (starts.get(label.slice(0, 8)) > 1) {
      const end = value.slice(-8);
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
