// Only abbreviate the identifiers the service generates. Operators can supply
// their own version names, including names with hyphens.
export function shortId(id) {
  const hex = /^(?:dataset|reference|selection|model)-([0-9a-f]{32}(?:[0-9a-f]{8})?)$/.exec(id)?.[1];
  return hex ? hex.slice(0, 8) : id;
}

// A shortened UUID must still distinguish the records a reader is choosing between.
export function shortRecordId(id, ids) {
  const tail = id.slice(-8);
  if (!ids.some(other => other !== id && other.endsWith(tail))) return tail;
  const head = id.slice(0, 8);
  return ids.some(other => other !== id && other.startsWith(head)) ? id : head + "…";
}
