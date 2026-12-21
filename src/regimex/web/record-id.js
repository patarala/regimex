export const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;

// A shortened UUID must still distinguish the records a reader is choosing between.
export function shortRecordId(id, ids) {
  const tail = id.slice(-8);
  if (!ids.some(other => other !== id && other.endsWith(tail))) return tail;
  const head = id.slice(0, 8);
  return ids.some(other => other !== id && other.startsWith(head)) ? id : head + "…";
}
