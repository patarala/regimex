import {trainingRequestKey} from "./training-json.js";

// Only unconfirmed POSTs belong here. The exact JSON preserves digest-bound numbers on replay.
export function createTrainingSubmissions() {
  const memory = new Map(), volatile = new Set();
  function validBody(body) {
    try { return typeof JSON.parse(body)?.architecture_id === "string"; }
    catch { return false; }
  }
  function storeKey(owner) { return "regimex.training-submissions.v1." + owner; }
  function entries(owner) {
    if (memory.has(owner)) return memory.get(owner);
    let records = [];
    try {
      const value = JSON.parse(window.sessionStorage.getItem(storeKey(owner)) || "[]");
      if (Array.isArray(value)) records = value.filter(item =>
        typeof item?.key === "string" && typeof item?.body === "string" && validBody(item.body));
    } catch { /* Storage can be disabled by browser settings. */ }
    memory.set(owner, records);
    return records;
  }
  function save(owner, records) {
    memory.set(owner, records);
    try {
      if (records.length) window.sessionStorage.setItem(storeKey(owner), JSON.stringify(records));
      else window.sessionStorage.removeItem(storeKey(owner));
      volatile.delete(owner);
    } catch { volatile.add(owner); }
  }
  function begin(owner, body, previousKey, inFlight) {
    const records = entries(owner), fingerprint = trainingRequestKey(body);
    const saved = records.find(item => previousKey ? item.key === previousKey :
      !inFlight.has(item.key) && trainingRequestKey(item.body) === fingerprint);
    if (saved) return saved;
    const record = {key: previousKey || crypto.randomUUID(), body};
    save(owner, [...records, record]);
    return record;
  }
  function confirm(owner, key) {
    save(owner, entries(owner).filter(item => item.key !== key));
  }
  return {entries, begin, confirm, persistsOnReload: owner => !volatile.has(owner)};
}
