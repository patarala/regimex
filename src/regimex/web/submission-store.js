// Save the request before sending it. A response can be lost after the service commits.
export function createSubmissionStore(namespace, valid) {
  const memory = new Map(), volatile = new Set();
  function entries(owner) {
    if (memory.has(owner)) return memory.get(owner);
    let records = [];
    try {
      const value = JSON.parse(window.sessionStorage.getItem(namespace + owner) || "[]");
      if (Array.isArray(value)) records = value.filter(valid);
    } catch { /* Tab storage can be disabled or contain an unreadable entry. */ }
    memory.set(owner, records);
    return records;
  }
  function save(owner, records) {
    memory.set(owner, records);
    try {
      if (records.length) window.sessionStorage.setItem(namespace + owner, JSON.stringify(records));
      else window.sessionStorage.removeItem(namespace + owner);
      volatile.delete(owner);
    } catch { volatile.add(owner); }
  }
  function add(owner, record) {
    save(owner, [...entries(owner), record]);
  }
  function confirm(owner, key) {
    save(owner, entries(owner).filter(item => item.key !== key));
  }
  return {entries, add, confirm, persistsOnReload: owner => !volatile.has(owner)};
}
