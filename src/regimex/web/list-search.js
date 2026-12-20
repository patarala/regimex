import {$} from "./ui.js";

export function validPage(page, limit, offset, id) {
  const rows = page?.items;
  if (!Array.isArray(rows) || rows.length > limit ||
      (page.limit != null && page.limit !== limit) ||
      (page.offset != null && page.offset !== offset)) return false;
  const seen = new Set();
  for (const row of rows) {
    const key = row?.[id];
    if (typeof key !== "string" || !key || seen.has(key)) return false;
    seen.add(key);
  }
  return true;
}

// Keep the layout steady during a filter change. The old links should no
// longer be discoverable or actionable while the next page is loading.
export function markStale(list, stale) {
  list.inert = stale;
  if (stale) list.setAttribute("aria-hidden", "true");
  else list.removeAttribute("aria-hidden");
}

// Keep names and account identifiers out of shareable workspace URLs.
export function createListSearch(prefix, changed) {
  const form = $(prefix + "-search-form");
  const input = $(prefix + "-search");
  const clear = $(prefix + "-search-clear");
  const summary = $(prefix + "-matches");
  let query = "", timer, failed = false;

  function cancel() {
    if (timer !== undefined) clearTimeout(timer);
    timer = undefined;
  }

  function apply() {
    cancel();
    if (!input.reportValidity()) return;
    const value = input.value.trim();
    if (value === query && !failed) return;
    failed = false;
    query = value;
    summary.textContent = "";
    changed();
  }

  function schedule(event) {
    cancel();
    clear.hidden = !input.value;
    if (event.isComposing) return;
    if (!input.value.trim()) apply();
    else timer = setTimeout(apply, 300);
  }

  function clearSearch() {
    input.value = "";
    input.focus();
    clear.hidden = true;
    apply();
  }

  input.addEventListener("input", schedule);
  input.addEventListener("compositionend", schedule);
  input.addEventListener("keydown", event => {
    if (event.key === "Escape" && input.value && !event.isComposing) {
      event.preventDefault();
      clearSearch();
    }
  });
  clear.addEventListener("click", clearSearch);
  form.addEventListener("submit", event => {
    event.preventDefault();
    apply();
  });

  return {
    get query() { return query; },
    get parameter() { return query ? "&q=" + encodeURIComponent(query) : ""; },
    failed() { failed = true; },
    showPage(offset, count, more) {
      failed = false;
      summary.textContent = query && count
        ? (more || offset ? `Matches ${offset + 1}–${offset + count}` : count === 1 ? "1 match" : count + " matches")
        : "";
    },
    reset({keepQuery = false, keepList = false} = {}) {
      cancel();
      if (!keepQuery) query = "";
      input.value = query;
      clear.hidden = !query;
      if (!keepList) {
        summary.textContent = "";
        failed = false;
      }
    },
  };
}
