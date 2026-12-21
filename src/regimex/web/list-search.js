import {$} from "./ui.js";

export function matchCount(count) {
  return count === 1 ? "1 match" : count + " matches";
}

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

// Typing waits for a pause. Enter, Escape and the browser's clear button
// take effect immediately, including when a previous search is pending.
export function bindSearch({form, input, edit, submit}) {
  let timer;

  function cancel() {
    if (timer !== undefined) clearTimeout(timer);
    timer = undefined;
  }

  function apply(event) {
    event?.preventDefault();
    cancel();
    edit();
    if (input.reportValidity()) return submit(input.value.trim());
  }

  function schedule(event) {
    cancel();
    edit();
    if (event.isComposing) return;
    if (!input.value.trim()) apply();
    else timer = setTimeout(apply, 300);
  }

  function restore(value) {
    cancel();
    input.value = value;
    edit();
  }

  function clearSearch() {
    restore("");
    input.focus();
    return apply();
  }

  input.addEventListener("compositionstart", cancel);
  input.addEventListener("input", schedule);
  input.addEventListener("compositionend", schedule);
  input.addEventListener("keydown", event => {
    if (event.key === "Escape" && input.value && !event.isComposing) {
      event.preventDefault();
      clearSearch();
    }
  });
  form.addEventListener("submit", apply);
  return {apply, clear: clearSearch, restore};
}

// Keep names and account identifiers out of shareable workspace URLs.
export function createListSearch(prefix, changed) {
  const input = $(prefix + "-search");
  // Tabs opened before the update can load this section without a search form.
  if (!input) return {query: "", parameter: "", failed() {}, showPage() {}, reset() {}};
  const clear = $(prefix + "-search-clear");
  const summary = $(prefix + "-matches");
  let query = "", failed = false;
  const search = bindSearch({
    form: $(prefix + "-search-form"), input,
    edit() { clear.hidden = !input.value; },
    submit(value) {
      if (value === query && !failed) return;
      failed = false;
      query = value;
      summary.textContent = "";
      return changed();
    },
  });
  clear.addEventListener("click", search.clear);

  return {
    get query() { return query; },
    get parameter() { return query ? "&q=" + encodeURIComponent(query) : ""; },
    failed() { failed = true; },
    showPage(offset, count, more) {
      failed = false;
      summary.textContent = query && count
        ? (more || offset ? `Matches ${offset + 1}–${offset + count}` : matchCount(count))
        : "";
    },
    reset({keepQuery = false, keepList = false} = {}) {
      if (!keepQuery) query = "";
      search.restore(query);
      if (!keepList) {
        summary.textContent = "";
        failed = false;
      }
    },
  };
}
