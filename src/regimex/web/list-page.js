import {InvalidResponse} from "./request-retry.js";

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

// Rows can move between requests when another run is added to the first page.
export async function collectPages(session, path, key, current, onFirstPage) {
  const size = 100;
  const url = path + (path.includes("?") ? "&" : "?") + "limit=" + size + "&offset=";
  const rows = new Map();
  for (let offset = 0; current(); offset += size) {
    const page = await session.json(url + offset);
    if (!current()) return [];
    if (!validPage(page, size, offset, key))
      throw new InvalidResponse("The service returned an incomplete page.");
    if (!offset) onFirstPage?.(page);
    const previousSize = rows.size;
    for (const row of page.items) {
      if (!rows.has(row[key])) rows.set(row[key], row);
    }
    if (page.items.length < size) break;
    if (rows.size === previousSize)
      throw new InvalidResponse("The service repeated a page.");
  }
  return Array.from(rows.values());
}

// Keep the layout steady during a filter change. The old links should no
// longer be discoverable or actionable while the next page is loading.
export function markStale(list, stale) {
  list.inert = stale;
  if (stale) list.setAttribute("aria-hidden", "true");
  else list.removeAttribute("aria-hidden");
}

// A detached link loses a click in progress, even if an identical link takes
// its place. Keep retained rows in the document as neighbours come and go.
export function syncRows(list, rows) {
  if (rows.length === list.children.length && rows.every((row, i) => row === list.children[i])) return;
  const keep = new Set(rows);
  const focused = document.activeElement;
  for (const child of [...list.children]) {
    if (!keep.has(child)) list.removeChild(child);
  }
  rows.forEach((row, index) => {
    const current = list.children[index];
    if (row === current) return;
    if (!current) list.append(row);
    else if (list.moveBefore && row.parentElement === list) list.moveBefore(row, current);
    else list.insertBefore(row, current);
  });
  if (focused && focused !== document.activeElement && list.contains(focused))
    focused.focus({preventScroll: true});
}
