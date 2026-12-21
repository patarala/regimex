export const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;

export function canonicalLocation(url) {
  const before = url.href;
  const route = /^\/(training(?:\/groups)?|connections)\/([^/]+)$/.exec(url.pathname);
  if (route && uuid.test(route[2])) url.pathname = "/" + route[1] + "/" + route[2].toLowerCase();
  const ids = url.pathname === "/" ? ["analysis", "compare"] : url.pathname === "/training/compare"
    ? ["left", "right"] : url.pathname === "/training/new" ? ["preparation"] : [];
  for (const key of ids) {
    const id = url.searchParams.get(key);
    if (id !== null && !uuid.test(id)) url.searchParams.delete(key);
    else if (id && id !== id.toLowerCase()) url.searchParams.set(key, id.toLowerCase());
  }
  if (url.pathname === "/" && !url.searchParams.has("analysis")) url.searchParams.delete("compare");
  if (url.href !== before) window.history.replaceState(window.history.state, "", url);
  return url;
}
