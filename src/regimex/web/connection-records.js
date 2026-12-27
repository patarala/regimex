import {$, element} from "./ui.js";
import {syncRows} from "./list-page.js";

const eventNames = {
  "integration.created": "Connection added",
  "integration.updated": "Connection updated",
  "key.created": "Service key created",
  "key.revoked": "Service key revoked",
};

function date(value, fallback = "Never") {
  if (!value) return fallback;
  const parsed = new Date(value);
  return Number.isFinite(parsed.getTime()) ? parsed.toLocaleString() : "Unknown date";
}

export function renderKey(key, {enabled, revoked, revoke}) {
  const row = element("li", "");
  row.tabIndex = -1;
  let state = enabled ? "Active" : "Paused";
  if (revoked) state = "Revoked";
  else if (key.expires_at && Date.parse(key.expires_at) <= Date.now()) state = "Expired";
  row.append(element("strong", key.name), element("p", `${state} · ${key.scopes.join(", ")}`));
  const created = date(key.created_at, "Unknown"), expires = date(key.expires_at, "No expiry");
  row.append(element("p", `Created: ${created} · Expires: ${expires} · Last used: ${date(key.last_used_at)}`, "hint"));
  row.append(element("p", `Key ID ${key.token_id}`, "identity"));
  if (!revoked) {
    const button = element("button", "Revoke", "quiet");
    button.type = "button";
    button.dataset.revokeKey = key.token_id;
    button.setAttribute("aria-label", `Revoke ${key.name} (${key.token_id})`);
    button.addEventListener("click", () => {
      if (!window.confirm(`Revoke “${key.name}” (${key.token_id})? Requests using this key will be rejected.`)) return;
      // Keep focus on the row when the pending operation disables its button.
      if (document.activeElement === button) row.focus({preventScroll: true});
      revoke(key.token_id);
    });
    row.append(button);
  }
  return row;
}

export function renderEvent(event) {
  const row = element("li", "");
  row.append(element("strong", eventNames[event.action] || event.action));
  if (event.action.startsWith("integration."))
    row.append(element("p", `${event.display_name} · ${event.enabled ? "Active" : "Paused"}`));
  row.append(element("p", `${date(event.created_at, "Unknown date")} · ${event.actor_owner_id || "System"}`, "hint"));
  if (event.target_token_id) row.append(element("p", event.target_token_id, "identity"));
  return row;
}

export function showRecords(list, page, items) {
  const focused = document.activeElement;
  const previous = new Map(Array.from(list.children, row => [row.dataset.id, row]));
  const rows = items.map(item => {
    const row = page.render(item);
    row.dataset.id = item[page.id];
    const saved = previous.get(row.dataset.id);
    return saved?.isEqualNode(row) ? saved : row;
  });
  const key = focused && list.contains(focused) && (focused.dataset.revokeKey || focused.dataset.id);
  syncRows(list, rows);
  if (key && focused !== document.activeElement) {
    const row = rows.find(row => row.dataset.id === key);
    const action = focused.dataset.revokeKey && row?.querySelector("button:enabled");
    (action || row || $("connection-keys-title")).focus({preventScroll: true});
  }
}
