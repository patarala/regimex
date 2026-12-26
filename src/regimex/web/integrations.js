import {$, element, isPlainLinkClick} from "./ui.js";
import {setText} from "./elements.js";
import {displayName} from "./display-name.js";
import {setNameSaving} from "./name-editor.js";
import {clearStorage, renderStorage, storageError} from "./storage.js";
import {createListSearch} from "./list-search.js";
import {markStale, syncRows, validPage} from "./list-page.js";

const ROOT = "/api/v1/admin/integrations";
const PAGE_SIZE = 20;
const scopes = ["read", "upload", "analyze", "delete"];
const eventNames = {
  "integration.created": "Connection added",
  "integration.updated": "Connection updated",
  "key.created": "Service key created",
  "key.revoked": "Service key revoked",
};

function showConnectionState(node, enabled) {
  const state = enabled ? "active" : "paused";
  if (node.dataset.state !== state) node.dataset.state = state;
  setText(node, enabled ? "Active" : "Paused");
}

function accessName(input, kind) {
  const name = displayName(input.value, kind);
  if (!name) throw new Error("Enter a " + kind + " name.");
  return name;
}

function date(value, fallback = "Never") {
  if (!value) return fallback;
  const parsed = new Date(value);
  return Number.isFinite(parsed.getTime()) ? parsed.toLocaleString() : "Unknown date";
}

export function createIntegrations({session, navigate}) {
  let opened = false;
  let selectedId = null;
  let selection = null;
  let generation = 0;
  let storageRequest = 0;
  let mutation = 0;
  let busy = false;
  let detailLoading = false;
  let returnRead = null;
  let returnError = false;
  let issuedKeyId = null;
  let connectionList = new Map();
  const rename = $("connection-rename"), nameForm = $("connection-edit"), nameInput = $("connection-name");
  const search = createListSearch("connections", () => {
    pages.connections.offset = 0;
    pages.connections.hasMore = false;
    void loadPage("connections");
  });
  const pages = {
    connections: {
      prefix: "connections", list: "connection-list", label: "connections", empty: "No connections yet.",
      url: () => ROOT, id: "integration_id",
    },
    keys: {
      prefix: "connection-keys", list: "connection-keys", label: "service keys", empty: "No service keys.",
      url: () => `${ROOT}/${selection.integration_id}/keys`, render: renderKey, id: "token_id",
    },
    events: {
      prefix: "connection-events", list: "connection-events", label: "access changes", empty: "No access changes.",
      url: () => `${ROOT}/${selection.integration_id}/events`, render: renderEvent, id: "event_id",
    },
  };
  for (const page of Object.values(pages)) page.offset = 0;

  function message(text = "", error = false) {
    returnError = false;
    $("connection-notice").textContent = text;
    $("connection-notice").hidden = !text;
    $("connection-notice").classList.toggle("error", error);
  }

  function editStatus(text = "") {
    $("connection-edit-status").textContent = text;
    $("connection-edit-status").hidden = !text;
    $("connection-use-saved-name").hidden = !text || nameInput.value === selection?.display_name;
  }

  function clearSecret() {
    issuedKeyId = null;
    $("connection-secret-value").value = "";
    $("connection-secret-value").type = "password";
    $("connection-secret-reveal").textContent = "Show key";
    $("connection-secret-label").textContent = "New service key";
    $("connection-issued-id").textContent = "";
    $("connection-copy-status").textContent = "";
    $("connection-secret").hidden = true;
  }

  function mark() {
    return {epoch: session.epoch, generation};
  }

  function current(stamp) {
    return opened && session.value?.principal.role === "admin"
      && stamp.epoch === session.epoch && stamp.generation === generation;
  }

  function controls() {
    const locked = busy || detailLoading;
    if (rename) rename.disabled = locked || !selection || !nameForm.hidden;
    setNameSaving(nameForm, nameForm.querySelectorAll("input, button"), locked);
    for (const form of ["connection-create", "connection-key-create"]) {
      for (const input of $(form).querySelectorAll("input, button")) input.disabled = busy || detailLoading;
    }
    $("connection-refresh").disabled = $("connection-toggle").disabled = busy || detailLoading || !selection;
    for (const page of Object.values(pages)) {
      $(`${page.prefix}-pages`).hidden = page.offset === 0 && !page.hasMore;
      $(`${page.prefix}-previous`).disabled = busy || page.loading || page.offset === 0;
      $(`${page.prefix}-next`).disabled = busy || page.loading || !page.hasMore;
    }
    for (const button of $("connection-keys").querySelectorAll("button")) button.disabled = busy || detailLoading;
  }

  function reset({keepList = false, keepQuery = false} = {}) {
    opened = false;
    search.reset({keepQuery, keepList});
    connectionList.get(selectedId)?.link.removeAttribute("aria-current");
    selectedId = null;
    selection = null;
    generation++;
    mutation++;
    returnRead = null;
    busy = detailLoading = false;
    clearSecret();
    clearStorage("connection-storage");
    message();
    closeNameEditor();
    $("connections").hidden = true;
    $("connection-detail").hidden = true;
    for (const id of ["connection-create-details", "connection-key-details", "connection-setup"]) $(id).open = false;
    for (const id of ["connection-owner", "connection-source", "connection-id", "connection-verify-url",
      "connection-title", "connection-state"]) $(id).textContent = "";
    for (const id of ["connection-new-name", "connection-new-owner",
      "connection-new-source", "connection-key-name"]) $(id).value = "";
    $("connection-key-days").value = "30";
    for (const scope of scopes) $(`connection-scope-${scope}`).checked = scope !== "delete";
    for (const page of Object.values(pages)) {
      if (page === pages.connections && keepList) continue;
      page.offset = 0;
      page.hasMore = page.loading = page.loaded = false;
      page.request?.abort();
      $(page.list).replaceChildren();
      markStale($(page.list), false);
      page.query = "";
      $(page.list).setAttribute("aria-busy", "false");
      $(`${page.prefix}-status`).hidden = true;
      $(`${page.prefix}-range`).textContent = "";
    }
    if (!keepList) connectionList.clear();
    // Back can reuse the list while the abandoned detail request still holds the form lock.
    controls();
  }

  function renderSelection(next, {nameSaved = false} = {}) {
    const listed = connectionList.get(next.integration_id);
    if (listed && listed.record.revision > next.revision) next = listed.record;
    if (selection?.revision > next.revision) next = selection;
    const hasDraft = selection && nameInput.value !== selection.display_name;
    const renamed = selection && selection.display_name !== next.display_name;
    selection = next;
    listed?.update(next);
    $("connection-detail").hidden = false;
    setText($("connection-title"), selection.display_name);
    document.title = selection.display_name + " · Connections · Regimex";
    if (!hasDraft || nameSaved) nameInput.value = selection.display_name;
    if (nameInput.value === selection.display_name) editStatus();
    else if (renamed)
      editStatus(`The saved name is now “${selection.display_name}”. Review your entry before saving.`);
    showConnectionState($("connection-state"), selection.enabled);
    $("connection-owner").textContent = selection.owner_id;
    $("connection-source").textContent = selection.source_namespace;
    $("connection-id").textContent = selection.integration_id;
    $("connection-verify-url").replaceChildren(location.origin, document.createElement("wbr"), "/api/v1/connection");
    const action = selection.enabled ? "Pause" : "Resume";
    setText($("connection-toggle"), action);
    $("connection-toggle").setAttribute("aria-label", action + " connection");
    $("connection-key-details").hidden = !selection.enabled;
    $("connection-paused").hidden = selection.enabled;
  }

  async function loadPage(name, offset = pages[name].offset, fallback = Math.max(0, offset - PAGE_SIZE)) {
    const stamp = mark();
    if (!current(stamp)) return;
    const page = pages[name];
    page.request?.abort();
    const request = new AbortController();
    page.request = request;
    const active = () => current(stamp) && !request.signal.aborted;
    const status = $(`${page.prefix}-status`), list = $(page.list);
    const filter = name === "connections" ? search.query : "";
    page.loading = true;
    markStale(list, filter !== (page.query || ""));
    list.setAttribute("aria-busy", "true");
    status.classList.toggle("error", false);
    status.textContent = `Loading ${page.label}…`;
    status.hidden = page.loaded && page.offset === offset && list.childElementCount > 0 && !list.inert;
    controls();
    try {
      const suffix = name === "connections" ? search.parameter : "";
      const url = `${page.url()}?limit=${PAGE_SIZE + 1}&offset=${offset}${suffix}`;
      const data = await session.json(url, {signal: request.signal});
      if (!active()) return;
      if (!validPage(data, PAGE_SIZE + 1, offset, page.id))
        throw new Error("The service returned an inconsistent page. Refresh to try again.");
      if (!data.items.length && offset) return loadPage(name, fallback, 0);
      if (name !== "connections" && data.items.some(item => item.integration_id !== selectedId))
        throw new Error("The service returned records for a different connection. Refresh to try again.");
      const items = data.items.slice(0, PAGE_SIZE);
      if (name === "keys" && items.some(key => key.token_id === issuedKeyId && key.revoked_at)) clearSecret();
      const focusedKey = name === "keys" && document.activeElement?.dataset?.revokeKey;
      if (name === "connections") {
        renderConnections(list, items);
        search.showPage(offset, items.length, data.items.length > PAGE_SIZE);
      } else {
        const previous = new Map(Array.from(list.children, row => [row.dataset.id, row]));
        syncRows(list, items.map(item => {
          const row = page.render(item);
          row.dataset.id = item[page.id];
          const saved = previous.get(row.dataset.id);
          return saved?.isEqualNode(row) ? saved : row;
        }));
      }
      markStale(list, false);
      page.query = filter;
      if (focusedKey) {
        const replacement = [...list.querySelectorAll("button")]
          .find(button => button.dataset.revokeKey === focusedKey);
        (replacement || $("connection-refresh")).focus({preventScroll: true});
      }
      page.loaded = true;
      page.offset = offset;
      page.hasMore = data.items.length > PAGE_SIZE;
      $(`${page.prefix}-range`).textContent = items.length ? `${offset + 1}–${offset + items.length}` : "";
      status.textContent = offset ? `No ${page.label} on this page.`
        : filter ? "No matching connections." : page.empty;
      status.hidden = items.length !== 0;
    } catch (error) {
      if (!active()) return;
      page.loaded = false;
      if (name === "connections") search.failed();
      const stale = list.inert && list.childElementCount ? "Showing previous results. " : "";
      status.textContent = stale + `Could not load ${page.label}. ${error.message}`;
      status.classList.toggle("error", true);
      status.hidden = false;
    } finally {
      if (active()) {
        page.request = null;
        page.loading = false;
        list.setAttribute("aria-busy", "false");
        controls();
      }
    }
  }

  function renderConnections(list, items) {
    const previousFocus = [...connectionList.values()].find(row => row.link === document.activeElement);
    const next = new Map();
    for (let item of items) {
      const id = item.integration_id;
      const row = connectionList.get(id) ?? createConnection(id);
      if (id === selectedId && selection) {
        if (item.revision > selection.revision) {
          const stateChanged = item.enabled !== selection.enabled;
          renderSelection(item);
          if (stateChanged) void loadPage("keys");
        }
        if (selection.revision > item.revision) item = selection;
      }
      row.update(item);
      next.set(id, row);
    }
    connectionList = next;
    syncRows(list, Array.from(next.values(), row => row.node));
    if (previousFocus && !next.has(previousFocus.record.integration_id)) $("connections-refresh").focus();
  }

  function createConnection(id) {
    const node = element("li");
    const link = element("a", "", "button quiet");
    link.href = "/connections/" + encodeURIComponent(id);
    link.setAttribute("data-workspace-link", "");
    link.addEventListener("click", event => {
      if (id !== selectedId || !isPlainLinkClick(event)) return;
      event.preventDefault();
      if (selection) return $("connection-title").focus();
      // The URL already matches this row after a failed read, so navigation alone cannot retry.
      $("connections-title").focus();
      if (!busy) void loadDetails(selectedId, true);
    });
    if (id === selectedId) link.setAttribute("aria-current", "page");
    const name = element("strong");
    const state = element("span", "", "job-state");
    const source = element("small");
    link.append(name, state, source);
    node.append(link);
    const row = {node, link, update, record: null};

    function update(record) {
      row.record = record;
      setText(name, record.display_name);
      showConnectionState(state, record.enabled);
      setText(source, record.owner_id + " / " + record.source_namespace);
    }

    return row;
  }

  function renderKey(key) {
    const row = element("li", "");
    let state = selection.enabled ? "Active" : "Paused";
    if (key.revoked_at) state = "Revoked";
    else if (key.expires_at && Date.parse(key.expires_at) <= Date.now()) state = "Expired";
    row.append(element("strong", key.name), element("p", `${state} · ${key.scopes.join(", ")}`));
    row.append(element("p", `Created: ${date(key.created_at, "Unknown")} · Expires: ${date(key.expires_at, "No expiry")} · Last used: ${date(key.last_used_at)}`, "hint"));
    row.append(element("p", `Key ID ${key.token_id}`, "identity"));
    if (!key.revoked_at) {
      const button = element("button", "Revoke", "quiet");
      button.type = "button";
      button.dataset.revokeKey = key.token_id;
      button.setAttribute("aria-label", `Revoke ${key.name} (${key.token_id})`);
      button.addEventListener("click", () => {
        if (!window.confirm(`Revoke “${key.name}” (${key.token_id})? Requests using this key will be rejected.`)) return;
        void write(async (stamp) => {
          const id = selection.integration_id;
          await session.request(`${ROOT}/${id}/keys/${key.token_id}/revoke`, {method: "POST"});
          if (!current(stamp)) return;
          if (issuedKeyId === key.token_id) clearSecret();
          await Promise.all([loadPage("keys"), loadPage("events", 0)]);
          if (current(stamp)) message("Service key revoked.");
        });
      });
      row.append(button);
    }
    return row;
  }

  function renderEvent(event) {
    const row = element("li", "");
    row.append(element("strong", eventNames[event.action] || event.action));
    if (event.action.startsWith("integration."))
      row.append(element("p", `${event.display_name} · ${event.enabled ? "Active" : "Paused"}`));
    row.append(element("p", `${date(event.created_at, "Unknown date")} · ${event.actor_owner_id || "System"}`, "hint"));
    if (event.target_token_id) row.append(element("p", event.target_token_id, "identity"));
    return row;
  }

  async function loadDetails(id, focus) {
    if (detailLoading) return;
    returnRead = null;
    const stamp = mark();
    detailLoading = true;
    controls();
    message("Loading connection…");
    try {
      if (!await readSelection(id, () => current(stamp))) return;
      message();
      if (focus && document.activeElement === $("connections-title")) $("connection-title").focus();
    } catch (error) {
      if (current(stamp)) detailError(error);
      return;
    } finally {
      if (current(stamp)) {
        detailLoading = false;
        controls();
      }
    }
    await Promise.all([loadPage("keys"), loadPage("events"), loadStorage()]);
  }

  function detailError(error) {
    if (error.status === 403 || error.status === 404) {
      selection = null;
      closeNameEditor();
      storageRequest++;
      for (const page of [pages.keys, pages.events]) {
        page.request?.abort();
        page.loaded = page.loading = false;
        $(page.list).replaceChildren();
      }
      clearSecret();
      clearStorage("connection-storage");
      $("connection-detail").hidden = true;
      document.title = "Connections · Regimex";
      $("connections-title").focus();
    }
    message(`Could not load this connection. ${error.message} Use Refresh to try again.`, true);
    controls();
  }

  async function readSelection(id, active) {
    const saved = await session.json(`${ROOT}/${encodeURIComponent(id)}`);
    if (!active()) return false;
    if (saved.integration_id !== id)
      throw new Error("The service returned a different connection. Refresh to try again.");
    renderSelection(saved);
    return true;
  }

  async function loadStorage() {
    const stamp = mark();
    const id = selection.integration_id;
    const request = ++storageRequest;
    try {
      const usage = await session.json(`${ROOT}/${id}/storage`);
      if (current(stamp) && request === storageRequest) renderStorage("connection-storage", usage);
    } catch {
      if (current(stamp) && request === storageRequest) storageError("connection-storage");
    }
  }

  async function write(action) {
    if (busy || detailLoading || !opened || session.value?.principal.role !== "admin") return;
    const task = ++mutation;
    const stamp = mark();
    busy = true;
    message();
    controls();
    try {
      return await action(stamp);
    } catch (error) {
      if (current(stamp)) message(error.message, true);
    } finally {
      if (task === mutation) {
        busy = false;
        if (opened) controls();
      }
    }
  }

  async function show(id = null) {
    if (session.value?.principal.role !== "admin") return;
    const returningTo = id ? null : selectedId;
    const keepList = opened && pages.connections.loaded && !pages.connections.loading && !busy;
    const offset = pages.connections.offset;
    reset({keepList, keepQuery: true});
    pages.connections.offset = offset;
    opened = true;
    selectedId = id;
    connectionList.get(id)?.link.setAttribute("aria-current", "page");
    $("connections").hidden = false;
    const heading = $("connections-title"), previousLink = connectionList.get(returningTo)?.link;
    (previousLink || heading).focus();
    const stamp = mark();
    await Promise.all([!keepList && loadPage("connections"), id && loadDetails(id, true)]);
    if (returningTo && !previousLink && current(stamp) && document.activeElement === heading)
      connectionList.get(returningTo)?.link.focus();
  }

  async function refreshAfterReturn() {
    if (!opened || busy || detailLoading || returnRead) return;
    if (!selectedId) {
      if (!pages.connections.loading) await loadPage("connections");
      return;
    }
    if (!selection) return loadDetails(selectedId, false);

    const stamp = mark(), edit = mutation;
    returnRead = stamp;
    const active = () => current(stamp) && returnRead === stamp && mutation === edit;
    try {
      if (!await readSelection(selectedId, active)) return;
      if (returnError) message();
      await Promise.all([!pages.connections.loading && loadPage("connections"), !pages.keys.loading && loadPage("keys"),
        !pages.events.loading && loadPage("events"), loadStorage()]);
    } catch (error) {
      if (active()) {
        if (error.status === 403 || error.status === 404) detailError(error);
        else message(`Could not refresh this connection. ${error.message}`, true);
        returnError = true;
      }
    } finally {
      if (returnRead === stamp) returnRead = null;
    }
  }

  $("connections-refresh").addEventListener("click", () => {
    clearSecret();
    void loadPage("connections");
    if (selectedId && !selection) void loadDetails(selectedId, false);
  });
  $("connection-refresh").addEventListener("click", () => {
    if (!selection || busy || detailLoading) return;
    storageRequest++;
    clearSecret();
    clearStorage("connection-storage");
    message();
    void Promise.all([loadPage("connections"), loadDetails(selection.integration_id, false)]);
  });

  $("connection-create").addEventListener("submit", (event) => {
    event.preventDefault();
    void write(async (stamp) => {
      let result;
      const body = {
        display_name: accessName($("connection-new-name"), "connection"),
        owner_id: $("connection-new-owner").value.trim(),
        source_namespace: $("connection-new-source").value.trim(),
      };
      try {
        result = await session.json(ROOT, {method: "POST", body});
        if (!result?.integration_id || Object.entries(body).some(([field, value]) => result[field] !== value))
          throw new Error("The new connection was not confirmed.");
      } catch (error) {
        if (error.status && error.status < 500 && error.status !== 408) throw error;
        if (!current(stamp)) return;
        message("Connection creation could not be confirmed. Check the latest connections before submitting again.", true);
        await loadPage("connections", 0);
        return;
      }
      if (!current(stamp)) return;
      $("connection-create-details").open = false;
      for (const id of ["connection-new-name", "connection-new-owner", "connection-new-source"])
        $(id).value = "";
      pages.connections.offset = 0;
      search.reset();
      navigate("/connections/" + encodeURIComponent(result.integration_id));
    });
  });

  async function update(fields, stamp) {
    const id = selection.integration_id;
    const revision = selection.revision;
    let result;
    try {
      result = await session.json(`${ROOT}/${id}`, {
        method: "PATCH", body: {expected_revision: revision, ...fields},
      });
    } catch (error) {
      if (!current(stamp) || error.status !== 409) throw error;
      clearSecret();
      try {
        if (!await readSelection(id, () => current(stamp))) return;
      } catch (readError) {
        if (current(stamp)) {
          editStatus();
          message(`The connection changed. Refresh the connection to see the saved settings. ${readError.message}`, true);
        }
        return;
      }
      const saved = `The connection changed. “${selection.display_name}” is ${selection.enabled ? "active" : "paused"}.`;
      let action = "";
      if (fields.display_name !== undefined && fields.display_name !== selection.display_name)
        action = " Review your entry and choose Save name to apply it.";
      else if (fields.enabled !== undefined && fields.enabled !== selection.enabled)
        action = ` Choose ${fields.enabled ? "Resume" : "Pause"} again to confirm.`;
      editStatus(saved + action);
      void Promise.all([loadPage("connections"), loadPage("keys"), loadPage("events", 0)]);
      return fields.display_name === selection.display_name;
    }
    if (!current(stamp)) return;
    if (result.integration_id !== id || ![revision, revision + 1].includes(result.revision) ||
        Object.entries(fields).some(([field, value]) => result[field] !== value))
      throw new Error("The service did not confirm these settings. Refresh the connection to check them.");
    if (fields.enabled === false) clearSecret();
    editStatus();
    renderSelection(result, {nameSaved: fields.display_name !== undefined});
    await Promise.all([loadPage("connections"), fields.enabled !== undefined && loadPage("keys"), loadPage("events", 0)]);
    return true;
  }

  function closeNameEditor(focus = false) {
    nameInput.value = selection?.display_name ?? "";
    editStatus();
    // In a tab opened on 0.12 the editor is always visible.
    if (!rename) return;
    nameForm.hidden = true;
    rename.disabled = busy || detailLoading || !selection;
    if (focus) rename.focus();
  }

  rename?.addEventListener("click", () => {
    if (!selection || busy || detailLoading) return;
    nameInput.value = selection.display_name;
    nameForm.hidden = false;
    rename.disabled = true;
    nameInput.focus();
    nameInput.select();
  });
  $("connection-cancel-name")?.addEventListener("click", () => closeNameEditor(true));
  nameForm.addEventListener("keydown", event => {
    if (event.key !== "Escape" || event.isComposing || busy || detailLoading) return;
    event.preventDefault();
    closeNameEditor(true);
  });
  nameForm.addEventListener("submit", async event => {
    event.preventDefault();
    if (!selection || nameForm.hidden || busy || detailLoading) return;
    const editing = mark();
    const saved = await write(stamp => update({display_name: accessName(nameInput, "connection")}, stamp));
    if (!current(editing)) return;
    const focused = document.activeElement === nameForm;
    if (saved) closeNameEditor(focused);
    else if (focused) nameInput.focus();
  });
  $("connection-use-saved-name").addEventListener("click", () => {
    if (!selection || busy || detailLoading) return;
    nameInput.value = selection.display_name;
    editStatus();
    nameInput.focus();
  });
  $("connection-toggle").addEventListener("click", () => {
    if (!selection) return;
    if (selection.enabled && !window.confirm(`Pause “${selection.display_name}”? All its keys will stop accepting new requests.`)) return;
    void write((stamp) => update({enabled: !selection.enabled}, stamp));
  });

  $("connection-key-create").addEventListener("submit", (event) => {
    event.preventDefault();
    if (!selection?.enabled) return;
    const selectedScopes = scopes.filter((scope) => $(`connection-scope-${scope}`).checked);
    if (!selectedScopes.length) {
      message("Choose at least one permission.", true);
      return;
    }
    void write(async (stamp) => {
      const name = accessName($("connection-key-name"), "key");
      clearSecret();
      let issued;
      const id = selection.integration_id;
      try {
        issued = await session.json(`${ROOT}/${id}/keys`, {
          method: "POST", body: {name,
            lifetime_days: Number($("connection-key-days").value), scopes: selectedScopes},
        });
        if (!issued?.key?.token_id || issued.key.integration_id !== id || issued.key.name !== name ||
            !Array.isArray(issued.key.scopes) || issued.key.scopes.length !== selectedScopes.length ||
            !selectedScopes.every(scope => issued.key.scopes.includes(scope)) ||
            typeof issued.token !== "string" || !issued.token)
          throw new Error("Missing key receipt.");
      } catch (error) {
        if (error.status && error.status < 500 && error.status !== 408) throw error;
        if (!current(stamp)) return;
        // A gateway timeout can arrive after the key was issued. Its secret is shown only once.
        message("Key creation could not be confirmed. Check the latest keys and revoke any new key you could not save before creating another.", true);
        await Promise.all([loadPage("keys", 0), loadPage("events", 0)]);
        return;
      }
      if (!current(stamp)) return;
      issuedKeyId = issued.key.token_id;
      $("connection-secret-label").textContent = `New service key · ${issued.key.name}`;
      $("connection-issued-id").textContent = `Key ID ${issued.key.token_id}`;
      $("connection-secret-value").value = issued.token;
      $("connection-secret").hidden = false;
      $("connection-key-details").open = false;
      $("connection-key-name").value = "";
      $("connection-scope-delete").checked = false;
      $("connection-secret-copy").focus();
      await Promise.all([loadPage("keys", 0), loadPage("events", 0)]);
    });
  });
  $("connection-secret-clear").addEventListener("click", () => {
    clearSecret();
    (selection?.enabled ? $("connection-key-summary") : $("connection-toggle")).focus();
  });
  $("connection-secret-reveal").addEventListener("click", () => {
    const input = $("connection-secret-value");
    const show = input.type === "password";
    input.type = show ? "text" : "password";
    $("connection-secret-reveal").textContent = show ? "Hide key" : "Show key";
    $("connection-copy-status").textContent = "";
    if (show) {
      input.focus();
      input.select();
    }
  });
  $("connection-secret-copy").addEventListener("click", async () => {
    const stamp = mark();
    const token = $("connection-secret-value").value;
    if (!token) return;
    try {
      await navigator.clipboard.writeText(token);
      if (current(stamp) && $("connection-secret-value").value === token)
        $("connection-copy-status").textContent = "Key copied.";
    } catch {
      if (current(stamp) && $("connection-secret-value").value === token) {
        const input = $("connection-secret-value");
        if (input.type === "text") {
          input.focus();
          input.select();
        }
        $("connection-copy-status").textContent = input.type === "password"
          ? "Clipboard unavailable. Choose Show key, then copy the selected text."
          : "Clipboard unavailable. Copy the selected text.";
      }
    }
  });

  for (const [name, page] of Object.entries(pages)) {
    for (const [direction, change] of [["previous", -PAGE_SIZE], ["next", PAGE_SIZE]]) {
      const button = $(`${page.prefix}-${direction}`);
      button.addEventListener("click", () => {
        if (button.disabled || (name !== "connections" && !selection)) return;
        void loadPage(name, page.offset + change);
      });
    }
  }
  window.addEventListener("pagehide", () => {
    generation++;
    clearSecret();
  });
  return {reset, close: () => reset({keepQuery: true}), show, refreshAfterReturn};
}
