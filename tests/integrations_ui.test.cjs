"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const {loadWorkspace, markup} = require("./support/workspace.cjs");

const flush = async () => { for (let i = 0; i < 5; i++) await new Promise(setImmediate); };
const connection = (id) => ({integration_id: id, owner_id: "platform", source_namespace: "market",
  display_name: `Platform ${id}`, enabled: true, revision: 0});

class Element {
  constructor() {
    this.children = [];
    this.events = new Map();
    this.dataset = {};
    this.value = "";
    this.hidden = false;
    this.disabled = false;
    this.checked = true;
    this.classList = {toggle() {}};
  }
  get firstElementChild() { return this.children[0]; }
  get lastElementChild() { return this.children.at(-1); }
  get childElementCount() { return this.children.length; }
  append(...children) { this.children.push(...children); }
  insertBefore(child, reference) {
    if (this.children.includes(child)) this.removeChild(child);
    this.children.splice(this.children.indexOf(reference), 0, child);
  }
  replaceChildren(...children) {
    this.children = children.filter(child => typeof child !== "string");
    this.textContent = children.map(child => typeof child === "string" ? child : child.textContent).join("");
  }
  replaceChild(next, previous) { this.children[this.children.indexOf(previous)] = next; }
  removeChild(child) { this.children.splice(this.children.indexOf(child), 1); }
  isEqualNode(other) {
    return this.href === other.href && this.textContent === other.textContent &&
      this["aria-current"] === other["aria-current"] && this.dataset.revokeKey === other.dataset.revokeKey &&
      this.children.length === other.children.length &&
      this.children.every((child, index) => child.isEqualNode(other.children[index]));
  }
  setAttribute(name, value) { this[name] = value; }
  removeAttribute(name) { delete this[name]; }
  querySelectorAll() { return []; }
  contains(node) { return this === node || this.children.includes(node); }
  addEventListener(name, callback) { this.events.set(name, callback); }
  fire(name) { return this.events.get(name)?.({preventDefault() {}}); }
  focus() {}
  select() {}
}

async function workspace(role = "admin") {
  const nodes = new Map([...markup.matchAll(/\bid="([^"]+)"/g)].map((match) => [match[1], new Element()]));
  const get = (id) => {
    assert.ok(nodes.has(id), `Unknown DOM ID ${id}`);
    return nodes.get(id);
  };
  const calls = [];
  const copied = [];
  const events = new Map();
  const state = {
    connections: [connection("one"), connection("two")], delayList: false, delayDetail: false, delayIssue: false,
    delayStorage: false, denyCopy: false, events: [], keys: [],
  };
  const session = {
    epoch: 1, value: {principal: {role}},
    json(url, options = {}) {
      return new Promise((resolve, reject) => {
        const call = {url, options, resolve, reject};
        calls.push(call);
        if (options.method === "POST" && url.endsWith("/keys")) {
          if (!state.delayIssue) resolve({key: {token_id: "key-1", name: options.body.name,
            integration_id: url.split("/").at(-2), scopes: options.body.scopes}, token: "rgx_once-only-secret"});
        } else if (url.includes("/events?")) {
          const query = new URL(url, "https://regimex.test").searchParams;
          const offset = Number(query.get("offset"));
          resolve({items: state.events.slice(offset, offset + Number(query.get("limit")))});
        } else if (url.includes("/keys?")) resolve({items: state.keys});
        else if (url.endsWith("/storage")) {
          if (!state.delayStorage) resolve({used_bytes: 1024, reserved_bytes: 0,
            limit_bytes: 2 * 1024 ** 3, available_bytes: 2 * 1024 ** 3 - 1024});
        }
        else if (url.includes("integrations?")) {
          const query = new URL(url, "https://regimex.test").searchParams;
          const offset = Number(query.get("offset")), limit = Number(query.get("limit"));
          if (!state.delayList) resolve({items: state.connections.slice(offset, offset + limit)});
        } else if (state.connections.some(item => url.endsWith("/" + item.integration_id))) {
          if (!state.delayDetail) resolve(state.connections.find(item => url.endsWith("/" + item.integration_id)));
        }
        else if (!(url.endsWith("/integrations") && options.method === "POST")) reject(new Error(`Unexpected request ${url}`));
      });
    },
    async request() { throw new Error("Unexpected mutation"); },
  };
  const document = {body: new Element(), getElementById: get, createElement: () => new Element()};
  for (const node of nodes.values()) node.focus = () => { document.activeElement = node; };
  const {createIntegrations} = await loadWorkspace({
    document,
    window: {addEventListener: (name, callback) => events.set(name, callback), confirm: () => true},
    location: {origin: "https://regimex.test"},
    navigator: {clipboard: {writeText: async (value) => {
      if (state.denyCopy) throw new Error("Clipboard disabled");
      copied.push(value);
    }}},
    Date, console,
  }, "integrations.js");
  const routes = [];
  function navigate(route) {
    routes.push(route);
    if (route) return controller.show(route.split("/").at(-1));
    controller.reset();
  }
  const controller = createIntegrations({session, navigate});
  controller.reset();
  function follow(index) {
    const link = get("connection-list").children[index].children[0];
    return navigate(link.href);
  }
  async function open(index = 0) {
    await controller.show();
    await follow(index);
    await flush();
  }
  function issue() {
    get("connection-key-name").value = "Backend";
    get("connection-key-days").value = "30";
    get("connection-key-create").fire("submit");
  }
  return {get, calls, copied, controller, session, open, follow, issue, state, events, routes, document};
}

test("ordinary users cannot open connection administration or send management requests", async () => {
  const page = await workspace("user");
  await page.controller.show();
  await page.controller.show("one");
  page.issue();
  await flush();
  assert.equal(page.calls.length, 0);
  assert.deepEqual(page.routes, []);
});

test("switching between connections preserves the loaded list until a refresh or logout", async () => {
  const page = await workspace();
  await page.controller.show();
  const list = page.get("connection-list");
  const [first, second] = list.children.map(row => row.children[0]);
  const listReads = () => page.calls.filter(call => call.url.includes("integrations?")).length;
  await page.follow(0);
  assert.equal(first["aria-current"], "page");
  page.state.connections[1].display_name = "Renamed elsewhere";
  await page.follow(1);
  assert.equal(listReads(), 1);
  assert.equal(first["aria-current"], undefined);
  assert.equal(second["aria-current"], "page");
  assert.equal(second.children[0].textContent, "Renamed elsewhere");
  assert.equal(list.children[1].children[0], second);
  await page.controller.show();
  assert.equal(second["aria-current"], undefined);
  assert.equal(listReads(), 1);
  page.get("connections-refresh").fire("click");
  await flush();
  assert.equal(listReads(), 2);
  page.controller.reset();
  assert.equal(list.children.length, 0);
  await page.controller.show("two");
  assert.equal(listReads(), 3);
});

test("background refresh keeps unchanged rows stable and exposes read failures", async () => {
  const page = await workspace();
  await page.controller.show();
  const list = page.get("connection-list");
  const [first, second] = list.children;
  const status = page.get("connections-status");
  page.state.delayList = true;
  const pending = page.controller.refreshAfterReturn();
  assert.equal(list["aria-busy"], "true");
  assert.equal(status.hidden, true);
  page.calls.at(-1).resolve({items: [connection("one"), connection("other")]});
  await pending;
  assert.equal(list.children[0], first);
  assert.notEqual(list.children[1], second);
  assert.equal(list.children[1].firstElementChild.href, "/connections/other");
  const failed = page.controller.refreshAfterReturn();
  page.calls.at(-1).reject(new Error("Service unavailable"));
  await failed;
  assert.equal(status.hidden, false);
  assert.match(status.textContent, /Service unavailable/);
  assert.equal(list["aria-busy"], "false");
});

test("a rename or pause during a list refresh keeps the same connection link", async () => {
  const page = await workspace();
  await page.controller.show();
  const link = page.get("connection-list").firstElementChild.firstElementChild;
  page.state.connections[0] = {...connection("one"), display_name: "New name", revision: 1, enabled: false};
  await page.controller.refreshAfterReturn();
  assert.equal(page.get("connection-list").firstElementChild.firstElementChild, link);
  assert.equal(link.children[0].textContent, "New name");
  assert.equal(link.children[1].textContent, "Paused");
  assert.equal(link.children[1].dataset.state, "paused");
});

test("overlapping list and detail reads display the latest connection revision in both panes", async () => {
  for (const newerResponse of ["list", "detail"]) {
    const page = await workspace();
    const old = connection("one");
    const fresh = {...old, revision: 1, display_name: "New name", enabled: false};
    page.state.delayList = page.state.delayDetail = true;
    const opening = page.controller.show("one");
    const list = page.calls.find(call => call.url.includes("integrations?"));
    const detail = page.calls.find(call => call.url.endsWith("/one"));
    if (newerResponse === "list") {
      list.resolve({items: [fresh]});
      await flush();
      detail.resolve(old);
    } else {
      detail.resolve(fresh);
      await flush();
      list.resolve({items: [old]});
    }
    await opening;
    const link = page.get("connection-list").children[0].children[0];
    assert.equal(link.children[0].textContent, "New name");
    assert.equal(link.children[1].textContent, "Paused");
    assert.equal(page.get("connection-name").value, "New name");
    assert.equal(page.get("connection-key-details").hidden, true);
  }
});

test("returning to a connection refreshes access without losing a draft or an issued key", async () => {
  const page = await workspace();
  await page.open();
  page.issue();
  await flush();
  page.state.delayDetail = true;
  page.state.connections.push(connection("three"));
  page.get("connection-rename").fire("click");
  page.get("connection-name").value = "Local draft";
  const interrupted = page.controller.refreshAfterReturn();
  page.calls.at(-1).reject(new Error("Service unavailable."));
  await interrupted;
  assert.match(page.get("connection-notice").textContent, /Could not refresh/);
  const start = page.calls.length;
  const pending = page.controller.refreshAfterReturn();
  await page.controller.refreshAfterReturn();
  assert.equal(page.calls.length, start + 1);
  page.calls[start].resolve({...page.state.connections[0], display_name: "Remote name", enabled: false});
  await pending;
  assert.equal(page.get("connection-notice").hidden, true);
  assert.equal(page.get("connection-state").textContent, "Paused");
  assert.equal(page.get("connection-title").textContent, "Remote name");
  assert.equal(page.get("connection-name").value, "Local draft");
  assert.equal(page.get("connection-secret-value").value, "rgx_once-only-secret");
  assert.equal(page.get("connection-list").children.length, 3);
  assert.deepEqual(page.calls.slice(start + 1).map(call => call.url), [
    "/api/v1/admin/integrations?limit=21&offset=0",
    "/api/v1/admin/integrations/one/keys?limit=21&offset=0",
    "/api/v1/admin/integrations/one/events?limit=21&offset=0",
    "/api/v1/admin/integrations/one/storage",
  ]);
});

test("issued secret can be copied and is cleared when leaving connections", async () => {
  const page = await workspace();
  await page.open();
  page.issue();
  await flush();
  assert.equal(page.get("connection-secret-value").value, "rgx_once-only-secret");
  assert.equal(page.get("connection-secret").hidden, false);
  await page.get("connection-secret-copy").fire("click");
  assert.deepEqual(page.copied, ["rgx_once-only-secret"]);
  page.controller.reset();
  assert.equal(page.get("connection-secret-value").value, "");
  assert.equal(page.get("connections").hidden, true);
  assert.deepEqual(page.routes, ["/connections/one"]);
});

test("duplicate connection names have distinct identities and public backend setup", async () => {
  const page = await workspace();
  page.state.connections[0].display_name = page.state.connections[1].display_name = "Simulator";
  page.state.connections[1].source_namespace = "second-market";
  page.state.connections[1].enabled = false;
  await page.open(1);
  assert.equal(page.get("connection-list").children[1].children[0].children[2].textContent, "platform / second-market");
  assert.equal(page.get("connection-title").textContent, "Simulator");
  assert.equal(page.get("connection-source").textContent, "second-market");
  assert.equal(page.get("connection-owner").textContent, "platform");
  assert.equal(page.get("connection-id").textContent, "two");
  assert.equal(page.get("connection-verify-url").textContent, "https://regimex.test/api/v1/connection");
  assert.equal(page.get("connection-paused").hidden, false);
  assert.equal(page.get("connection-key-details").hidden, true);
  page.issue();
  assert.equal(page.calls.some(call => call.options.method === "POST"), false);
});

test("a second issue cannot replace a key the administrator has not saved", async () => {
  const page = await workspace();
  await page.open();
  page.issue();
  await flush();
  assert.equal(page.get("connection-key-details").hidden, true);
  await page.controller.refreshAfterReturn();
  page.get("connection-refresh").fire("click");
  await flush();
  page.get("connections-refresh").fire("click");
  await flush();
  assert.equal(page.get("connection-key-details").hidden, true);
  page.issue();
  await flush();
  assert.equal(page.calls.filter(call => call.options.method === "POST").length, 1);
  assert.equal(page.get("connection-secret-value").value, "rgx_once-only-secret");
  page.get("connection-secret-clear").fire("click");
  assert.equal(page.get("connection-key-details").hidden, false);
  page.issue();
  await flush();
  assert.equal(page.calls.filter(call => call.options.method === "POST").length, 2);
});

test("clipboard denial keeps the key masked until explicit reveal, and Done clears it", async () => {
  const page = await workspace();
  await page.open();
  page.issue();
  await flush();
  assert.match(page.get("connection-secret-label").textContent, /Backend/);
  page.state.denyCopy = true;
  await page.get("connection-secret-copy").fire("click");
  assert.match(page.get("connection-copy-status").textContent, /Choose Show key/);
  assert.equal(page.get("connection-secret-value").type, "password");
  page.get("connection-secret-reveal").fire("click");
  assert.equal(page.get("connection-secret-value").type, "text");
  page.get("connection-secret-clear").fire("click");
  assert.equal(page.get("connection-secret-value").type, "password");
  assert.equal(page.get("connection-secret-value").value, "");
  assert.equal(page.get("connection-copy-status").textContent, "");
});

test("paging handles exact boundaries, retries the same offset, and ignores a stale page", async () => {
  const page = await workspace();
  page.state.connections = Array.from({length: 40}, (_, i) => connection(String(i)));
  await page.controller.show();
  const next = page.get("connections-next");
  assert.equal(page.get("connection-list").children.length, 20);
  assert.equal(page.get("connections-range").textContent, "1–20");
  page.state.delayList = true;
  next.fire("click");
  const failed = page.calls.at(-1);
  assert.match(failed.url, /limit=21&offset=20$/);
  assert.equal(next.disabled, true);
  next.fire("click");
  assert.equal(page.calls.at(-1), failed);
  failed.reject(new Error("Offline"));
  await flush();
  assert.equal(page.get("connections-range").textContent, "1–20");
  assert.match(page.get("connections-status").textContent, /Offline/);
  assert.equal(next.disabled, false);
  next.fire("click");
  const stale = page.calls.at(-1);
  assert.equal(stale.url, failed.url);
  page.state.delayList = false;
  page.get("connections-refresh").fire("click");
  await flush();
  assert.equal(stale.options.signal.aborted, true);
  stale.resolve({items: []});
  await flush();
  assert.equal(page.get("connections-range").textContent, "1–20");
  next.fire("click");
  await flush();
  assert.equal(page.get("connections-range").textContent, "21–40");
  assert.equal(page.get("connections-status").hidden, true);
  assert.equal(next.disabled, true);
});

test("delete permission is opt-in and resets after key creation and sign-out", async () => {
  const page = await workspace();
  await page.open();
  assert.equal(page.get("connection-scope-delete").checked, false);
  page.issue();
  await flush();
  const first = page.calls.find((call) => call.options.method === "POST");
  assert.deepEqual(Array.from(first.options.body.scopes), ["read", "upload", "analyze"]);
  page.get("connection-secret-clear").fire("click");
  page.get("connection-scope-delete").checked = true;
  page.issue();
  await flush();
  const second = page.calls.filter((call) => call.options.method === "POST").at(-1);
  assert.deepEqual(Array.from(second.options.body.scopes), ["read", "upload", "analyze", "delete"]);
  assert.equal(page.get("connection-scope-delete").checked, false);
  page.get("connection-scope-delete").checked = true;
  page.controller.reset();
  assert.equal(page.get("connection-scope-delete").checked, false);
});

test("a lost revoke response rechecks the key without sending another revocation", async () => {
  for (const result of [new Error("Timeout"), {status: 200}]) {
    const page = await workspace();
    const key = {token_id: "key-1", integration_id: "one", name: "Backend", scopes: ["read"]};
    page.state.keys = [key];
    await page.open();
    const requests = [];
    page.session.request = async (url, options) => {
      requests.push([url, options.method]);
      page.state.keys = [{...key, revoked_at: "2026-02-01T10:00:00Z"}];
      if (result instanceof Error) throw result;
      return result;
    };
    const count = page.calls.length;
    const keys = page.get("connection-keys");
    keys.firstElementChild.lastElementChild.fire("click");
    await flush();
    assert.deepEqual(requests, [["/api/v1/admin/integrations/one/keys/key-1/revoke", "POST"]]);
    assert.match(keys.firstElementChild.children[1].textContent, /Revoked/);
    assert.ok(page.calls.slice(count).some(call => call.url.includes("/events?")));
    assert.equal(page.get("connection-notice").textContent, "Service key revoked.");
  }
});

test("the confirmed status survives a stale key list, but a missing response needs a recheck", async () => {
  for (const status of [204, 202]) {
    const page = await workspace();
    const key = {token_id: "key-1", integration_id: "one", name: "Backend", scopes: ["read"]};
    page.state.keys = [key];
    await page.open();
    page.issue();
    await flush();
    page.session.request = async () => ({status});
    const keys = page.get("connection-keys");
    keys.firstElementChild.lastElementChild.fire("click");
    await flush();
    const notice = page.get("connection-notice").textContent;
    if (status === 204) {
      assert.equal(notice, "Service key revoked.");
      assert.match(keys.firstElementChild.children[1].textContent, /Revoked/);
      assert.equal(page.get("connection-secret-value").value, "");
    } else {
      assert.match(notice, /Revocation could not be confirmed/);
      assert.equal(page.get("connection-secret-value").value, "rgx_once-only-secret");
    }
  }
});

test("a key response from a previous connection never appears in the current connection", async () => {
  const page = await workspace();
  await page.open();
  page.state.delayIssue = true;
  page.issue();
  await flush();
  const issued = page.calls.find((call) => call.options.method === "POST");
  page.follow(1);
  await flush();
  issued.resolve({key: {}, token: "rgx_old-connection-secret"});
  await flush();
  assert.equal(page.get("connection-title").textContent, "Platform two");
  assert.equal(page.get("connection-secret-value").value, "");
  assert.equal(page.get("connection-secret").hidden, true);
});

test("an unconfirmed key issuance reloads keys and events without issuing another key", async () => {
  for (const status of [undefined, 504, 422]) {
    const page = await workspace();
    await page.open();
    page.state.delayIssue = true;
    const start = page.calls.length;
    page.issue();
    const issued = page.calls[start];
    issued.reject(Object.assign(new Error("Request failed."), {status}));
    await flush();
    assert.equal(page.calls.slice(start).filter(call => call.options.method === "POST").length, 1);
    const reads = page.calls.slice(start + 1).map(call => call.url);
    if (status === 422) {
      assert.deepEqual(reads, []);
      assert.equal(page.get("connection-notice").textContent, "Request failed.");
    } else {
      assert.ok(reads.some(url => url.includes("/one/keys?") && url.endsWith("offset=0")));
      assert.ok(reads.some(url => url.includes("/one/events?") && url.endsWith("offset=0")));
      assert.match(page.get("connection-notice").textContent, /could not be confirmed/);
    }
    assert.equal(page.get("connection-secret").hidden, true);
  }
});

test("logout invalidates pending issuance and clears connection details", async () => {
  const page = await workspace();
  await page.open();
  page.state.delayIssue = true;
  page.issue();
  await flush();
  const issued = page.calls.find((call) => call.options.method === "POST");
  page.session.epoch++;
  page.session.value = null;
  page.controller.reset();
  issued.resolve({key: {}, token: "rgx_previous-session-secret"});
  await flush();
  assert.equal(page.get("connection-secret-value").value, "");
  assert.equal(page.get("connection-detail").hidden, true);
  assert.equal(page.get("connections").hidden, true);
});

test("pagehide clears the secret and empty permissions do not create a key", async () => {
  const page = await workspace();
  await page.open();
  for (const scope of ["read", "upload", "analyze"]) page.get(`connection-scope-${scope}`).checked = false;
  page.issue();
  await flush();
  assert.equal(page.calls.some((call) => call.options.method === "POST"), false);
  assert.match(page.get("connection-notice").textContent, /permission/);
  page.get("connection-scope-read").checked = true;
  page.issue();
  await flush();
  page.events.get("pagehide")();
  assert.equal(page.get("connection-secret-value").value, "");
});

test("a pending key cannot reappear after leaving the document", async () => {
  const page = await workspace();
  await page.open();
  page.state.delayIssue = true;
  page.issue();
  await flush();
  const issued = page.calls.find((call) => call.options.method === "POST");
  page.events.get("pagehide")();
  issued.resolve({key: {}, token: "rgx_page-that-was-left"});
  await flush();
  assert.equal(page.get("connection-secret-value").value, "");
  assert.equal(page.get("connection-secret").hidden, true);
});

test("a full connection reports the shared quota even when its limit has been lowered", async () => {
  const page = await workspace();
  await page.open();
  page.state.delayStorage = true;
  page.get("connection-refresh").fire("click");
  await flush();
  const storage = page.calls.filter(call => call.url.endsWith("/one/storage")).at(-1);
  storage.resolve({used_bytes: 4096, reserved_bytes: 0, limit_bytes: 2048, available_bytes: 0});
  await flush();
  assert.match(page.get("connection-storage-available").textContent, /shared quota/);
  assert.equal(page.get("connection-storage-status").dataset.full, "");
});

test("connection storage follows selection and is cleared when signing out", async () => {
  const page = await workspace();
  await page.open();
  assert.equal(page.get("connection-storage-usage").textContent, "Storage: 1 KiB of 2 GiB");
  page.state.delayStorage = true;
  page.get("connection-refresh").fire("click");
  await flush();
  const stale = page.calls.filter((call) => call.url.endsWith("/one/storage")).at(-1);
  page.follow(1);
  await flush();
  const latest = page.calls.find((call) => call.url.endsWith("/two/storage"));
  latest.resolve({used_bytes: 2048, reserved_bytes: 1024, limit_bytes: 4096, available_bytes: 1024});
  await flush();
  stale.resolve({used_bytes: 0, reserved_bytes: 0, limit_bytes: 4096, available_bytes: 4096});
  await flush();
  assert.equal(page.get("connection-storage-usage").textContent, "Storage: 3 KiB of 4 KiB");
  assert.match(page.get("connection-storage-reserved").textContent, /1 KiB reserved/);
  page.get("connection-refresh").fire("click");
  await flush();
  const signedOut = page.calls.filter((call) => call.url.endsWith("/two/storage")).at(-1);
  page.session.epoch++;
  page.session.value = null;
  page.controller.reset();
  signedOut.resolve({used_bytes: 4096, reserved_bytes: 0, limit_bytes: 4096, available_bytes: 0});
  await flush();
  assert.equal(page.get("connection-storage-status").hidden, true);
  assert.equal(page.get("connection-storage-usage").textContent, "");
});

test("browsing access changes does not discard an issued key before its owner copies it", async () => {
  const page = await workspace();
  page.state.events = Array.from({length: 21}, (_, i) => ({
    event_id: String(i), integration_id: "one", action: "key.created", created_at: "2026-03-01T10:00:00Z",
  }));
  await page.open();
  page.issue();
  await flush();
  const next = page.get("connection-events-next");
  assert.equal(next.disabled, false);
  next.fire("click");
  await flush();
  assert.equal(page.get("connection-secret-value").value, "rgx_once-only-secret");
  assert.equal(page.get("connection-secret").hidden, false);
});

test("a connection envelope for another ID cannot replace the selected details", async () => {
  const page = await workspace();
  await page.controller.show();
  page.state.delayDetail = true;
  const opening = page.follow(0);
  page.calls.at(-1).resolve(page.state.connections[1]);
  await opening;
  assert.equal(page.get("connection-detail").hidden, true);
  assert.match(page.get("connection-notice").textContent, /different connection/);
});

test("uncertain connection creation preserves the draft and refreshes the first list page", async () => {
  const page = await workspace();
  await page.controller.show();
  page.get("connection-new-name").value = "Desk";
  page.get("connection-new-owner").value = "operator";
  page.get("connection-new-source").value = "sim";
  const start = page.calls.length;
  page.get("connection-create").fire("submit");
  page.state.connections.unshift({...connection("three"), display_name: "Desk"});
  page.calls[start].reject(new Error("Connection reset"));
  await flush();
  assert.equal(page.get("connection-new-name").value, "Desk");
  assert.match(page.get("connection-notice").textContent, /could not be confirmed/);
  assert.ok(page.calls.slice(start + 1).some(call => /integrations\?.*offset=0/.test(call.url)));
  assert.equal(page.get("connection-list").children[0].children[0].children[0].textContent, "Desk");
  assert.deepEqual(page.routes, []);
});

test("an incomplete new key receipt never offers an undefined secret to copy", async () => {
  const page = await workspace();
  await page.open();
  page.state.delayIssue = true;
  page.issue();
  page.calls.at(-1).resolve({key: {name: "Backend", token_id: "key-1"}});
  await flush();
  assert.equal(page.get("connection-secret").hidden, true);
  assert.match(page.get("connection-notice").textContent, /revoke/);
  assert.equal(page.calls.filter(call => call.options.method === "POST").length, 1);
});

test("connection records follow the selected account and reject mismatched key receipts", async () => {
  const page = await workspace();
  page.state.events = [{event_id: "1", integration_id: "two", action: "integration.created"}];
  await page.open();
  assert.equal(page.get("connection-events").children.length, 0);
  assert.match(page.get("connection-events-status").textContent, /different connection/);
  page.state.delayIssue = true;
  page.issue();
  const issued = page.calls.at(-1);
  issued.resolve({key: {token_id: "k", integration_id: "one", name: "Backend", scopes: ["delete"]}, token: "wrong"});
  await flush();
  assert.equal(page.get("connection-secret").hidden, true);
  assert.match(page.get("connection-notice").textContent, /could not be confirmed/);
});

test("connections fall back after a directory page disappears", async () => {
  const page = await workspace();
  page.state.connections = Array.from({length: 21}, (_, i) => connection(String(i)));
  await page.controller.show();
  page.get("connections-next").fire("click");
  await flush();
  assert.equal(page.get("connections-range").textContent, "21–21");
  page.state.connections.pop();
  page.get("connections-refresh").fire("click");
  await flush();
  assert.equal(page.get("connections-range").textContent, "1–20");
});

test("losing access restores lost detail focus without interrupting a connection search", async () => {
  for (const focused of ["connections-search", "connection-title", "body"]) {
    const page = await workspace();
    await page.open();
    const detail = page.get("connection-detail");
    detail.append(page.get("connection-title"));
    page.state.delayDetail = true;
    const refresh = page.controller.refreshAfterReturn();
    // Disabling the focused Refresh button can move focus to the document body.
    page.document.activeElement = focused === "body" ? page.document.body : page.get(focused);
    page.calls.at(-1).reject(Object.assign(new Error("Unavailable"), {status: 403}));
    await refresh;
    assert.equal(detail.hidden, true);
    const expected = focused === "connections-search" ? focused : "connections-title";
    assert.equal(page.document.activeElement, page.get(expected));
  }
});

test("a removed connection clears its details and outstanding secret when returning", async () => {
  const page = await workspace();
  await page.open();
  page.issue();
  await flush();
  page.state.delayDetail = true;
  const refresh = page.controller.refreshAfterReturn();
  page.calls.at(-1).reject(Object.assign(new Error("Removed"), {status: 404}));
  await refresh;
  assert.equal(page.get("connection-detail").hidden, true);
  assert.equal(page.get("connection-secret-value").value, "");
  assert.equal(page.get("connection-toggle").disabled, true);
});

test("an unconfirmed connection edit keeps its draft", async () => {
  const page = await workspace();
  await page.open();
  page.state.delayDetail = true;
  page.get("connection-rename").fire("click");
  page.get("connection-name").value = "Desk";
  page.get("connection-edit").fire("submit");
  page.calls.at(-1).resolve({...connection("two"), revision: 1, display_name: "Desk"});
  await flush();
  assert.equal(page.get("connection-title").textContent, "Platform one");
  assert.equal(page.get("connection-name").value, "Desk");
  assert.match(page.get("connection-notice").textContent, /did not confirm/);
});

test("inconsistent usage is shown as unavailable rather than a full quota", async () => {
  const page = await workspace();
  await page.open();
  page.state.delayStorage = true;
  page.get("connection-refresh").fire("click");
  await flush();
  const request = page.calls.filter(call => call.url.endsWith("/storage")).at(-1);
  request.resolve({used_bytes: 10, reserved_bytes: 0, limit_bytes: 1024, available_bytes: 0});
  await flush();
  assert.equal(page.get("connection-storage-usage").textContent, "Storage usage unavailable.");
});

test("a connection receipt for another owner leaves the creation draft available", async () => {
  const page = await workspace();
  await page.controller.show();
  page.get("connection-new-name").value = "Desk";
  page.get("connection-new-owner").value = "owner";
  page.get("connection-new-source").value = "market";
  page.get("connection-create").fire("submit");
  page.calls.at(-1).resolve({...connection("three"), display_name: "Desk"});
  await flush();
  assert.deepEqual(page.routes, []);
  assert.equal(page.get("connection-new-name").value, "Desk");
  assert.match(page.get("connection-notice").textContent, /could not be confirmed/);
});
