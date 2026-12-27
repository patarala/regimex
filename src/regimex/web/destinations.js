import {$, element, isPlainLinkClick} from "./ui.js";
import {closeDialog, openDialog} from "./dialog.js";
import {matchCount} from "./list-search.js";
import {trainingView} from "./workspace-location.js";

function visible(target) {
  return target?.getClientRects().length > 0;
}

function available(target) {
  if (target.closest("[hidden], [inert], [aria-disabled=true]") || target.matches(":disabled"))
    return false;
  if (visible(target)) return true;
  const toggle = target.dataset.reveal && $(target.dataset.reveal);
  return Boolean(toggle && visible(toggle) && toggle.getAttribute("aria-expanded") === "false");
}

function label(target) {
  return target.dataset.destination || target.getAttribute("aria-label") || target.textContent.trim();
}

function rank(name, query) {
  if (!query) return 0;
  const text = name.toLowerCase();
  if (text.startsWith(query)) return 0;
  if (text.includes(" " + query)) return 1;
  return query.split(/\s+/).every(word => text.includes(word)) ? 2 : -1;
}

// Only controls with a stable entry page can be found before that page loads.
// The navigation link determines whether the account can open the section.
function entryPage(target) {
  const section = target.dataset.entry;
  if (!section || target.matches("[aria-disabled=true]")) return;
  const tab = $("open-" + section);
  if (!tab || !available(tab)) return;
  if (tab.hasAttribute("aria-current")) {
    // On narrow screens the detail view replaces the connection list.
    if (section === "connections" && !$("connection-detail").hidden && !visible(target))
      return "/connections";
    return;
  }
  if (section === "analyses") return "/";
  const path = target.matches("a[href]") ? new URL(target.href).pathname : "/" + section;
  // Carry the history filter, never the ID of an open run or preparation.
  if (section === "training") {
    const view = trainingView(new URL(tab.href).searchParams);
    if (view !== "active") return path + "?view=" + view;
  }
  return path;
}

export function createDestinations(visit) {
  const dialog = $("destinations");
  const filter = $("destinations-filter");
  const list = $("destinations-list");
  const status = $("destinations-status");
  const trigger = $("go-to");
  if (/Mac|iPhone|iPad/.test(globalThis.navigator?.platform))
    $("go-to-keys").textContent = "⌘ K";

  function clear() {
    filter.value = "";
    status.textContent = "";
    list.replaceChildren();
  }

  function close() {
    closeDialog(dialog);
    clear();
  }

  function reveal(target) {
    if (!visible(target) && target.dataset.reveal) $(target.dataset.reveal).click();
    if (target.matches("summary")) target.parentElement.open = true;
    target.focus({preventScroll: true});
    target.scrollIntoView({block: "center", inline: "nearest"});
  }

  function go(target, path) {
    // A background refresh can hide a section while the dialog is open.
    if (path ? entryPage(target) !== path : !available(target)) return render();
    close();
    if (path) return visit(path, () => {
      if (canOpen() && !target.matches("a[href]") && available(target)) reveal(target);
    });
    if (target.matches("a[href]")) return target.click();
    reveal(target);
  }

  function choice({target, name, path}) {
    const link = target.matches("a[href]") || path === "/";
    const item = element(link ? "a" : "button", name, "button quiet");
    if (link) item.href = path ? new URL(path, location.href).href : target.href;
    else item.type = "button";
    item.addEventListener("click", event => {
      if (link && !isPlainLinkClick(event)) return;
      event.preventDefault();
      go(target, path);
    });
    return item;
  }

  function render() {
    const query = filter.value.trim().toLowerCase();
    const local = document.querySelectorAll("main [data-destination]");
    const pages = document.querySelectorAll(".workspace-nav a:not([aria-current=page])");
    const rows = [];
    for (const target of [...local, ...pages]) {
      if (target.dataset.fallbackFor && available($(target.dataset.fallbackFor))) continue;
      const path = query && entryPage(target);
      if (!path && !available(target)) continue;
      const name = label(target);
      const order = rank(name, query);
      if (order >= 0) rows.push({target, name, path, order});
    }
    rows.sort((a, b) => a.order - b.order);
    list.replaceChildren(...rows.map(choice));
    list.scrollTop = 0;
    status.classList.toggle("visually-hidden", rows.length > 0);
    if (!rows.length) status.textContent = "No matching destinations.";
    else status.textContent = query ? `${matchCount(rows.length)}. Enter opens ${rows[0].name}.` : "";
  }

  function canOpen() {
    return !$("account").hidden && !document.querySelector("dialog[open]");
  }

  function open(event) {
    if (!canOpen()) return;
    // Let touch users choose a row without putting a keyboard over the list.
    filter.autofocus = event?.pointerType !== "touch";
    filter.value = "";
    render();
    openDialog(dialog);
  }

  trigger.addEventListener("click", open);
  $("destinations-close").addEventListener("click", close);
  dialog.addEventListener("cancel", event => {
    event.preventDefault();
    close();
  });
  filter.addEventListener("input", render);
  dialog.addEventListener("keydown", event => {
    if (event.isComposing || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.key === "Escape") {
      event.preventDefault();
      close();
    } else if (event.key === "Enter" && event.target === filter) {
      event.preventDefault();
      list.firstElementChild?.click();
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const order = [filter, ...list.children];
      const index = order.indexOf(event.target);
      const delta = event.key === "ArrowDown" ? 1 : -1;
      order[(index + delta + order.length) % order.length].focus();
    }
  });
  window.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.isComposing || event.repeat || event.shiftKey || event.altKey ||
        !(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "k" ||
        event.target.isContentEditable || event.target.matches?.("input, textarea") ||
        !canOpen()) return;
    event.preventDefault();
    document.documentElement.setAttribute("data-keyboard-navigation", "");
    open();
  });
  window.addEventListener("pagehide", close);
  return {close};
}
