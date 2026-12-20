import {$, closeDialog, element, isPlainLinkClick, openDialog} from "./ui.js";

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

export function createDestinations() {
  const dialog = $("destinations");
  const filter = $("destinations-filter");
  const list = $("destinations-list");
  const trigger = $("go-to");
  if (/Mac|iPhone|iPad/.test(globalThis.navigator?.platform))
    $("go-to-keys").textContent = "⌘ K";

  function clear() {
    filter.value = "";
    list.replaceChildren();
  }

  function close() {
    closeDialog(dialog);
    clear();
  }

  function go(target) {
    // A background refresh can hide a section while the dialog is open.
    if (!available(target)) return render();
    close();
    if (target.matches("a[href]")) return target.click();
    if (!visible(target) && target.dataset.reveal) $(target.dataset.reveal).click();
    if (target.matches("summary")) target.parentElement.open = true;
    target.focus({preventScroll: true});
    target.scrollIntoView({block: "center", inline: "nearest"});
  }

  function choice({target, name}) {
    const link = target.matches("a[href]");
    const item = element(link ? "a" : "button", name, "button quiet");
    if (link) item.href = target.href;
    else item.type = "button";
    item.addEventListener("click", event => {
      if (link && !isPlainLinkClick(event)) return;
      event.preventDefault();
      go(target);
    });
    return item;
  }

  function render() {
    const query = filter.value.trim().toLowerCase();
    const local = document.querySelectorAll("main [data-destination]");
    const pages = document.querySelectorAll(".workspace-nav a:not([aria-current=page])");
    const rows = [...local, ...pages].filter(available).map(target => {
      const name = label(target);
      return {target, name, order: rank(name, query)};
    }).filter(row => row.order >= 0).sort((a, b) => a.order - b.order);
    list.replaceChildren(...rows.map(choice));
    list.scrollTop = 0;
    $("destinations-empty").hidden = rows.length > 0;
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
