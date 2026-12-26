export const $ = (id) => document.getElementById(id);

export function isPlainLinkClick(event) {
  return !event.defaultPrevented && !event.button &&
    !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey;
}

const analysisStates = {
  queued: "Queued", running: "Running", cancel_requested: "Cancelling",
  cancelled: "Cancelled", succeeded: "Complete", failed: "Failed",
};

export function analysisStateLabel(state) {
  return analysisStates[state] || state;
}

export function launchSourceLabel(source) {
  switch (source?.channel) {
    case "web": return "Web interface";
    case "cli": return source.command || "Command line";
    case "api": return "API";
    case "integration": return "Integration";
    default: return "Not recorded";
  }
}

const dateFormatters = new Map();
export function shortDate(value, {compact = false} = {}) {
  if (value == null || value === "") return "Unavailable";
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return "Unavailable";
  const includeYear = !compact || date.getFullYear() !== new Date().getFullYear();
  if (!dateFormatters.has(includeYear)) {
    const options = includeYear ? {dateStyle: "medium", timeStyle: "short"}
      : {month: "short", day: "numeric", hour: "numeric", minute: "2-digit"};
    dateFormatters.set(includeYear, new Intl.DateTimeFormat(undefined, options));
  }
  // Keep the day period with the time in locales that use a 12-hour clock.
  const parts = dateFormatters.get(includeYear).formatToParts(date);
  return parts.map(({type, value}, index) => {
    if (type !== "literal") return value;
    const before = parts[index - 1]?.type, after = parts[index + 1]?.type;
    return (before === "dayPeriod" && after === "hour") ||
      (before === "minute" && after === "dayPeriod") ? value.replaceAll(" ", "\u00a0") : value;
  }).join("");
}

export function notice(message = "", error = false) {
  $("notice").textContent = message;
  $("notice").classList.toggle("error", error);
  $("notice").hidden = !message;
}

export function element(tag, text = "", className = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  if (className) el.className = className;
  return el;
}

export function option(value, label) {
  const item = element("option", label);
  item.value = value;
  return item;
}

let closeActiveHelp;

function bindHover(control, show) {
  // Scrolling or dismissing a popover sends pointerenter to whatever was
  // underneath the pointer. Only a deliberate movement should open a preview.
  let entered = false;
  control.addEventListener("pointermove", event => {
    if (entered || event.pointerType === "touch") return;
    entered = true;
    // A delayed hover must not replace the next keyboard focus or click.
    const pending = new AbortController();
    const {signal} = pending;
    const cancel = () => pending.abort();
    const timer = setTimeout(() => {
      cancel();
      if (control.matches(":hover")) show();
    }, 300);
    signal.addEventListener("abort", () => clearTimeout(timer));
    control.addEventListener("pointerleave", cancel, {signal});
    for (const type of ["pointerdown", "focusin", "keydown", "scroll"])
      document.addEventListener(type, cancel, {capture: true, signal});
  });
  control.addEventListener("pointerleave", () => { entered = false; });
}

function positionHelp(button, note, {field, trigger, beside, pinned}) {
  const anchor = button.getBoundingClientRect();
  const viewport = window.visualViewport;
  const left = viewport?.offsetLeft ?? 0, top = viewport?.offsetTop ?? 0;
  const width = viewport?.width ?? document.documentElement.clientWidth;
  const bottom = top + (viewport?.height ?? document.documentElement.clientHeight);
  if (!anchor.width || !anchor.height || anchor.bottom <= top || anchor.top >= bottom ||
      anchor.right <= left || anchor.left >= left + width) return false;

  const margin = 8;
  const right = left + width - margin;
  const limitWidth = space => {
    note.style.maxWidth = `min(var(--tooltip-max-width, 22rem), ${space}px)`;
  };
  if (beside) {
    // Keep every row and the list scrollbar available to clicks and wheel events.
    const list = beside.getBoundingClientRect();
    const space = right - list.right;
    if (space >= list.width) {
      limitWidth(space);
      note.style.maxHeight = bottom - top - 2 * margin + "px";
      const height = note.getBoundingClientRect().height;
      note.style.left = list.right + "px";
      note.style.top = Math.max(top + margin, Math.min(anchor.top, bottom - margin - height)) + "px";
      return true;
    }
    // In a single column only a deliberate tap or keyboard focus opens details.
    if (!pinned && !button.matches(":focus-visible") && !trigger.matches(":focus-visible")) return false;
  }
  const fieldBottom = field?.getBoundingClientRect().bottom ?? anchor.bottom;
  const belowStart = Math.max(anchor.bottom, fieldBottom);
  const above = anchor.top - top - margin;
  const below = bottom - belowStart - margin;
  limitWidth(width - 2 * margin);
  note.style.maxHeight = Math.max(above, below, 0) + "px";
  const panel = note.getBoundingClientRect();
  const centered = anchor.left + (anchor.width - panel.width) / 2;
  note.style.left = Math.max(left + margin, Math.min(centered, right - panel.width)) + "px";
  // Tab can move to the field while its help is pinned. Keep both visible.
  const useAbove = above >= panel.height || above > below;
  note.style.top = (useAbove ? anchor.top - panel.height : belowStart) + "px";
  return true;
}

export function bindTooltip(button, note, {field, trigger, beside} = {}) {
  note.setAttribute("role", "tooltip");
  note.setAttribute("popover", "manual");
  note.hidden = true;
  button.setAttribute("aria-controls", note.id);
  button.setAttribute("aria-expanded", "false");
  for (const control of [button, field, trigger].filter(Boolean)) {
    const descriptions = control.getAttribute("aria-describedby");
    control.setAttribute("aria-describedby", descriptions ? descriptions + " " + note.id : note.id);
  }

  let pinned = false, timer, observer, visibility, listeners;
  function close() {
    clearTimeout(timer);
    if (closeActiveHelp !== close) return;
    observer.disconnect();
    visibility?.disconnect();
    listeners.abort();
    if (note.hidePopover && note.matches(":popover-open")) note.hidePopover();
    note.hidden = true;
    pinned = false;
    button.setAttribute("aria-expanded", "false");
    closeActiveHelp = undefined;
  }
  function position() {
    if (!note.isConnected || !positionHelp(button, note, {field, trigger, beside, pinned})) close();
  }
  function show() {
    clearTimeout(timer);
    if (closeActiveHelp === close || !note.isConnected || !button.getClientRects().length) return;
    closeActiveHelp?.();
    closeActiveHelp = close;
    listeners = new AbortController();
    const {signal} = listeners;
    if (field?.hasAttribute("data-choice-details")) {
      const selected = field.selectedOptions[0];
      const value = field.dataset.choiceDetails === "label" ? selected?.label : selected?.title;
      const details = element("span", value || "", "choice-details");
      if (value) note.append(details);
      const choices = new MutationObserver(close);
      choices.observe(field, {childList: true});
      field.addEventListener("change", close, {signal});
      signal.addEventListener("abort", () => {
        choices.disconnect();
        details.remove();
      });
    }
    note.hidden = false;
    note.showPopover?.();
    button.setAttribute("aria-expanded", "true");
    document.addEventListener("pointerdown", event => {
      if (!button.contains(event.target) && !note.contains(event.target)) close();
    }, {capture: true, signal});
    document.addEventListener("keydown", event => {
      if (event.key !== "Escape") return;
      close();
      event.preventDefault();
      event.stopPropagation();
    }, {capture: true, signal});
    document.addEventListener("focusin", event => {
      if (pinned && event.target !== field && event.target !== trigger && event.target !== button &&
          !note.contains(event.target)) close();
    }, {signal});
    document.addEventListener("scroll", event => {
      if (event.target === beside && !button.matches(":focus-visible") && !trigger.matches(":focus-visible")) close();
      else position();
    }, {capture: true, passive: true, signal});
    window.addEventListener("resize", position, {signal});
    window.visualViewport?.addEventListener("resize", position, {signal});
    window.visualViewport?.addEventListener("scroll", position, {signal});
    window.addEventListener("popstate", close, {signal});
    window.addEventListener("pagehide", close, {signal});
    observer = new MutationObserver(position);
    observer.observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ["hidden", "open"]});
    if (trigger) {
      // A top-layer note can remain visible after its row scrolls out of a list.
      visibility = new IntersectionObserver(([entry]) => {
        if (entry.intersectionRatio < 0.99) close();
      }, {threshold: 0.99});
      visibility.observe(button);
    }
    position();
  }
  function dismissTransient() {
    clearTimeout(timer);
    if (closeActiveHelp !== close) return;
    timer = setTimeout(() => {
      if (closeActiveHelp === close && !pinned && document.activeElement !== button &&
          !button.matches(":hover") && !note.matches(":hover") && !trigger?.matches(":hover, :focus-visible")) close();
    }, 100);
  }
  function preview(control) {
    bindHover(control, () => {
      if (!beside || getComputedStyle(beside).overflowY !== "visible") show();
    });
    control.addEventListener("pointerleave", dismissTransient);
  }
  button.addEventListener("focus", show);
  button.addEventListener("blur", dismissTransient);
  preview(button);
  // The field can lie between the help button and the note.
  for (const part of [field, note].filter(Boolean)) {
    part.addEventListener("pointerenter", () => clearTimeout(timer));
    part.addEventListener("pointerleave", dismissTransient);
  }
  button.addEventListener("click", () => {
    if (pinned) close();
    else { pinned = true; show(); }
  });
  if (trigger) {
    trigger.addEventListener("focus", () => { if (trigger.matches(":focus-visible")) show(); });
    trigger.addEventListener("blur", dismissTransient);
    preview(trigger);
    trigger.addEventListener("click", close);
  }
}

export function addFieldHelp(label, field, text) {
  const heading = element("div", "", "field-heading");
  const note = element("p", text, "field-help");
  note.id = field.id + "-help";
  const button = element("button", "", "field-help-toggle");
  button.type = "button";
  const icon = element("span", "?");
  icon.setAttribute("aria-hidden", "true");
  button.append(icon, element("span", "Help for " + label.textContent, "visually-hidden"));
  label.replaceWith(heading);
  heading.append(label, button);
  field.after(note);
  bindTooltip(button, note, {field});
}

// A navigation inside a mounted iframe would create a browser history entry of its own.
export function setPreview(id, path = null) {
  const frame = $(id);
  frame.hidden = !path;
  if (frame.getAttribute("src") === path) return;
  const parent = frame.parentNode, next = frame.nextSibling;
  if (parent) frame.remove();
  if (path) frame.setAttribute("src", path);
  else frame.removeAttribute("src");
  if (parent) parent.insertBefore(frame, next);
}
