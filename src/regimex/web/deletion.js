import {$, notice} from "./ui.js";
import {closeDialog, openDialog} from "./dialog.js";
import {bytes} from "./storage.js";
import {shortRecordId} from "./record-id.js";

const PAGE_SIZE = 20;
const ROOT = "/api/v1/deletions";
const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i;
const count = n => Number.isSafeInteger(n) && n >= 0;
const targets = {
  analysis: {label: "Analysis", title: "Delete analysis", path: id => `analyses/${id}`},
  experiment: {label: "Experiment", title: "Delete experiment", path: id => `experiments/${id}`},
  model_weights: {label: "Model weights", title: "Delete model weights", path: id => `training-runs/${id}/weights`},
};

function describeTarget(target) {
  return target.title && target.title !== target.id ? `${target.title} · ${target.id}` : target.id;
}

function counts(value) {
  if (value.target_kind === "model_weights") return "model weights";
  return [
    value.experiment_count ? `${value.experiment_count} ${value.experiment_count === 1 ? "experiment" : "experiments"}` : "",
    value.analysis_count ? `${value.analysis_count} ${value.analysis_count === 1 ? "analysis" : "analyses"}` : "",
  ].filter(Boolean).join(" and ");
}

export function createDeletion({session, onApplied}) {
  const dialog = $("deletion-dialog");
  let selection = null;
  let listRequest = 0;
  let expiryTimer;
  let offset = 0;
  let hasMore = false;

  function current(value) {
    return session.value && value === selection && value.epoch === session.epoch;
  }

  function close() {
    clearTimeout(expiryTimer);
    selection = null;
    closeDialog(dialog);
  }

  function reset() {
    close();
    listRequest++;
    offset = 0;
    hasMore = false;
    $("pending-deletions").hidden = true;
    $("pending-deletions").open = false;
    $("pending-deletion-list").replaceChildren();
    $("pending-deletion-status").textContent = "";
    $("deletion-summary").textContent = $("deletion-storage").textContent = "";
    $("deletion-blockers").replaceChildren();
    $("deletion-status").textContent = "";
  }

  function setPending(value, operation = null) {
    value.pending = operation;
    $("deletion-confirm").disabled = Boolean(operation);
    $("deletion-refresh").disabled = Boolean(operation);
    $("deletion-cancel").disabled = operation === "delete";
  }

  function start(target) {
    close();
    const value = {target, epoch: session.epoch, plan: null, receipt: null,
      pending: null, confirmed: false, uncertain: false};
    selection = value;
    $("deletion-title").textContent = targets[target.kind].title;
    $("deletion-summary").textContent = describeTarget(target);
    $("deletion-storage").hidden = true;
    $("deletion-blockers").hidden = true;
    $("deletion-blockers").replaceChildren();
    $("deletion-warning").hidden = true;
    $("deletion-archive-option").hidden = true;
    $("deletion-archive-run").checked = false;
    $("deletion-status").textContent = "Loading deletion preview…";
    $("deletion-confirm").textContent = "Delete";
    $("deletion-confirm").hidden = false;
    $("deletion-confirm").disabled = true;
    $("deletion-refresh").hidden = true;
    $("deletion-cancel").textContent = "Cancel";
    $("deletion-cancel").disabled = false;
    openDialog(dialog);
    return value;
  }

  function renderPlan(value) {
    const plan = value.plan;
    const weights = plan.target_kind === "model_weights";
    $("deletion-summary").textContent = describeTarget(value.target) + (weights ? "" : ` · ${counts(plan)}`);
    $("deletion-storage").hidden = false;
    $("deletion-storage").textContent = plan.object_count
      ? `${bytes(plan.size_bytes)} will be released after the stored files are removed.`
      : "There are no stored files to remove.";
    const list = $("deletion-blockers");
    list.replaceChildren(...plan.blockers.map((blocker) => {
      const item = document.createElement("li");
      item.textContent = blocker.message;
      return item;
    }));
    list.hidden = plan.blockers.length === 0;
    $("deletion-warning").textContent = weights
      ? "Deleting the weights is permanent. You can still view training metrics and saved evaluations, but you cannot use this model again."
      : "This cannot be undone. Download anything you want to keep first.";
    $("deletion-warning").hidden = plan.blockers.length > 0;
    $("deletion-archive-option").hidden = !weights || value.target.archived || plan.blockers.length > 0;
    $("deletion-status").textContent = plan.blockers.length && !weights ? "Resolve these dependencies before deleting." : "";
    $("deletion-confirm").textContent = "Delete";
    $("deletion-confirm").disabled = plan.blockers.length > 0;
    $("deletion-refresh").hidden = plan.blockers.length === 0;
  }

  function showExpiry(value) {
    if (!current(value) || !value.plan || value.confirmed) return;
    const remaining = Date.parse(value.plan.expires_at) - Date.now();
    if (remaining > 0) {
      expiryTimer = setTimeout(() => showExpiry(value), Math.min(remaining, 2147483647));
      return;
    }
    const focused = document.activeElement === $("deletion-confirm");
    $("deletion-confirm").disabled = true;
    $("deletion-refresh").hidden = false;
    $("deletion-status").textContent = "This preview has expired. Refresh it before deleting.";
    if (focused) $("deletion-refresh").focus();
  }

  async function preview(value) {
    if (!current(value) || value.pending || value.confirmed) return;
    clearTimeout(expiryTimer);
    value.plan = null;
    setPending(value, "preview");
    $("deletion-archive-option").hidden = true;
    $("deletion-archive-run").checked = false;
    $("deletion-blockers").replaceChildren();
    $("deletion-blockers").hidden = $("deletion-storage").hidden = true;
    $("deletion-status").textContent = "Loading deletion preview…";
    $("deletion-warning").hidden = true;
    try {
      const path = targets[value.target.kind].path(encodeURIComponent(value.target.id));
      const plan = await session.json(`/api/v1/${path}/deletion-preview`, {method: "POST"});
      if (!current(value)) return;
      if (plan.target_id !== value.target.id || plan.target_kind !== value.target.kind)
        throw new Error("The preview describes a different resource. Refresh the preview.");
      if (!uuid.test(plan.plan_id) || !/^[0-9a-f]{64}$/.test(plan.sha256) || !Number.isFinite(Date.parse(plan.expires_at)) ||
          !["size_bytes", "experiment_count", "analysis_count", "object_count"].every(key => count(plan[key])) ||
          !Array.isArray(plan.blockers) || plan.blockers.some(item => typeof item?.message !== "string" || !item.message.trim()))
        throw new Error("The deletion preview is incomplete. Refresh the preview.");
      value.plan = plan;
      setPending(value);
      renderPlan(value);
      showExpiry(value);
    } catch (error) {
      if (!current(value)) return;
      setPending(value);
      $("deletion-confirm").disabled = true;
      $("deletion-refresh").hidden = false;
      $("deletion-status").textContent = error.message;
    }
  }

  function verifyReceipt(value, receipt) {
    if (value.plan.plan_id !== receipt.deletion_id || value.target.id !== receipt.target_id ||
        value.target.kind !== receipt.target_kind || !["completed", "pending"].includes(receipt.state) ||
        !["reclaimed_bytes", "pending_bytes", "pending_objects", "experiment_count", "analysis_count"].every(key => count(receipt[key])) ||
        (receipt.state === "completed" && (receipt.pending_bytes !== 0 || receipt.pending_objects !== 0)) ||
        (value.plan.analysis_count != null && receipt.analysis_count !== value.plan.analysis_count) ||
        (value.plan.experiment_count != null && receipt.experiment_count !== value.plan.experiment_count) ||
        !/^[0-9a-f]{64}$/.test(receipt.sha256) || (value.plan.sha256 && receipt.sha256 !== value.plan.sha256))
      throw new Error("The service did not confirm this deletion. Check its status.");
  }

  function received(value, receipt) {
    verifyReceipt(value, receipt);
    const last = value.receipt;
    value.plan = {...value.plan, sha256: receipt.sha256};
    value.receipt = receipt;
    value.uncertain = false;
    setPending(value);
    if (!last || last.state !== receipt.state || last.pending_bytes !== receipt.pending_bytes ||
        last.pending_objects !== receipt.pending_objects)
      onApplied(value.target, receipt);
    const refreshed = load();
    if (receipt.state === "completed") {
      if (value.viewReceipt) {
        $("deletion-title").textContent = "Deletion complete";
        $("deletion-summary").textContent = describeTarget(value.target);
        $("deletion-storage").hidden = false;
        $("deletion-storage").textContent = `${bytes(receipt.reclaimed_bytes)} released.`;
        $("deletion-status").textContent = "";
        $("deletion-confirm").hidden = true;
        $("deletion-cancel").textContent = "Close";
        return;
      }
      close();
      void refreshed.then(() => {
        if (session.epoch !== value.epoch || !document.body || document.activeElement !== document.body) return;
        const heading = [$("training-detail-title"), $("history-title")].find(node => node.getClientRects().length);
        heading?.focus({preventScroll: true});
      });
      notice(`Deleted ${counts(receipt)}.${receipt.reclaimed_bytes ? ` Released ${bytes(receipt.reclaimed_bytes)}.` : ""}`);
      return;
    }
    $("deletion-title").textContent = "Deletion needs cleanup";
    const weights = receipt.target_kind === "model_weights";
    const outcome = weights ? "Model weights are unavailable. The training run is still saved."
      : `${counts(receipt)} removed from history.`;
    $("deletion-summary").textContent = `${describeTarget(value.target)} · ${outcome}`;
    $("deletion-storage").hidden = false;
    $("deletion-storage").textContent = weights ? `${bytes(receipt.pending_bytes)} waiting for cleanup.`
      : `${bytes(receipt.pending_bytes)} still counts toward your storage limit.`;
    $("deletion-blockers").hidden = true;
    $("deletion-warning").hidden = true;
    $("deletion-status").textContent = receipt.failure || (receipt.pending_objects ? "Some files could not be removed. Retry cleanup to finish."
      : "Files have been removed. Retry cleanup to finalize the receipt.");
    $("deletion-confirm").textContent = "Retry cleanup";
    $("deletion-confirm").disabled = false;
    $("deletion-refresh").hidden = true;
    $("deletion-cancel").textContent = "Close";
  }

  async function check(value) {
    setPending(value, "check");
    $("deletion-status").textContent = "Checking deletion status…";
    try {
      const receipt = await session.json(`${ROOT}/${value.plan.plan_id}`);
      if (current(value)) received(value, receipt);
    } catch (error) {
      if (!current(value)) return;
      setPending(value);
      if (error.status === 404 && value.reviewingExisting) {
        $("deletion-confirm").hidden = true;
        $("deletion-cancel").textContent = "Close";
        $("deletion-status").textContent = "This deletion receipt is no longer available. Refresh pending deletions to see the current list.";
      } else if (error.status === 404) {
        value.confirmed = value.uncertain = false;
        $("deletion-confirm").disabled = true;
        $("deletion-refresh").hidden = false;
        $("deletion-status").textContent = "Deletion was not recorded. Refresh the preview before trying again.";
      } else {
        $("deletion-status").textContent = error.message;
        $("deletion-confirm").textContent = "Check deletion";
      }
    }
  }

  async function confirm() {
    const value = selection;
    if (!value || !current(value) || value.pending || !value.plan || $("deletion-confirm").disabled) return;
    if (value.uncertain) return check(value);
    if (!value.confirmed && value.plan.blockers?.length) return;
    if (!value.confirmed && Date.parse(value.plan.expires_at) <= Date.now()) {
      $("deletion-confirm").disabled = true;
      $("deletion-refresh").hidden = false;
      $("deletion-status").textContent = "This preview has expired. Refresh it before deleting.";
      return;
    }
    const body = {sha256: value.plan.sha256};
    if (!value.confirmed && !$("deletion-archive-option").hidden && $("deletion-archive-run").checked)
      body.archive_run = true;
    $("deletion-archive-option").hidden = true;
    clearTimeout(expiryTimer);
    value.confirmed = true;
    setPending(value, "delete");
    $("deletion-status").textContent = "Deleting…";
    try {
      const receipt = await session.json(`${ROOT}/${value.plan.plan_id}`, {method: "POST", body});
      if (current(value)) received(value, receipt);
      else if (session.value && session.epoch === value.epoch) {
        verifyReceipt(value, receipt);
        onApplied(value.target, receipt);
        void load();
      }
    } catch (error) {
      if (!current(value)) {
        if (session.value && session.epoch === value.epoch) void load();
        return;
      }
      setPending(value);
      value.uncertain = true;
      $("deletion-confirm").textContent = "Check deletion";
      $("deletion-refresh").hidden = true;
      $("deletion-cancel").textContent = "Close";
      $("deletion-status").textContent = `${error.message} Check deletion status before trying again.`;
      void load();
    }
  }

  async function open(kind, id, title = "", {archived = false} = {}) {
    if (!session.value) return;
    return preview(start({kind, id, title, archived}));
  }

  async function showReceipt(kind, id, deletionId, title, viewCompleted = true) {
    if (!session.value) return;
    const value = start({kind, id, title});
    value.plan = {plan_id: deletionId};
    value.confirmed = value.uncertain = true;
    value.reviewingExisting = true;
    value.viewReceipt = viewCompleted;
    return check(value);
  }

  async function load(page = offset, read = session.json, fallback = Math.max(0, page - PAGE_SIZE)) {
    if (!session.value) return;
    const epoch = session.epoch;
    const request = ++listRequest;
    const active = () => session.value && epoch === session.epoch && request === listRequest;
    $("pending-deletions-previous").disabled = $("pending-deletions-next").disabled = true;
    try {
      const data = await read(`${ROOT}?limit=${PAGE_SIZE + 1}&offset=${page}`);
      if (!active()) return;
      if (!Array.isArray(data?.items) || data.items.length > PAGE_SIZE + 1 ||
          (data.offset != null && data.offset !== page) ||
          data.items.some(item => !item || !Object.hasOwn(targets, item.target_kind) ||
            !uuid.test(item.target_id) || !uuid.test(item.deletion_id) || !count(item.pending_bytes) || item.state !== "pending") ||
          new Set(data.items.map(item => item.deletion_id)).size !== data.items.length)
        throw new Error("The service returned an inconsistent list of pending deletions.");
      if (page && !data.items.length) return load(fallback, session.json, 0);
      offset = page;
      hasMore = data.items.length > PAGE_SIZE;
      const items = data.items.slice(0, PAGE_SIZE);
      $("pending-deletions").hidden = !items.length && page === 0;
      $("pending-deletion-status").textContent = items.length ? "" : "No pending deletions on this page.";
      const list = $("pending-deletion-list");
      const focused = list.contains(document.activeElement) && document.activeElement?.dataset.deletionId;
      list.replaceChildren(...items.map((receipt) => {
        const row = document.createElement("li");
        const button = document.createElement("button");
        button.type = "button";
        button.dataset.deletionId = receipt.deletion_id;
        button.className = "quiet";
        const peers = items.filter(other => other.target_kind === receipt.target_kind);
        const id = shortRecordId(receipt.target_id, peers.map(other => other.target_id));
        button.textContent = `${targets[receipt.target_kind].label} ${id} · ${bytes(receipt.pending_bytes)} pending`;
        button.title = receipt.target_id;
        button.setAttribute("aria-label", `${button.textContent}. ${receipt.target_id}`);
        button.addEventListener("click", () => {
          if (session.value && epoch === session.epoch)
            return showReceipt(receipt.target_kind, receipt.target_id, receipt.deletion_id, "", false);
        });
        row.append(button);
        return row;
      }));
      if (focused && items.length) {
        const replacement = [...list.children].find(row => row.children[0].dataset.deletionId === focused);
        (replacement?.children[0] || $("pending-deletions-refresh")).focus({preventScroll: true});
      }
    } catch (error) {
      if (active()) {
        if (error.status === 403 || error.status === 404) {
          $("pending-deletion-list").replaceChildren();
          offset = 0;
          hasMore = false;
        }
        $("pending-deletions").hidden = false;
        $("pending-deletion-status").textContent = error.message;
      }
    } finally {
      if (active()) {
        $("pending-deletions-previous").hidden = offset === 0;
        $("pending-deletions-next").hidden = !hasMore;
        $("pending-deletions-previous").disabled = offset === 0;
        $("pending-deletions-next").disabled = !hasMore;
      }
    }
  }

  $("deletion-confirm").addEventListener("click", confirm);
  $("deletion-refresh").addEventListener("click", () => selection && preview(selection));
  function dismiss() {
    if (selection?.pending !== "delete") close();
  }
  $("deletion-cancel").addEventListener("click", dismiss);
  dialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    dismiss();
  });
  $("pending-deletions-refresh").addEventListener("click", () => { void load(); });
  $("pending-deletions-previous").addEventListener("click", () => { void load(Math.max(0, offset - PAGE_SIZE)); });
  $("pending-deletions-next").addEventListener("click", () => { void load(offset + PAGE_SIZE); });
  return {open, showReceipt, close, reset, load};
}
