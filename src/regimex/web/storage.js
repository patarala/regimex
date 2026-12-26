import {$} from "./ui.js";

export function bytes(value) {
  if (!Number.isFinite(value) || value < 0) return "Unavailable";
  if (value < 1024) return `${value} B`;
  const units = ["KiB", "MiB", "GiB", "TiB"];
  let size = value / 1024;
  let index = 0;
  while (size >= 1024 && index < units.length - 1) {
    size /= 1024;
    index++;
  }
  return `${size.toLocaleString(undefined, {maximumFractionDigits: 1})} ${units[index]}`;
}

export function clearStorage(prefix) {
  const status = $(`${prefix}-status`);
  status.hidden = true;
  delete status.dataset.full;
  for (const name of ["usage", "available", "reserved"])
    $(`${prefix}-${name}`).textContent = "";
  $(`${prefix}-reserved`).hidden = true;
}

function validUsage(usage) {
  if (!usage) return false;
  const {used_bytes, reserved_bytes, limit_bytes, available_bytes} = usage;
  const values = [used_bytes, reserved_bytes, limit_bytes, available_bytes];
  return values.every(value => Number.isSafeInteger(value) && value >= 0)
    && limit_bytes > 0
    && available_bytes === Math.max(0, limit_bytes - used_bytes - reserved_bytes);
}

export function renderStorage(prefix, usage) {
  if (!validUsage(usage)) return storageError(prefix);
  const {used_bytes, reserved_bytes, limit_bytes, available_bytes} = usage;
  const status = $(`${prefix}-status`);
  status.hidden = false;
  if (available_bytes === 0) status.dataset.full = "";
  else delete status.dataset.full;
  $(`${prefix}-usage`).textContent =
    `Storage: ${bytes(used_bytes + reserved_bytes)} of ${bytes(limit_bytes)}`;
  const available = $(`${prefix}-available`);
  if (available_bytes > 0) {
    available.textContent = `(${bytes(available_bytes)} available)`;
  } else {
    available.textContent = prefix === "connection-storage"
      ? "Storage limit reached. Review the shared quota for this connection."
      : "Storage limit reached. Delete unneeded experiments or contact your administrator.";
  }
  const reserved = $(`${prefix}-reserved`);
  reserved.hidden = reserved_bytes === 0;
  reserved.textContent = reserved.hidden ? ""
    : `${bytes(used_bytes)} saved · ${bytes(reserved_bytes)} reserved for uploads or cleanup.`;
}

export function storageError(prefix) {
  clearStorage(prefix);
  $(`${prefix}-status`).hidden = false;
  $(`${prefix}-usage`).textContent = "Storage usage unavailable.";
  $(`${prefix}-available`).textContent = "Refresh to try again.";
}

export function createStorage({session}) {
  let request = 0;

  function reset() {
    request++;
    clearStorage("storage");
  }

  async function load(read = session.json) {
    if (!session.value) return;
    const epoch = session.epoch;
    const serial = ++request;
    const current = () => session.value && epoch === session.epoch && serial === request;
    try {
      const usage = await read("/api/v1/storage");
      if (current()) renderStorage("storage", usage);
    } catch {
      if (current()) storageError("storage");
    }
  }

  return {load, reset};
}
