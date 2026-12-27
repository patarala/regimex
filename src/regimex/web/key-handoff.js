import {$} from "./ui.js";

// The issue response is the only copy of the secret. Keep it in the password
// field while the administrator switches tabs or refreshes the same connection.
export function createKeyHandoff(enabled) {
  const panel = $("connection-secret"), input = $("connection-secret-value");
  const create = $("connection-key-details"), reveal = $("connection-secret-reveal");
  const copy = $("connection-secret-copy"), status = $("connection-copy-status");
  let tokenId = null;

  function sync() {
    create.hidden = !enabled() || tokenId !== null;
    panel.hidden = tokenId === null;
  }

  function show({key, token}) {
    tokenId = key.token_id;
    $("connection-secret-label").textContent = "New service key · " + key.name;
    $("connection-issued-id").textContent = "Key ID " + tokenId;
    input.value = token;
    create.open = false;
    sync();
    copy.focus();
  }

  function clear() {
    tokenId = null;
    input.value = "";
    input.type = "password";
    reveal.textContent = "Show key";
    $("connection-secret-label").textContent = "New service key";
    $("connection-issued-id").textContent = status.textContent = "";
    sync();
  }

  $("connection-secret-clear").addEventListener("click", () => {
    clear();
    (enabled() ? $("connection-key-summary") : $("connection-toggle")).focus();
  });
  reveal.addEventListener("click", () => {
    const visible = input.type === "password";
    input.type = visible ? "text" : "password";
    reveal.textContent = visible ? "Hide key" : "Show key";
    status.textContent = "";
    if (visible) {
      input.focus();
      input.select();
    }
  });
  copy.addEventListener("click", async () => {
    const issued = tokenId;
    if (!issued) return;
    try {
      await navigator.clipboard.writeText(input.value);
      if (issued === tokenId) status.textContent = "Key copied.";
    } catch {
      if (issued !== tokenId) return;
      if (input.type === "password") {
        status.textContent = "Clipboard unavailable. Choose Show key, then copy the selected text.";
      } else {
        input.focus();
        input.select();
        status.textContent = "Clipboard unavailable. Copy the selected text.";
      }
    }
  });

  return {get tokenId() { return tokenId; }, show, clear, sync};
}
