// Opaque report frames can each have a separate HTTP cache. Fetch the public
// library from the workspace and let each report verify it again before use.
let cached = null;

async function fetchLibrary(integrity) {
  const bytes = atob(integrity.slice("sha256-".length));
  const digest = Array.from(bytes, c => c.charCodeAt(0).toString(16).padStart(2, "0")).join("");
  const response = await fetch(`/assets/plotly/${digest}.js`, {
    credentials: "omit", mode: "same-origin", redirect: "error", integrity,
    signal: AbortSignal.timeout(15000),
  });
  if (!response.ok) throw new Error("Plotting library unavailable");
  return response.blob();
}

window.addEventListener("message", async event => {
  if (event.origin !== "null" || event.data?.type !== "regimex-plotly") return;
  const frame = document.getElementById("report-preview");
  if (!frame?.contentWindow || event.source !== frame.contentWindow) return;
  const {integrity} = event.data;
  const [port] = event.ports;
  if (!port || typeof integrity !== "string" || !/^sha256-[A-Za-z0-9+/]{43}=$/.test(integrity)) return;
  port.postMessage("loading");
  if (cached?.integrity !== integrity) cached = {integrity, library: fetchLibrary(integrity)};
  const entry = cached;
  try {
    port.postMessage(await entry.library);
  } catch {
    if (cached === entry) cached = null;
    port.postMessage(null);
  } finally {
    port.close();
  }
});
