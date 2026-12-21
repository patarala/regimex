import {$, element} from "./ui.js";

function estimateText(estimate, duration) {
  const count = estimate.matching_runs;
  if (!count) return "No matching completed runs.";
  if (count === 1) return "One matching fit took " + duration(estimate.median_seconds) + ".";
  const range = [estimate.minimum_seconds, estimate.maximum_seconds].map(duration);
  return "Median fit time " + duration(estimate.median_seconds) + " across " + count + " matching runs" +
    (range[0] === range[1] ? "." : " (" + range.join("–") + ").");
}

export function createFitEstimate({session, duration, body, onError}) {
  const button = $("training-estimate"), result = $("training-estimate-result");
  let active = null, locked = false;
  function reset() {
    active?.abort();
    active = null;
    result.hidden = true;
    result.replaceChildren();
    button.disabled = locked;
  }
  for (const event of ["input", "change"]) $("training-form").addEventListener(event, reset);
  button.addEventListener("click", async () => {
    if (button.disabled || !$("training-form").reportValidity()) return;
    const controller = active = new AbortController();
    button.disabled = true;
    try {
      const raw = body(), runs = JSON.parse(raw).runs;
      const request = runs ? raw : '{"runs":[' + raw + ']}';
      result.hidden = false;
      result.textContent = "Checking previous fits…";
      const {items} = await session.json("/api/v1/training-estimates", {
        method: "POST", body: request, signal: controller.signal,
      });
      if (active !== controller) return;
      if (!Array.isArray(items) || items.length !== (runs?.length ?? 1))
        throw new Error("The service returned an incomplete estimate.");
      result.replaceChildren(...items.map((item, index) =>
        element("p", (runs ? "Run " + (index + 1) + " · " : "") + estimateText(item, duration))));
    } catch (error) {
      if (active === controller) {
        result.hidden = true;
        onError(error);
      }
    } finally {
      if (active === controller) {
        active = null;
        button.disabled = locked;
      }
    }
  });
  return {reset, setLocked(value) {
    locked = value;
    button.disabled = locked || active !== null;
  }};
}
