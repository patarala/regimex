import {$, element} from "./ui.js";
import {duration} from "./training-performance.js";

function estimateText(estimate) {
  const count = estimate.matching_runs;
  if (count === 1) return "One matching fit took " + duration(estimate.median_seconds) + ".";
  const range = [estimate.minimum_seconds, estimate.maximum_seconds].map(duration);
  return "Median fit time " + duration(estimate.median_seconds) + " across " + count + " matching runs" +
    (range[0] === range[1] ? "." : " (" + range.join("–") + ").");
}

function estimateRows({api_build_id, items, other_worker_builds = {}}, count) {
  const builds = [[api_build_id, items], ...Object.entries(other_worker_builds)];
  if (builds.some(([, rows]) => !Array.isArray(rows) || rows.length !== count))
    throw new Error("The service returned an incomplete estimate.");
  const rows = items.flatMap((_, index) => {
    const prefix = count > 1 ? "Run " + (index + 1) + " · " : "";
    const matches = builds.filter(([, group]) => group[index].matching_runs);
    if (!matches.length) return element("p", prefix + "No matching completed runs.");
    const lines = matches.map(([build, group]) => element("p", prefix +
      (build ? "Worker build " + build + " · " : "") + estimateText(group[index])));
    if (lines.length <= 2) return lines;
    const more = element("details");
    more.append(element("summary", prefix + "More worker builds (" + (lines.length - 2) + ")"),
      ...lines.slice(2));
    return [lines[0], lines[1], more];
  });
  if (!api_build_id)
    rows.push(element("p", "This API only reports fits from workers on its own build."));
  else if (builds.length > 1)
    rows.push(element("p", "The API runs " + api_build_id + ". The next worker build may differ."));
  return rows;
}

export function createFitEstimate({session, body, onError}) {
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
    let raw;
    try { raw = body(); }
    catch (error) { reset(); onError(error); return; }
    const controller = active = new AbortController();
    button.disabled = true;
    result.hidden = false;
    result.classList.remove("error");
    result.textContent = "Checking previous fits…";
    try {
      const runs = JSON.parse(raw).runs;
      const request = runs ? raw : '{"runs":[' + raw + ']}';
      const estimates = await session.json("/api/v1/training-estimates", {
        method: "POST", body: request, signal: controller.signal,
      });
      if (active !== controller) return;
      result.replaceChildren(...estimateRows(estimates, runs?.length ?? 1));
    } catch (error) {
      if (active === controller) {
        result.classList.add("error");
        result.textContent = "Could not estimate fit time. " + error.message;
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
