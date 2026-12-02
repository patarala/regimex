import {$, option, shortDate} from "./ui.js";

export function createTrainingAttempts(session, charts) {
  const panel = $("training-attempts"), select = $("training-attempt");
  const description = $("training-attempt-summary"), retry = $("training-attempt-retry");
  let choseAttempt = false;
  let current = null, saved = [], chosen = null, context = null, request = null;

  function draw() {
    const attempt = saved.find(row => row.attempt === chosen);
    $("training-metrics").toggleAttribute("data-attempt-preview", Boolean(attempt));
    if (attempt) {
      const shown = Object.values(attempt.history).reduce((sum, rows) => sum + rows.length, 0);
      const points = !attempt.recorded_points ? "No measurements were recorded." : shown < attempt.recorded_points
        ? `Showing ${shown} of ${attempt.recorded_points} measurements.`
        : `${shown} measurement${shown === 1 ? "" : "s"} recorded.`;
      description.textContent = [shortDate(attempt.ended_at), attempt.failure?.message, points].filter(Boolean).join(" · ");
      description.hidden = false;
      if (shown) charts.show(attempt.history, null, context.policy, null, shown < attempt.recorded_points);
      else charts.clear();
    } else {
      description.hidden = true;
      if (current) charts.show(...current);
      else charts.clear();
    }
  }

  function reset() {
    request?.abort();
    request = context = current = chosen = null;
    saved = [];
    choseAttempt = false;
    retry.hidden = description.hidden = panel.hidden = true;
    select.replaceChildren();
    $("training-metrics").removeAttribute("data-attempt-preview");
    charts.clear();
  }

  async function load(state) {
    request?.abort();
    const controller = new AbortController();
    request = controller;
    retry.hidden = true;
    try {
      const rows = await session.json(state.path, {signal: controller.signal});
      if (context !== state || controller.signal.aborted) return;
      if (!Array.isArray(rows) || new Set(rows.map(row => row.attempt)).size !== rows.length ||
          rows.some(row => !Number.isSafeInteger(row.attempt) || row.attempt < 1 || row.attempt > state.attempt ||
            !["failed", "cancelled", "retry"].includes(row.outcome) ||
            !Number.isSafeInteger(row.recorded_points) || row.recorded_points < 0 ||
            !row.history || Array.isArray(row.history) || typeof row.history !== "object" ||
            Object.values(row.history).some(points => !Array.isArray(points)) ||
            Object.values(row.history).reduce((total, points) => total + points.length, 0) > row.recorded_points))
        throw new Error("The service returned an inconsistent attempt history.");
      saved = rows;
      if (!saved.length) {
        chosen = null;
        choseAttempt = false;
        select.replaceChildren();
        panel.hidden = true;
        draw();
        return;
      }
      const labels = {failed: "Failed", cancelled: "Cancelled", retry: "Retried"};
      const options = saved.map(row => option(String(row.attempt), `Attempt ${row.attempt} · ${labels[row.outcome]}`));
      if (state.hasCurrent) options.unshift(option("", state.success ? "Completed fit" : "Current attempt"));
      if (!choseAttempt || !saved.some(row => row.attempt === chosen))
        chosen = state.hasCurrent ? null : saved[0].attempt;
      $("training-attempt-label").hidden = false;
      select.replaceChildren(...options);
      select.value = String(chosen ?? "");
      select.disabled = options.length === 1;
      panel.hidden = false;
      draw();
    } catch (error) {
      if (context !== state || controller.signal.aborted) return;
      if (error.status === 403 || error.status === 404) {
        saved = [];
        chosen = null;
        choseAttempt = false;
        select.replaceChildren();
        draw();
      }
      $("training-attempt-label").hidden = !saved.length;
      panel.hidden = retry.hidden = description.hidden = false;
      description.textContent = "Could not load previous attempts. " + error.message;
    }
  }

  function follow(path, job, policy) {
    if (!job.attempt) return;
    const hasCurrent = ["running", "cancel_requested", "succeeded"].includes(job.state);
    if (job.attempt === 1 && hasCurrent) return;
    const key = [path, job.attempt, hasCurrent, job.state === "succeeded"].join("/");
    if (context?.key === key) return;
    context = {key, path, attempt: job.attempt, hasCurrent, policy, success: job.state === "succeeded"};
    void load(context);
  }

  select.addEventListener("change", () => {
    choseAttempt = Boolean(select.value);
    chosen = select.value ? Number(select.value) : null;
    draw();
  });
  retry.addEventListener("click", () => { if (context) void load(context); });
  return {follow, reset,
    show(...args) { current = args; if (chosen === null) charts.show(...args); },
    clear() { current = null; if (chosen === null) charts.clear(); },
  };
}
