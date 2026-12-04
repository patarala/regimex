import {$, element} from "./ui.js";
import {isTransientRequestError, retryWait} from "./request-retry.js";
import {createSubmissionStore} from "./submission-store.js";

export function createAnalysisSubmissions({session, resume, onForget, isBusy, belongsToBatch}) {
  const store = createSubmissionStore("regimex.analysis-submissions.v1.", item => {
    try {
      const body = JSON.parse(item.body);
      return typeof item.key === "string" && typeof item.label === "string" &&
        typeof item.batch === "boolean" && typeof body.snapshot_id === "string" &&
        typeof body.model_version_id === "string";
    } catch { return false; }
  });
  function render() {
    const panel = $("analysis-unconfirmed"), owner = session.value?.principal.owner_id;
    const inFlight = owner && store.inFlight(session.value);
    const records = owner ? store.entries(owner).filter(item => !inFlight.has(item.key) && !belongsToBatch(item.key)) : [];
    panel.hidden = !records.length;
    panel.replaceChildren();
    if (!records.length) return;
    const workspace = session.epoch;
    let hint = "Resume an unconfirmed request to open the analysis or submit it if the service never received it.";
    if (!store.persistsOnReload(owner)) hint += " Tab storage is unavailable. Resume before reloading.";
    panel.append(element("p", hint, "hint"));
    for (const record of records) {
      const {snapshot_id, model_version_id} = JSON.parse(record.body);
      const label = (record.label || snapshot_id) + " · " + (model_version_id === "active" ? "Active model" : model_version_id);
      const actions = element("div", "", "actions");
      const retry = element("button", "Resume analysis · " + label, "quiet");
      const forget = element("button", "Forget request", "quiet");
      retry.type = forget.type = "button";
      retry.disabled = forget.disabled = isBusy();
      retry.title = forget.title = snapshot_id;
      forget.setAttribute("aria-label", "Forget request for " + label);
      retry.addEventListener("click", () => resume({snapshotId: snapshot_id, model: model_version_id,
        key: record.key, label: record.label, workspace}));
      forget.addEventListener("click", () => {
        if (workspace !== session.epoch || isBusy() ||
            !window.confirm("Forget this request in this tab? Any analysis already accepted will still appear in Experiments.")) return;
        store.confirm(owner, record.key);
        onForget(record.key);
        render();
      });
      actions.append(retry, forget);
      panel.append(actions);
    }
  }
  async function request(submission) {
    const {snapshotId, model, key, label = "", batch = false} = submission;
    const account = session.value, owner = account.principal.owner_id;
    const inFlight = store.inFlight(account);
    const body = JSON.stringify({snapshot_id: snapshotId, model_version_id: model});
    const records = store.entries(owner);
    // Two files in a batch can refer to the same snapshot. Each row owns its key.
    let record = records.find(item => item.key === key);
    if (!record && !batch) record = records.find(item => !item.batch && item.body === body);
    if (!record) {
      record = {key, body, label, batch};
      store.add(owner, record);
    }
    submission.key = record.key;
    const wait = record.retryAt - Date.now();
    if (Number.isSafeInteger(wait) && wait > 0 && wait <= 2147483647)
      throw Object.assign(new Error(`The service asked this request to wait. Retry in ${retryWait(wait)}.`), {retryAfter: wait});
    inFlight.add(record.key);
    render();
    try {
      const accepted = await session.json("/api/v1/analyses", {
        method: "POST", body: record.body, headers: {"Idempotency-Key": record.key},
      });
      if (!accepted?.analysis_id ||
          (accepted.snapshot_id != null && accepted.snapshot_id !== snapshotId) ||
          (accepted.job?.resource_id != null && accepted.job.resource_id !== accepted.analysis_id) ||
          (model !== "active" && accepted.job?.model?.model_version_id != null &&
            accepted.job.model.model_version_id !== model))
        throw new Error("The service did not confirm the analysis.");
      if (record.batch && model === "active" &&
          (!accepted.job?.model?.model_version_id || accepted.job.model.model_version_id === "active"))
        throw new Error("The service did not confirm the batch model. Resume to check the first analysis.");
      store.confirm(owner, record.key);
      return accepted;
    } catch (error) {
      if (error.retryAfter) store.defer(owner, record, error.retryAfter);
      else if (!isTransientRequestError(error) && error.status !== 401) store.confirm(owner, record.key);
      throw error;
    } finally {
      inFlight.delete(record.key);
      if (account === session.value) render();
    }
  }
  return {request, render};
}
