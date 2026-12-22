# API workflows

On a running [Regimex installation](deployment.md#start-the-service), open
`/docs`, select **Authorize**, enter your token and use **Try it out** to send
a request. Resource paths in this guide are relative to `/api/v1`. The health
probes are at `/health/live`, `/health/ready` and `/health/models` on the same host.
Check `info.version` in `/openapi.json` for the HTTP contract. Contract 2.0
keeps the `/api/v1` base path. The [upgrade guide](changes.md) lists the
changes for clients of earlier contracts.

Catalog links carry dataset and reference-set identifiers as query parameters, including
identifiers containing slashes or other reserved characters. To resolve an identifier directly,
use `GET /catalog/datasets?dataset_id=…` or `GET /catalog/reference-sets?reference_set_id=…`.
Follow the returned `manifest_url` for the manifest. For a sealed test reference set, its
benchmark metadata URL is available in the import response's `Location` and `manifest_url` is null.
Download large training or validation annotation sets in pages using
`GET /catalog/reference-sets/annotations?reference_set_id=…&limit=20&offset=0`.
Each page is a JSON array in manifest order. Omitting both pagination parameters returns the full set.

## Authentication and request rules

Send a bearer token for API calls. The browser sends `{"token":"…"}` as JSON
to `POST /session` with the configured `Origin` to obtain an HttpOnly session
cookie. Use `GET /session` to restore a session and `DELETE /session` to sign
out. For cookie-authenticated changes, send the session's `csrf_token` in the
`X-CSRF-Token` header and include the configured `Origin`. If
`Sec-Fetch-Site` is present, use `same-origin` or `none`. Use one
authentication method per request.

On Analyses, `GET /session?include=workspace` checks the cookie once and
returns the [first four panels](#storage-and-history) in `workspace`. It
preserves the session expiry. Training and Connections use plain `GET /session`.
When the session omits `workspace`, such as after sign-in, opening Analyses
requests `GET /workspace` once. A null `workspace` means the session is valid
but the server already tried to load the panels. If the panels are unavailable,
including when `GET /workspace` returns HTTP 404, the browser keeps the
verified session open. A 401 still requires a new sign-in.
Use **Refresh** to reload the panels independently.
Wait at least `workspace_retry_after_seconds` or the time specified by
`Retry-After` when supplied.

Sessions expire 30 minutes after sign-in by default, or earlier if the parent
token expires. Revoking that token ends access on the next request. Simulator backends use a separate
[integration credential](integration.md).

Send an `Idempotency-Key` for queued job submissions and synchronous administrative
imports. A training data preparation uses the UUID in its PUT URL as its retry key. Retry with the same body and key to receive the original resource,
including the profile and model selected when the request was accepted. Reusing
that key for different content under the same owner and operation returns `409`.

When a request fails schema validation, HTTP 422 includes `error.code` set to
`invalid_data` and up to five field errors in `error.details`. For larger
responses, `error.detail_count` gives the total number of field errors.

### Job launch source

Job responses include `launch_source`. Its `channel` is `web` for a browser
session, `integration` for an integration credential, and `api` for an
ordinary bearer API request. In each case `command` is null.
The Regimex CLI identifies its submitting command
with `X-Regimex-Command: analyze` on analysis intake or
`X-Regimex-Command: submit-training` on training intake. A matching command
produces, for example, `{"channel":"cli","command":"regimex analyze"}`.
This marker supplies display metadata. Authentication and ownership still
come from the credential. An idempotent retry keeps the original source.

Verified imports made by `regimex service register-model` record that command
as the import source. Earlier jobs can omit the field or return null.
[Finding a run](cli.md#find-a-run-started-in-the-terminal)

## Manage platform connections

Administrator routes under `/admin/integrations` manage platform connections:

| Request | Result |
| --- | --- |
| `POST /admin/integrations` | Register an integration account/source |
| `GET /admin/integrations?q=desk` | Search connections by name, account, source namespace or connection ID. Omit `q` to list all connections. |
| `GET /admin/integrations/{id}` | Connection state and revision |
| `PATCH /admin/integrations/{id}` | Rename, pause or resume with `expected_revision` |
| `POST /admin/integrations/{id}/keys` | Issue a named, scoped key with an expiry; secret returned once |
| `GET /admin/integrations/{id}/keys` | Paginated key metadata, never secrets |
| `POST /admin/integrations/{id}/keys/{token_id}/revoke` | Permanently revoke a key |
| `GET /admin/integrations/{id}/events` | Paginated access-change history |
| `GET /admin/integrations/{id}/storage` | Connection-wide storage usage and limit |

Connection and training run searches use literal, case-insensitive text of up
to 128 characters. Filtering happens before `limit` and `offset`. Connection
search excludes service keys and access events.

A simulator backend can check its own key with `GET /connection`. Send the
integration bearer token alone. The response contains `source_namespace` and
`scopes`. For key rotation, capabilities and shared limits, see
[platform access](access.md).

## Analyze an export

Use `Content-Type: application/json` for the schema 2.1 export. The service
accepts one or two instruments, up to 4,096 original time bins and up to 16 MiB
of uncompressed JSON. Both the request body and the canonical stored JSON must
fit the size limit. Validation and snapshot creation return HTTP 413 when either
representation exceeds it. Save the export with `POST /snapshots` and copy its
`snapshot_id` into a `POST /analyses` request.

```json
{"snapshot_id":"SNAPSHOT_UUID","model_version_id":"active"}
```

Poll the returned analysis link. The job's `resource_id` identifies the analysis.
Use its `operation_id` for job status and cancellation. When the job succeeds,
download the saved JSON result or HTML report. To analyze the same experiment
again, submit the same snapshot ID with a new idempotency key. Choose a published
model version to pin it explicitly or use `"active"` for the version active at
acceptance.

When `result_available` is true, the individual status and a replayed submission
include `instrument_ids` in input order and `step_count`. The workspace uses
these fields to display the summary without downloading the predictions.
For older snapshots, history and jobs without results can return an empty list
and a null count. Open the individual analysis for the verified grid. An
unverifiable saved result cannot supply missing metadata and returns HTTP 409.

| Request | Result |
| --- | --- |
| `POST /validate` with export JSON | Validates without storing or running a model |
| `POST /snapshots` with export JSON | Saves an owned immutable snapshot |
| `GET /snapshots/{id}` | Snapshot metadata |
| `GET /snapshots/{id}/export` | Validated export as JSON, with its original `content_sha256`. Whitespace and property order can differ from the upload. |
| `POST /analyses` | Queues an analysis and returns `202` with polling links |
| `GET /analyses/{id}` | Analysis status and available result/report links |
| `GET /jobs/{id}` | Job state and error information |
| `POST /jobs/{id}/cancel` | Cancels queued work or prevents a running commit |
| `GET /analyses/{id}/result` | Saved JSON after success |
| `GET /analyses/{id}/report` | Self-contained HTML attachment |
| `GET /analyses/{id}/comparison?other=ANALYSIS_UUID` | Offline HTML comparison of two successful analyses |
| `GET /analyses` | Owned history, newest first, with `limit`/`offset` |
| `GET /experiments` | Owned history grouped by saved snapshot, with `limit`/`offset` |
| `GET /workspace` | The first Analyses page for a signed-in user |
| `PATCH /experiments/{snapshot_id}/name` | Rename an experiment with a revision check |
| `GET /service-status` | Current analysis-queue availability for signed-in users |
| `GET /storage` | The authenticated owner's storage usage and limit |

### Storage and history

`GET /workspace` reads four panels from one database snapshot. The response
contains `experiments` (up to 21), `models` (up to 51 published versions plus
the active version ID), `storage` and `deletions` (up to 21 pending receipts).
Each field has the same shape as its individual endpoint. The extra item on
each list tells the browser whether another page exists. Use the individual
endpoints for filters and later pages. Integration keys cannot read this view.
Applications built without the deletion service return an empty `deletions`
page in both snapshots and leave the individual deletion routes disabled.

`GET /storage` returns `used_bytes`, `reserved_bytes`, `limit_bytes` and
`available_bytes`. The last value is the owner's remaining object quota.
Reservations include uploads and files awaiting deletion. Delegated clients use
`GET /integration/storage` with the `read` capability. See [storage
quotas](storage.md#owner-and-connection-quotas) for which files count.

Use `GET /analyses` for individual attempts and `GET /experiments` for
history grouped by saved snapshot. Both accept these filters before pagination.

| Parameter | Meaning |
| --- | --- |
| `q` | A literal, case-insensitive search (up to 128 characters) across experiment names and source, run, snapshot, instrument, model and analysis identifiers |
| `state` | One of `queued`, `running`, `cancel_requested`, `cancelled`, `succeeded`, `failed`, or `active` for the first three |
| `limit`, `offset` | Page size and starting position |

```text
GET /api/v1/analyses?q=BTC%2FUSD&state=succeeded&limit=20&offset=0
```

Each experiment shows the total and successful analysis counts, the count
matching the filters, and the latest matching analysis. To list its attempts,
call `GET /analyses?snapshot_id=...` with the same filters. Snapshots that have
never been analyzed appear with zero counts and `latest_analysis: null` unless
a state filter is set. A failed job reports `failure.code`, `failure.message`
and attempt counts. Once it reaches `failed`, automatic retries have ended.

The saved result includes `statistics_version` for newly computed
[interval statistics](models.md#reading-interval-statistics). An older
result can omit this field. Keep the original result bytes for digest checks.

### Choose a model or compare results

`GET /models?published_only=true` lists published versions and the active
model ID. Administrators can omit the filter to see unpublished candidates.
`GET /model-versions/resolve?model_version_id=ID` returns one version's metadata.
Use `active` to look up the current default. URL-encode the version as a query
value for both lookup and publication. For example, look up `desk/A+B` with
`GET /model-versions/resolve?model_version_id=desk%2FA%2BB`.

`GET /metrics` defaults to the active version. Pass `?model_version_id=ID` to
see the quality status and publication evaluation for another accessible version.
Administrators can download a specific evaluation from `GET /evaluations/{id}/result`
and inspect installed backend schemas with `GET /architectures`.

The service checks the public scores against the committed evaluation.
For older evaluations that only recorded a digest of the complete report,
this can require reading that report. A mismatch returns `409`. Private
validation examples stay out of `GET /metrics`.

Compare two successful analyses of the same saved snapshot with
`GET /analyses/{id}/comparison?other=ANALYSIS_UUID`. The HTML attachment
aligns their predictions on the original price grid. A comparison of different
snapshots returns `409`, even if the observations match. Prediction disagreements
show where the two models classify the same data differently.

## Delete saved resources

Only the owner can delete a resource. An integration key also needs the
`delete` capability and access to the source and run.

| Request | Result |
| --- | --- |
| `POST /analyses/{id}/deletion-preview` | Preview removing one terminal analysis and its saved report |
| `POST /experiments/{snapshot_id}/deletion-preview` | Preview removing the snapshot and all its analyses |
| `POST /training-runs/{id}/weights/deletion-preview` | Review the weight file size and dependencies for a successful training run (administrator who owns the run) |
| `POST /deletions/{plan_id}` with `{"sha256":"PREVIEW_SHA256"}` | Confirm the reviewed selection, or resume its cleanup |
| `GET /deletions/{plan_id}` | Read the receipt of an accepted deletion |
| `GET /deletions?limit=20&offset=0` | List accepted deletions with pending cleanup |

Previews include counts, object bytes, blockers, a plan ID and confirmation digest.
They expire after 15 minutes. Confirmation checks current references and the
reviewed resource set again; changed or blocked selections return `409`. Running,
queued and cancelling analyses must finish first. Experiments registered in the
model data catalog cannot be deleted through this workflow.

For a `model_weights` preview, `target_id` is the training run ID. Published
versions, frozen benchmark choices, models referenced by analyses, and candidates
with active evaluations or publication jobs are protected. Once confirmed, the run
links to its receipt through `weights_deletion_id`. Its metrics and completed
evaluation reports stay available. The candidate leaves the list of usable models.
Include `"archive_run": true` in the weight deletion confirmation to archive the
run when the deletion is accepted. The default is `false`. A cleanup retry
uses the original decision, so restoring the run during cleanup is safe.

A `200` receipt with `state: completed` confirms cleanup. A `202` receipt with
`state: pending` means the resources have been removed from history but some
physical files still need cleanup. Their bytes remain charged. Receipts distinguish
`reclaimed_bytes`, `pending_bytes` and `pending_objects` and include a safe failure
message when available. Repeat the same plan ID and digest to resume; the pending
list also supplies these values after a client restart. If a confirmation response
is lost, read its receipt before retrying. A `404` receipt means confirmation has
not been recorded; retry the same reviewed plan if it remains valid.

Deleting an analysis keeps its input snapshot. Deleting the experiment retires
its source/run/snapshot identity, so uploading that identity again returns
`409`.

## Experiment names

Send `PATCH /experiments/{snapshot_id}/name` with the current revision.

```json
{"display_name":"Experiment A","expected_revision":0}
```

Names are limited to 120 Unicode characters after normalization. Empty strings
and control characters are rejected. Use `null` to restore the default name.
The response includes `snapshot_id`, `display_name` and `revision`. Saving the
current name keeps its revision. On `409`, refresh the experiment before editing again. Renaming affects display
metadata only.

## Administration

Sign in to `/docs` with an administrator token and run the `admin` worker.
Poll `/admin-runs/{id}` or the returned job link for each queued operation.
Use the resource IDs from the completed runs in the following requests.

### 1. Create observations and references

To generate development and final datasets and their automatic labels as one
background workflow, choose a UUID and send
`PUT /training-preparations/{uuid}` with, for example,
`{"development":48,"final":24,"steps":256}`. A successful submission returns
`202`. Replay the same UUID and request as the same administrator if the response
is lost. The service returns the current stage, even when the queue is full.
Changing the request under that UUID returns `409`. The server chooses two
distinct generation seeds and keeps them for retries. Supplying `browser_seeds`
returns `422`. Earlier imports remain available by UUID with the same pinned
plan. The public request in their responses omits the seeds.
Open the returned `workspace_url` in the browser or poll `GET /training-preparations/{uuid}`.
The admin worker submits each next stage when it commits the previous result.
`state` describes the current stage. Once `outputs.test` is present, the
preparation is ready for inventory review. Confirm the reservation separately
using `/training-options/selection` as described below.

Preparations default to `direction-32/2.2`. To use the [exact interval
decoder](models.md), add `"analysis_profile_id":"direction-32/2.3"` to
the request. All three reference sets inherit this choice. Keep the same
profile ID when submitting the training run.

The default simulation population is `exchange`. Add
`"population":"exchange_and_drift"` to the preparation request to mix
exchange experiments with controlled-drift paths in each partition.
This choice is recorded in the saved preparation. When generating a dataset
directly through `POST /datasets`, set the same field inside `plan`.

`GET /training-preparations?limit=25&offset=0` lists the administrator's
preparations, newest first. For a failed or cancelled stage send its
`operation_id` in the JSON body of `POST /training-preparations/{uuid}/retry`.
Replaying the failed operation's ID keeps the new attempt and the previously
completed data. The server tracks each stage by operation ID. Idempotency keys
on standalone dataset and reference requests never attach them to a preparation.

`POST /datasets` either generates observations or combines owned snapshots with
explicit partitions. Each snapshot ID may appear once in a request. Generation
returns `202` with the queued run. Importing snapshot membership returns `201`
with the new dataset.

```json
{
  "mode": "generate",
  "plan": {"seed": 48291, "experiment_count": 60, "step_count": 512},
  "splits": {"seed": 1729, "train_fraction": 0.7, "validation_fraction": 0.15}
}
```

The split keeps whole experiments and seed groups together. In `snapshots`
mode, exports from `regimex generate` with the same seed share a group even
when their lengths or instrument counts differ. If an older native export has
a UUID-only run ID, supply its original seed group on the member, for example
`"split_group":{"namespace":"regimex-exchange-seed/3.0","group_id":"seed:17","seed":17}`.
For other simulators, set `split_group` when different runs share a seed or
another source of dependence. Without that declaration, each source run is its
own group. A snapshot keeps its registered group across datasets. Download
the ordered membership with `GET /datasets/{id}/manifest`.

Validation and test each allow one snapshot per run and seed group. Dataset
creation rejects repeated members of a group in those partitions with HTTP
422. Related snapshots may share the training partition.

If a UUID-only native snapshot was already registered without a seed, its
existing manifest stays readable. To use the observations for new training or
benchmark selection, regenerate the snapshot with its original seed, steps and
instrument count, upload it and create a new dataset. The new run ID carries
the seed. If that seed was used for past development, register the recovered
seed as supplemental history with `POST /benchmarks/history/import` and renew
the inventory attestation before reserving a benchmark. Earlier manifests
cannot identify same-seed runs of a different length from their hashes alone.

Create separate training and validation references with `POST /reference-sets`:

```json
{"mode":"automatic","dataset_id":"DATASET_ID","partition":"train"}
```

Repeat with `partition: "validation"`. To use profile 2.3, pass
`"analysis_profile_id":"direction-32/2.3"` on each reference request,
including the sealed test partition. The server supplies the profile settings.
If you also supply `analysis`, its settings must match the selected profile.
The automatic policy for exchange-only data is
`retrospective-directions/4.6`. When the dataset includes controlled-drift
experiments, `exchange-and-drift/2.6` uses known directions for verified
drift paths and retrospective labels for the other experiments. Queued jobs
retain their saved reference policy on retry. Older datasets and reference sets
can be used with their original labels. To use the [updated exchange
rules](models.md#automatic-reference-labels), create new reference sets.
Before submitting jobs with the new policies, upgrade all administrative
workers as described in the [upgrade notes](changes.md).

Automatic generation returns `202` with the queued run. To import human
references, provide one annotation document per snapshot and identify the
reviewer who attests to independence. A successful import returns `201` with
the reference set. The ordinary annotation download covers the training and
validation partitions.

### 2. Reserve final data before selection

Prepare a disjoint final dataset and its sealed test reference set before fitting.
Test references cannot enter ordinary training or validation evaluation.
Automatic test references use `POST /reference-sets` with that dataset ID and
`partition: "test"`; their annotation payloads remain sealed.

| Route | Purpose |
| --- | --- |
| `POST /benchmarks/history/datasets` | Register development exposure for every partition of a dataset |
| `POST /benchmarks/history/import` | Register other known data exposures |
| `POST /benchmarks/attest` | Declare the inventory scope and source namespaces |
| `POST /benchmarks` | Reserve the complete test partition and its references |
| `GET /benchmarks?benchmark_id=ID` | Read one reservation |
| `POST /benchmarks/selection-start?benchmark_id=ID` | Begin model selection under that reservation |
| `GET /benchmarks/registry` | Inspect persisted inventory and reservation metadata |

The reservation response includes its URL in `Location`. For actions, pass the
original ID as a URL-encoded query parameter. IDs can contain Unicode, spaces
and slashes. The registry has its own URL.

Regimex checks the proposed final dataset against the content, seed groups,
runs and reservations in the registry. Include known external exposures and
renew the attestation when history changes. If you use human final references,
import them through `POST /benchmarks/reference-sets` before reservation.

The training screen uses two administrative routes to register a generated
development dataset and reserve a separate final dataset together.
`GET /training-options/inventory?dataset_id=DEV&final_dataset_id=FINAL`
returns the registry revision, registered dataset count and complete source
scope for review. After the administrator confirms the inventory, send
`dataset_id`, `final_dataset_id`, `final_reference_set_id`,
`expected_registry_revision` and their `inventory_statement` to
`POST /training-options/selection`. The response contains the
`benchmark_id` to use for training. Selection has started, and final test
references remain sealed. If the registry changed since review, the request returns
`409`. Repeating a successful request for the same datasets and references
recovers the existing reservation while selection remains open.

### 3. Train and publish

After starting selection on the reservation, use the [browser training
screen](training.md) or submit `POST /training-runs` with an
administrator token and an `Idempotency-Key`. For example, replace the IDs
in this baseline request with your own:

```json
{
  "display_name": "EUR/USD quiet sessions",
  "dataset_id": "DEVELOPMENT_DATASET_ID",
  "labels_reference_set_id": "TRAIN_REFERENCE_ID",
  "validation_reference_set_id": "VALIDATION_REFERENCE_ID",
  "benchmark_selection_id": "BENCHMARK_ID",
  "architecture_id": "baseline",
  "parameters": {},
  "policy": {"optimizer": "lbfgs", "seeds": [11]}
}
```

Both reference sets must belong to the dataset. The run, references and
reserved benchmark must all use the same `analysis_profile_id`, either
`direction-32/2.2` (default) or `direction-32/2.3`. A null profile ID
in the reference list means those settings cannot start a new fit.
Validation needs at least one interval with a known
direction. The built-in architectures run on CPU. Set `training_runtime` and
`inference_runtime` to override their default thread counts or budgets.

For administrators, `GET /architectures` lists the built-in models that support
optional timing in `warm_inference_architectures`. On a supported run, set the
top-level JSON boolean `measure_warm_inference` to `true` for a [warm inference
check](training.md#start-training). Omission and `false` keep the original
request identity. Each group member can opt in separately. The check runs
after selection and verification, within the existing worker limits. It does
not affect fit-time estimates.

For a queued fit, `training_runtime.memory_budget_bytes` must be at least
134217728 (128 MiB). A smaller request returns `422 unsupported_configuration`
before the service queues a job.
Read `GET /architectures` for parameter schemas, default policies and
supported budgets. Each entry reports how many seeds the architecture accepts
in one run on this deployment (`max_training_seeds`). Neural architectures
accept up to 32 seeds each, and the administrator can set a lower limit.
The per-seed limits for epochs and optimizer updates are reported in
`max_training_epochs` and `max_training_updates`. A null epoch or
update limit means the architecture does not use that budget. The baseline
uses one seed (11 when omitted) and fits each regularization candidate once.
The adaptive forest takes one seed (173 by default). It fits once, then
scores progressively larger subsets of the fitted trees on validation data.
For its policy, send `{"optimizer":"extra_trees"}`. Set `trees` and `max_depth`
under `parameters` to change the [forest settings](models.md#adaptive-direction-forest).

The TCN (`tcn`), Segment MoE (`segment-moe`) and their routed combination
(`routed-experts`) accept epoch-based training. Send a policy with
`"optimizer":"adamw"` and an optional `epochs` count. Omit the `budget` field
for this policy. For `routed-experts`, the default `parameters` are
`{"trees":96,"max_depth":8,"min_samples_leaf":8}`. These configure the
forest that combines the neural predictions. Training must contain a labeled
calibration group separate from the groups covering all three directions
used to fit the neural branches. [Routed architecture](models.md#routed-tcn--segment-moe)

For a fixed number of optimizer updates, set `architecture_id` to `tcn` and use
the following policy. The last validation checkpoint must equal `updates`,
and all seeds together can use at most 32,000 updates.

```json
{
  "budget": "updates",
  "optimizer": "adamw",
  "seeds": [11],
  "updates": 1200,
  "validation_updates": [300, 600, 900, 1200],
  "batch_size": 16,
  "learning_rate": 0.001,
  "weight_decay": 0.0001
}
```

To start a group, send `PUT /training-groups/{uuid}` with a `runs` array
of two or more complete training requests. All members must use the same
dataset, labels, validation references, analysis profile and benchmark.
`GET /architectures` returns the administrator's `max_training_group_size`
(at most eight, or one if groups are disabled). The group UUID identifies
the request for this owner. Retry with the same UUID and ordered requests
after a lost response. Changing the requests returns `409`. Intake queues
every member in one transaction. If too few slots are available, it returns
`429` and queues none. Afterwards each job can be cancelled independently.

Training returns `202` with the run or group URL in `Location`. Each training run uses
its job's `operation_id` as its `run_id`. This also applies to imported runs.
These routes report run status and the choices available to the signed-in
administrator:

| Request | Result |
| --- | --- |
| `GET /datasets?development_only=true&limit=100&offset=0` | Registered development datasets owned by this account and `max_generation_experiments`, the server limit for each generated dataset |
| `GET /training-options/benchmarks?dataset_id=ID` | Eligible open reservations in `benchmark_ids` for the returned `analysis_profile_id`. Append `&analysis_profile_id=direction-32%2F2.3` for the exact decoder. |
| `GET /training-groups/{uuid}` | The owner's `group_id` and ordered `items`. Each run carries its one-based `position`, `size` and `group_id` in `training.group`. |
| `POST /training-estimates` | Supply a `runs` array of one to eight requests. Returns [fit times by worker build](training.md#compare-several-configurations) among the owner's last 100 successful runs on that dataset. No jobs are queued. |
| `GET /training-runs?archive=active&limit=20&offset=0` | Newest training runs first. Choose `active` for unarchived runs, `archived` for the archive, or `all` (the API default). |
| `GET /training-runs?q=baseline&archive=all` | Search the signed-in administrator's runs by name, run ID, architecture name or ID, model version ID or development dataset ID. |
| `PATCH /training-runs/archive` | Archive or restore up to 100 completed runs in one request. |
| `GET /training-runs/{id}` | Run name and revision, submitted settings, model version ID, job stage, attempts, timing, input row counts and failure reason |
| `PATCH /training-runs/{id}/name` | Change the run name using the current revision |
| `POST /jobs/{id}/cancel` | Request cancellation of a queued or running training job |
| `GET /training-runs/{id}/progress` | New chart samples from the current training attempt |
| `GET /training-runs/{id}/attempts` | Unsuccessful training attempts, newest first, with outcome, end time, failure reason, measurement count and sampled history. |
| `GET /training-runs/{id}/metrics` | Selected seed, validation interval macro-F1 and the history saved by the backend. Returns `409` until the run succeeds. |
| `GET /training-runs/{id}/validation-score` | Model version and verified validation interval macro-F1. Mixed fits also identify the checkpoint selection protocol. |
| `GET /training-runs/{id}/validation-comparison?other_run_id=UUID` | Paired interval macro-F1 difference (other minus first). Available comparisons include the owner's two `evaluation_ids` in request order. |
| `GET /training-runs/{id}/actions` | Paginated validation evaluations on the run's references and publication jobs for its model. An imported run matches the validation population and reference digests recorded in its bundle. `include_final=true` also returns test evaluations of that model on the run's reserved benchmark, identified by `final_benchmark_id`. |

For fit estimates, `items` summarizes fits on workers matching `api_build_id`.
`other_worker_builds` maps each other worker build with a comparable fit to
its own array. All arrays follow the request order. Each entry contains
`matching_runs`, `median_seconds`, `minimum_seconds` and `maximum_seconds`.
Times are null for zero matches on that build. Check `other_worker_builds`
even when all counts in `items` are zero. Workers can upgrade independently, and past
fits do not identify which worker will take the next job.

Send `{"run_ids":["RUN_UUID"],"archived":true}` to archive a selection, or
set `archived` to `false` to restore it. Success returns `204`. Every ID must
identify a distinct run owned by the administrator. If any run is still
queued, running or cancelling, the entire request returns `409`.
The list and detail responses include `archived_at`, which is null for a
current run. Archiving keeps the run URL, weights and publication status.

An `available` validation comparison includes both scores and their difference.
Its 95% paired `percentile_interval` can still be null. A pooled score needs
at least two experiments for resampling. An equal-source score needs at least
two experiments per source, with labeled intervals in each source in every
bootstrap draw.

Newly completed runs include `output.validation_segment_macro_f1`. The validation-score
endpoint also identifies the selection protocol for an imported fit when its
bundle or verified direction report records the equal-source weighting.

The training run's `/validation-score` and `/metrics` responses can include
`repeat_summary` with `count`, `minimum`, `median` and `maximum` across the
best validation scores for each seed. This requires at least two seeds and
a complete history that reproduces the selected checkpoint under the saved
training policy. Use `/validation-score` to compare runs without downloading
the histories.

For runs completed or imported from 0.10.0 onward, `output.versions` records
`build_id`, `implementation_version`, `feature_version`, `preprocessing_version`,
`decoder_version`, `training_label_policy` and `validation_label_policy` from the
verified bundle. These fields survive weight deletion. On queued runs,
`training.build_id` identifies the API that accepted the request. Use
`output.versions.build_id` for the worker that trained the model.

A verified bundle registered from the terminal appears in the same training
list. Its `training.origin` is `external`, its stage is `imported`, and
its timestamp records the import. The detail includes bundle evidence,
saved configuration, weight identity and any attached offline evaluation
and latency reports. External training has no worker attempts or queue time.
Registering the exact bundle from a worker run attaches any offline
measurements to that original run. On worker runs these optional fields are
`external_evaluations` and `external_latency` on the run object.

Training list and detail responses include a `statistics` object. Fields
ending in `_seconds` measure wall time. For active jobs, the values are current as
of `statistics.as_of`. For terminal jobs, that timestamp is the completion,
failure or cancellation time. `job.attempt` counts attempts consumed so far.

| Statistics field | Meaning |
| --- | --- |
| `elapsed_seconds` | Time since intake, including queue waits and all attempts. |
| `queued_seconds` | Total time waiting for the first claim and for claims after retries. |
| `running_seconds` | Total time spent in running or cancellation-requested states, including worker I/O. For a lost worker, this interval ends when the service recovers the attempt. |
| `fit_seconds` | Fit preparation, training and validation passes on the successful attempt. |
| `verification_predict_seconds` | One prediction pass over the validation observations after restoring the bundle. Excludes bundle loading, decoding and scoring. |
| `warm_inference` | Optional timing on the first validation instrument. Only present on a successful worker fit that requested it. |
| `peak_rss_bytes` | Peak resident memory of the successful training process on Linux, including setup and verification. |
| `restored_steps` | Completed epochs or optimizer updates reused by the successful attempt across all repeats. Omitted when none were restored. |
| `train_rows`, `validation_rows` | Input rows for each partition on the successful fit. Each instrument contributes one row per grid step, including steps with missing observations. |

Runs that had already started before timing was recorded return `null` for
the queue and running breakdown. Fit time and row counts are `null` until
a successful fit records them. Prediction time and peak memory are omitted
if unmeasured. Archived runs retain the same measurements.

For `statistics.warm_inference.status` equal to `measured`, the result includes
`sample_rows` (steps for one complete instrument), `warmup_passes` (1),
`timed_passes` (20), `median_ms` and `p95_ms` (nearest rank). Each time covers
one call to the restored predictor, including feature preparation. Output
checks, decoding and model loading are outside the timed interval. If the
diagnostic runs out of time or fails, the object contains only `status` with
value `time_budget` or `failed` respectively.

To follow a running fit, request `/progress`, then pass the returned `attempt`
and `cursor` as `?attempt=ATTEMPT&after=CURSOR` on the next request. Each page
contains up to 512 new measurements in `history`. A forest reports decoded
validation scores in `history.fits` for increasing numbers of trees from the
same fit. The final row scores the complete forest. A single row is valid.
The baseline records regularization candidates. Segment MoE and the routed
model record epochs. The TCN records epochs or optimizer updates according to
its budget.
Scored checkpoints can include `validation_interval_agreement` in live progress
and saved history. It gives partial credit for the overlap of one-to-one
matched intervals of the same direction. Older histories and evaluators that
only return the selection score omit this field. Checkpoint selection uses
`validation_segment_macro_f1` at IoU 0.50. When `training.selection_protocol`
is `equal-source-interval-f1/1.0`, this field averages the exchange and
controlled-drift scores.
An empty `history` means there are no new samples. Read the next page immediately
when `has_more` is true. If the attempt changes, replace your local history
with the new attempt's points, which can include a replayed checkpoint prefix.
A successful run serves its saved history from
`/metrics`. Backends can record `repeat_outcomes` in the model bundle. Each
entry identifies the seed, its final `step`, its `best_step` by validation
score and the stopping `reason` (`early_stopping`, `epoch_limit` or
`update_limit`). The same information is available for registered offline
fits. Older TCN and Segment MoE histories can supply the final step and reason
without a recorded best step. A forest trained before tree-count scores
were recorded can also return `forest_validation_curve.points` when an administrator supplies scores
measured from its saved weights on the original validation data. Each point
contains `trees` and `validation_segment_macro_f1`. The original `history`
and final score are preserved.

A workspace `routed-experts` run can include `history.selected_router` for
the saved checkpoint. It records `calibration_instruments`, `trees`,
`trees_with_splits` and `min_samples_leaf`. When every tree has a single leaf,
`constant_temporal_weight` gives the fixed share of TCN predictions in the blend.

When an administrator attaches a direction quality report, the same endpoint
returns `direction_quality` with the metric, bundle, protocol and report
digests. Each row identifies its reference and split, group count, interval
macro-F1, and digests of the cohort, reference and per-group measurements.
For a model selected on the mean of two separately scored references, the
report sets `validation_aggregation` to `equal_reference_weight` and includes
both validation rows. [Direction quality reports](models.md#direction-quality-reports)

The optional `display_name` accepts up to 120 Unicode characters after trimming
and NFC normalization. To rename a run later, send
`{"display_name":"EUR/USD quiet sessions","expected_revision":0}` to its name
endpoint, using the `name_revision` from the run. Use `null` to clear the name.
Saving the current name keeps its revision. On a revision conflict (`409`),
read the run again before retrying.

After the worker saves the candidate, reloads it and verifies its predictions:

1. Submit `POST /evaluations` with the run's `model_version_id`, `dataset_id`,
   the validation set as `reference_set_id` and `partition: "validation"`.
   The API checks the saved manifest before queueing work. A different
   validation dataset, analysis profile or decoder returns `422`. You can
   evaluate a new review of the same observations with the same profile.
   Requests for the same model, dataset, validation references and scoring protocol share one
   evaluation. The service returns the earliest successful run, or an active
   run if the evaluation is still in progress. If all attempts failed or were
   cancelled, submit a new idempotency key to retry. Replaying a previously
   accepted key always returns its original run.
   Download the completed metrics from `GET /evaluations/{id}/result`.
   Read `primary_metric` to identify the evaluation score. Mixed evaluations
   include `mixed_interval_scores` with `simulator`, `known_direction`,
   `pooled_macro_f1` and `equal_source_macro_f1`. Each source has its own
   interval macro-F1 and experiment count. A source score is null when that
   source contributes no labeled intervals. The equal-source mean requires
   both scores.
   `segment_metrics` uses the 0.50 overlap threshold. Reports that include
   `strict_segment_metrics` also give aggregate and per-direction F1 at 0.75.
   When present, `interval_agreement` contains the threshold-free `macro` score
   and `per_class` scores. Its `defined` flag is false if both the predictions and
   the references contain no classified intervals. [Score definitions](quality.md#read-the-metrics)
   A validation report can include `validation_examples`, keyed by missed
   direction. Each example contains the original step bounds, last prices and
   both sets of intervals. These windows are private to the evaluation owner.
   The optional `validation_examples.review` contains full validation
   `outcomes`, step `calibration` and a bounded sample of instrument `series`
   ordered by experiment digest and instrument. Each reference's `match` is
   a zero-based prediction index or null. `extras` lists unmatched prediction
   indices. `price_steps` and `duration_steps` count sensitive exchange labels
   within the interval. The duration probes move the minimum by one eighth
   and the price probes use the [training sensitivity checks](models.md#segment-moe).
   The sample includes up to 256 series, 262,144 steps and 3 MiB. The worker
   omits charts first when the full report would exceed its byte limit.
2. To activate the candidate, submit `POST /models/publish?model_version_id=ID`
   with the successful validation `evaluation_run_id` and `expected_previous`.
   The held-out test evaluation remains a separate record.
   Publication requires a concrete version ID. The alias `active` is invalid.
   To retry, keep the same version ID, body and `Idempotency-Key`.
   Read the current `active_model_version_id` from `GET /models`. Use `null`
   for the first publication. The worker verifies the package and rechecks the
   approved metrics when it changes the active model. If another publication
   changed the default first, review the current version before resubmitting.

Publication makes the candidate available for analysis. A candidate
evaluated on the development validation set has quality status
`validation_only`. For held-out metrics, use the final evaluation below.

An administrator can also activate weights from a verified imported run they
own. Send the same publication request with `imported_training_run_id` in
place of `evaluation_run_id`, for example
`{"imported_training_run_id":"IMPORTED_RUN_UUID","expected_previous":null}`
for a first publication. The run must be a successful import of the exact
model version. This activates the supplied weights with their recorded
evidence. Service validation and final benchmarking are separate operations.

### 4. Freeze and evaluate final data

After all training under the reservation finishes, URL-encode its ID in each
request below. Freezing closes model selection for that reservation.

1. Send `POST /benchmarks/freeze?benchmark_id=ID` with
   `{"model_version_id":"MODEL_VERSION_ID"}` to freeze a concrete version.
2. Send `POST /benchmarks/open?benchmark_id=ID` with no body to open the
   sealed test references for evaluation.
3. Send `POST /benchmarks/evaluations?benchmark_id=ID` with the same model
   JSON and an `Idempotency-Key`. Follow the evaluation URL in `Location`.
   Once it succeeds, download `GET /evaluations/{id}/result`.

The worker evaluates the frozen bundle, runtime and decoder against the
bound test references. Further selection requires fresh final data.

### Compare evaluations

Download `GET /evaluations/{id}/result` for a baseline and a TCN evaluated on
the same dataset and references. Save them as `baseline-evaluation.json` and
`tcn-evaluation.json` in your working directory, then render the comparison.

```python
import json
from pathlib import Path
from regimex.comparison import render_model_comparison

evaluations = tuple(
    json.loads(Path(p).read_text()) for p in ("baseline-evaluation.json", "tcn-evaluation.json")
)
render_model_comparison(evaluations, Path("var/comparison"))
```

The output directory must be absent or empty. Open `var/comparison/index.html`.
The first model is the reference. Paired differences use the same whole-experiment
bootstrap samples for both models. One experiment can supply a score or paired
difference. For mixed reports, `confidence_intervals` can include both
`segment_macro_f1_percentile_interval` for pooled counts and
`equal_source_macro_f1_percentile_interval` for the equal-source mean.
The [sampling rules](quality.md#read-the-metrics) explain when either
interval is unavailable.

Boundary F1 is undefined when the reference and the prediction both have zero
transitions. Evaluation version 2.4 records how many bootstrap draws have
undefined boundary F1. It reports a percentile interval only when every draw
has a defined score. Paired intervals require a defined score for both models
in every draw. The comparison lists experiments with an undefined difference
separately from ties.

Incompatible reference grids, populations, datasets, policies or bootstrap
settings are rejected. See [metrics](quality.md).

## Health and error handling

The three health endpoints accept `GET` and `HEAD` and send `Cache-Control: no-store`.
Use `HEAD` for a status-only load-balancer probe.
`/health/live` checks the API process. `/health/ready` checks that the database
accepts writes, has the expected schema and has finished any restore.
`/health/models` also validates the active model's stored
metadata. If the database is ready but the model probe returns HTTP 503, run
`regimex service doctor` to inspect the deployment. Workers have a separate
heartbeat health command.

Authenticated `GET /service-status` reports analysis queue availability. The `state`
field is `available` for a free worker slot, `busy` when all slots are occupied,
`unavailable` when there is no fresh worker, and `unknown` when the check
fails. A fresh heartbeat alone cannot tell you whether the worker can load a
particular model. Run `service doctor` to inspect queues, storage and local
model restoration. See the [usage guide](usage.md).

A `409` can mean changed content under an existing key, an outdated revision or
a conflict with the current job state. Read the error code and message before
resubmitting. A `503 capacity_limit` with `Retry-After` means this API process
could not admit the request within its queue or wait limit. Wait for the indicated
delay. For an integration rate limit (`429`, `rate_limit`), wait for
`Retry-After`. A storage quota refusal (`429`, `storage_quota_exceeded`) requires
freeing storage or raising the quota. For other capacity limits, read the
reported reason. If intake returns `409 model_unavailable`, an administrator
needs to activate a published model. After a lost response, retry a queued submission with
its original idempotency key.
