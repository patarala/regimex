# Architecture

Regimex accepts a snapshot of a completed market experiment. The API serves the
browser and accepts the same exports from a simulator backend. PostgreSQL stores
ownership, job state and analysis results. Immutable object storage holds the
exports, model files and HTML reports.

## From upload to report

```mermaid
sequenceDiagram
    actor User as Browser or CLI
    participant API as Regimex API
    participant DB as PostgreSQL
    participant Store as Local files or S3
    participant Worker as Analysis worker
    participant Child as Computation process
    User->>API: Upload completed export
    API->>Store: Write verified snapshot
    API->>DB: Register snapshot for this owner
    API-->>User: Snapshot ID
    User->>API: Submit snapshot ID and model
    API->>DB: Pin model version and enqueue analysis in one transaction
    API-->>User: Analysis ID
    Worker->>DB: Claim attempt
    Worker->>Store: Load snapshot and model bundle
    Worker->>Child: Predict, decode intervals and render HTML
    Child-->>Worker: Result JSON and report files
    Worker->>Store: Write verified HTML
    Worker->>DB: Commit result JSON and report reference under the attempt token
    User->>API: Check status and download the result or report
```

The browser and CLI upload the snapshot and request an analysis in two calls.
A simulator backend can do both in one request to
`POST /api/v1/integration/analysis-intake`. The service saves the snapshot
first, so it can be reused if analysis submission fails. Both paths accept the
same versioned JSON export, identify it by the digest of its canonical JSON
and enqueue the same worker task. [Simulator request sequence](integration.md#request-sequence)

Repeating a submission with the same idempotency key returns the original job
and its pinned model. Status and history normally read only metadata. For
snapshots saved before instrument IDs and step counts were recorded, the
individual successful status and replay recover these fields from the saved
result. The service checks access before looking up an identity cached by
the committed result digest. On a cache miss it verifies the result bytes,
profile, decoder, source, snapshot and model. This leaves saved data and hashes
unchanged. History never loads predictions to fill missing metadata. Each
download verifies the saved result bytes again.

When comparing two saved analyses, the API checks access to both and requires
the same snapshot ID. It reads the shared snapshot once, verifies both results
against its observations and renders the comparison.

The worker renews its claim while downloading inputs, computing and saving the
report. Both renewal and recovery use the PostgreSQL clock, so workers on
different hosts share the same timeout. A retry gets a new attempt token. The
database checks the token and cancellation state in the transaction that
makes a result visible. If cancellation wins, the job ends as cancelled and
the report stays unpublished.

## Where to find the code

Follow a row from the entry point to the workflow and its first regression test.
For an exact URL, CLI command or architecture ID, [look up the handler](development.md#look-up-an-entry-point).
The [check guide](development.md#checks-by-change) covers dependencies, live
services, browser tests and proofs.

### Browser and reports

| Change | Start here | Check |
| --- | --- | --- |
| Sign-in, tabs and browser history | [Shell](../src/regimex/web/index.html) → [navigation](../src/regimex/web/app.js) · [URLs and bookmarks](../src/regimex/web/workspace-location.js) · [sessions](../src/regimex/web/session.js) | [Startup and navigation](../tests/browser/test_web_startup_browser.py) |
| Keyboard navigation and focus | [Go to](../src/regimex/web/destinations.js) reads `data-destination` for local controls and `data-entry` for cross-page jumps · [Dialogs](../src/regimex/web/dialog.js) | [Keyboard and touch](../tests/browser/test_workspace_destinations_browser.py) |
| Upload, history and report selection | [Analyses](../src/regimex/web/analysis-workspace.js) · [Upload queue](../src/regimex/web/uploads.js) · [Status checks](../src/regimex/web/analysis-status.js) · [Experiments](../src/regimex/web/experiment-history.js) | [Analysis journeys](../tests/browser/test_analysis_workspace_browser.py) |
| Training workspace | [Navigation](../src/regimex/web/training.js) · [Run list](../src/regimex/web/training-history.js) · [Run details](../src/regimex/web/training-details.js) | [Navigation](../tests/browser/test_training_workspace_browser.py) · [History](../tests/browser/test_training_history_layout_browser.py) |
| Configure or resume a submission | [Form](../src/regimex/web/training-form.js) · [JSON editor](../src/regimex/web/training-json.js) · [Requests](../src/regimex/web/training-submission.js) | [Form](../tests/browser/test_training_form_browser.py) · [JSON](../tests/browser/test_training_json_browser.py) · [Retries](../tests/browser/test_training_submission_browser.py) |
| Inspect training and evaluation | [Progress](../src/regimex/web/training-progress.js) · [Charts](../src/regimex/web/training-metrics.js) · [Evaluation](../src/regimex/web/training-evaluation.js) | [Live updates](../tests/browser/test_training_progress_browser.py) · [Charts](../tests/browser/test_training_chart_browser.py) · [Results](../tests/browser/test_training_results_browser.py) · [Evaluation](../tests/browser/test_training_evaluation_browser.py) |
| Connections and keys | [Connections](../src/regimex/web/integrations.js) · [Key handoff](../src/regimex/web/key-handoff.js) · [HTTP](../src/regimex/integration_api.py) | [Connection journeys](../tests/browser/test_connection_workspace_browser.py) |
| History and search | [Search controls](../src/regimex/web/list-search.js) · [page validation and updates](../src/regimex/web/list-page.js) · [experiment filters](../src/regimex/web/history.js) · [query parameters](../src/regimex/api_pagination.py) → [Unicode matching](../src/regimex/infrastructure/history_search.py) | [Search journeys](../tests/browser/test_workspace_search_browser.py) |
| Saved analysis or comparison | [Analysis](../src/regimex/application/report.py) · [Comparison](../src/regimex/application/analysis_comparison.py) → [HTML assembly](../src/regimex/application/report_html.py) → [templates](../src/regimex/templates/) | [Report data](../tests/test_analysis_report.py) · [Escaping and size limits](../tests/test_report_html.py) · [Offline browser](../tests/browser/test_offline_report_browser.py) |
| Offline report directories | [Direction reports](../src/regimex/visualization.py) · [Model comparisons](../src/regimex/comparison.py) | [Report navigation](../tests/browser/test_offline_report_browser.py) |
| Bundle or preview delivery | [Browser assets](../src/regimex/web/__init__.py) · [Rollup](../deploy/web/build.mjs) · [Plotly](../src/regimex/web/plotly-cache.js) | [Asset contract](../tests/test_web_assets.py) · [Workspace load](../scripts/load_workspace.js) |

### Requests and jobs

| Change | Start here | Check |
| --- | --- | --- |
| HTTP admission and errors | [Queue and body limits](../src/regimex/http_intake.py) · [error responses](../src/regimex/http_errors.py) | [Admission](../tests/test_http_admission.py) · [Request bodies](../tests/test_http_intake.py) |
| Request validation and intake | [API](../src/regimex/api.py) → [JSON bodies](../src/regimex/http_json.py) · [OpenAPI](../src/regimex/api_schema.py) · [strict parsing](../src/regimex/json_input.py) → [service](../src/regimex/application/service.py) | [HTTP](../tests/test_api.py) · [Retries](../tests/test_intake_idempotency.py) |
| Login, token or delegated access | [Sessions](../src/regimex/auth_api.py) → [authentication](../src/regimex/application/auth.py) · [delegated routes](../src/regimex/application/integration_access.py) | [Sessions](../tests/test_auth_sessions.py) · [Simulator](../tests/test_simulator_gateway_integration.py) |
| Analysis attempt, cancellation and result | [Worker](../src/regimex/service_worker.py) → [supervision](../src/regimex/application/attempt_supervision.py) → [child](../src/regimex/application/analysis_computation.py) | [Lifecycle](../tests/test_service_workflow.py) · [Child process](../tests/test_analysis_process.py) |
| Prediction input integrity | [Snapshot](../src/regimex/exports.py) → [grouping](../src/regimex/model_contracts.py) → [mutation check](../src/regimex/application/prediction_guard.py) | [Input tests](../tests/test_prediction_inputs.py) · [Row invariant](../proofs/PredictionGuard.lean) |
| Datasets and references | [Catalog API](../src/regimex/catalog_api.py) · [Stored records](../src/regimex/infrastructure/catalog_records.py) · [Final references](../src/regimex/benchmark_api.py) · [Import IDs](../src/regimex/admin_contracts.py) | [Idempotency](../tests/test_intake_idempotency.py) · [Final import](../tests/test_final_reference_import.py) |
| Training and evaluation requests | [Admin API](../src/regimex/admin_api.py) · [Run response](../src/regimex/api_runs.py) · [Service](../src/regimex/application/admin_service.py) · [Run history](../src/regimex/infrastructure/admin_runs.py) | [API](../tests/test_admin_api.py) · [Records](../tests/test_admin_repository.py) |
| Training and evaluation worker | [Supervisor](../src/regimex/application/admin_worker.py) → [stage files](../src/regimex/application/admin_staging.py) → [check inputs](../src/regimex/application/admin_inputs.py) → [compute](../src/regimex/application/admin_computation.py) → [commit](../src/regimex/application/admin_results.py) | [Worker](../tests/test_admin_worker.py) · [Lifecycle](../tests/test_admin_workflow.py) |
| Offline fit in Training | [Terminal hook](../src/regimex/terminal_training.py) → [registration](../src/regimex/application/external_training.py) | [Terminal workflows](../tests/test_terminal_training.py) |
| Training progress | [Progress relay](../src/regimex/application/training_progress.py) → [recorded metrics](../src/regimex/infrastructure/training_metrics.py) | [Relay](../tests/test_training_progress_relay.py) · [Persistence](../tests/test_training_metrics.py) |
| Training recovery | [Neural training](../src/regimex/backends/neural_training.py) → [checkpoint files](../src/regimex/application/training_checkpoint.py) → [PostgreSQL](../src/regimex/infrastructure/training_checkpoints.py) | [Interrupted fits](../tests/test_neural_recovery.py) · [Attempt fencing](../tests/test_admin_repository.py) |

### Models and data

| Change | Start here | Check |
| --- | --- | --- |
| Orders, fills and snapshots | [Market](../src/regimex/market.py) → [book](../src/regimex/order_book.py) → [settlement checks](../src/regimex/market_settlement.py) | [Fills](../tests/test_order_book.py) · [Settlement](../tests/test_generated_observations.py) · [Lean](../proofs/MarketShortcuts.lean) |
| Export or reference sets | [Schemas](../schemas/) → [exports](../src/regimex/exports.py) → [catalog](../src/regimex/data_catalog.py) | [Exports](../tests/test_exports.py) · [Splits](../tests/test_data_catalog.py) |
| Automatic directions | [Segmentation](../src/regimex/segmentation.py) → [partitioning](../src/regimex/trend_partition.py) → [fit](../src/regimex/trend_fit.py) | [Directions](../tests/test_segmentation.py) · [Cuts](../tests/test_trend_partition.py) · [Lean](../proofs/TrendFit.lean) |
| Features, parameters or weights | [Registry](../src/regimex/model_registry.py) → [backends](../src/regimex/backends/) → [bundles](../src/regimex/model_bundles.py) | [Registry](../tests/test_model_registry.py) · [Bundle verification](../tests/test_model_bundles.py) |
| Predict and decode | [Prediction inputs](../src/regimex/prediction_inputs.py) → [decoder](../src/regimex/duration_decoder.py) → [result](../src/regimex/analysis_result.py) | [Inputs](../tests/test_prediction_inputs.py) · [Path search](../tests/test_deterministic_decoding.py) |
| Model selection and publication | [Evaluation](../src/regimex/evaluation.py) → [evidence](../src/regimex/evaluation_contracts.py) → [records](../src/regimex/infrastructure/evaluation_records.py) | [Scores](../tests/test_evaluation.py) · [Evidence](../tests/test_evaluation_contracts.py) · [Benchmark](../tests/test_benchmark_service.py) |

### Storage and delivery

| Change | Start here | Check |
| --- | --- | --- |
| Transactions and schema | [Database](../src/regimex/infrastructure/database.py) · [read sessions](../src/regimex/infrastructure/read_sessions.py) · [migrations](../src/regimex/infrastructure/migrations/) | [Queue](../tests/test_queue_transactions.py) · [Read pooling](../tests/test_database_read_pool.py) |
| Service commands and credentials | [Service CLI](../src/regimex/service_cli.py) · [command context and token files](../src/regimex/operator_commands.py) · [connection commands](../src/regimex/integration_cli.py) | [CLI](../tests/test_service_cli.py) · [Access](../tests/test_integration_access.py) |
| Service readiness and worker capacity | [Health checks](../src/regimex/service_health.py) · [diagnostics](../src/regimex/service_diagnostics.py) → [PostgreSQL probes](../src/regimex/infrastructure/service_probes.py) | [Readiness and heartbeats](../tests/test_service_health.py) |
| Snapshot and model reads | [Snapshot identity and visibility](../src/regimex/infrastructure/snapshot_records.py) · [model catalog](../src/regimex/infrastructure/model_catalog.py) | [Storage](../tests/test_service_database.py) · [Workspace](../tests/test_workspace_api.py) |
| Capacity and cleanup | [Object store](../src/regimex/infrastructure/object_store.py) · [S3 reservations](../src/regimex/infrastructure/s3_coordination.py) · [deletion](../src/regimex/application/deletion.py) | [Quotas](../tests/test_storage_quotas.py) · [S3](../tests/test_s3_cluster.py) · [Deletion](../tests/test_resource_deletion.py) |
| Backup and recovery | [CLI](../src/regimex/storage_cli.py) → [archive](../src/regimex/application/recovery.py) → [transaction](../src/regimex/infrastructure/recovery_database.py) → [row checks](../src/regimex/infrastructure/recovery_evidence.py) · [PostgreSQL tools](../src/regimex/infrastructure/postgres_archive.py) | [Recovery](../tests/test_recovery.py) · [Compose restore](../tests/support/compose_service_smoke.py) |
| Workload and concurrency | [Local stand](../scripts/load_stand.py) · [k6 journeys](../scripts/load_journeys.js) → [acceptance checks](../scripts/load_acceptances.py) | [Workload](../tests/test_load_journeys.py) · [HTTP admission](../tests/test_http_admission.py) |
| CI and release | [Job selection](../scripts/ci/select_checks.py) · [packages](../scripts/build_release.py) · [images](../scripts/release_images.py) | [Scope](../tests/test_ci_scope.py) · [Archive](../tests/test_release_build.py) · [Registry](../tests/test_release_images.py) |

## Why the components are separate

**Queues and storage.** Procrastinate uses PostgreSQL, so accepting a job and
enqueuing it succeeds or rolls back in one transaction. Analysis, administrative
work and maintenance have separate queues. An administrator can train a model
without occupying an analysis worker. Files can be written before a transaction
commits. Downloads therefore check the database record for ownership and
publication. On deletion, the database removes access first. Storage usage
drops after cleanup succeeds.

**Models and workers.** Each backend receives the original observations, timing
and units. It restores its own weights and preprocessing. The analysis worker's
child process turns the backend's per-step probabilities into intervals using
the decoder settings from that model's bundle. The analysis result records the
settings and the pinned model version. Changing the active model affects future
submissions that select it. To publish a trained candidate, the administrator
must supply a completed validation evaluation for the same weights and
inference policy.

An administrative compute child saves current and selected weights, optimizer
moments, generator states and history at the first completed step and at most
once per 30 seconds afterward. The supervisor copies a complete snapshot to
PostgreSQL under the active attempt token. A retry verifies the run, data,
labels, settings, build, feature version and tensor layout before restoring. It reconstructs
preprocessing from the training split, replays validation history to recover
early stopping and, for routed fits, rebuilds the selected router if needed.

At discovery each process records the installed parameter schemas. Before
prediction the child checks that its architecture descriptor and schema match
the digest supplied by the worker. The bundle has a separate integrity check.
Before storing a built-in model, the supervisor also compares the fitted
parameters, training policy and runtime in its bundle with the submitted job.

A single-slot analysis worker keeps one built-in predictor in a child process.
Consecutive jobs with the same bundle, inference policy and resource limits
reuse that predictor. Each attempt still verifies the bundle digest, gets a
private scratch directory and produces its own result and report. The worker
replaces the child on a model change, failure, cancellation or after 32 jobs.
An idle child exits after about one minute. External backends, diagnostics and
administrative jobs use a fresh process. Worker logs record `predictor_reused`
and `model_load_ms`, which includes integrity checks on a cache hit.

The supervisor validates the snapshot's content digest. The child checks
the exact stored bytes before decoding them. During prediction it retains
the immutable scalar fields in row order and checks them, the grouping and
the metadata before writing a result. The [input guard](../src/regimex/application/prediction_guard.py)
depends on the [fixed-width row invariant](../proofs/PredictionGuard.lean)
and applies only to these verified inputs.

Before reserving storage for a generated dataset, the worker derives the
seeds, split and market settings from the submitted recipe. It checks the
child's snapshots and settlement records against that plan. It does not need
to simulate the trades again.

During training, the child writes measured scores and losses to a file in its
attempt directory. The worker sends new rows to PostgreSQL in batches, checking
the attempt token before each write. The browser fetches rows after its last
cursor. Retrying a fit starts a new curve. On success, the worker commits the
metrics from the verified bundle in the same transaction as the model and the
completed run. The browser reads this result from PostgreSQL, so charts remain
available if the owner later deletes the candidate's weights.

Before storing an evaluation, the worker checks the reported scores against
the per-experiment counts. It also checks each reference grid, class duration
and transition count against the sealed annotations. These checks catch
inconsistent results without running inference a second time.

The public metrics endpoint follows the latest publication for the requested
model. It checks which evaluation the administrator approved and verifies the
report generation, model, dataset and references. New evaluation receipts also
bind the public metrics to a separate digest. Examples of missed intervals
stay in the private report.

**Simulator integration.** The simulator backend checks access to the run,
assembles its observations and holds the integration credential. Regimex checks
the delegated identity and owns the analysis, model and report. A client that
displays the chart alongside a saved result must match both to the same
snapshot. This lets each service keep its own database and release cycle.
See the [integration contract](integration.md).

**Offline reports.** The browser workspace reads jobs and history from the API.
A downloaded HTML report carries the observations, predictions and plotting
code it needs. Each in-app preview runs in a separate sandbox. The workspace
fetches the matching public Plotly library without credentials and shares it
with the report over a message channel. The report checks the library against
its own integrity hash and can load it directly if the workspace is unavailable.
The worker image embeds Plotly Basic. The API image serves both Basic and
the full library used by source builds and earlier images. It shares a
script only when the exact bytes match. Reports with a different library
keep their embedded copy. The CLI can also
build a [report directory](usage.md#read-a-report) from matching exports and results.

## Scaling Regimex

The API accepts and serves work. Analysis workers claim jobs from the same
PostgreSQL queue, and each runs one bounded computation at a time. Training has
its own queue. Any worker can schedule recovery. PostgreSQL deduplicates the
schedule and a maintenance worker repairs abandoned jobs using only the database.
This lets an operator add analysis capacity independently. PostgreSQL also commits
the intake record and queue delivery together.

### Add capacity on one host

Analysis replicas share the job queue and object store. Each replica has a
private work directory and model cache. The packaged backends run inference on
CPU. Registration fixes the model’s thread count and batch limit. When adding
workers, allow for the memory and CPU used by each predictor alongside the API
and database. [Compose capacity settings](deployment.md#configuration-and-capacity)

Queue wait and worker occupancy locate different bottlenecks. If queue wait
rises while the workers are occupied, compare throughput with another replica.
If requests slow down while workers are idle, inspect the API and PostgreSQL.
Group timings by `predictor_reused` to distinguish a fresh model load from
a warm prediction. [Analysis timings](analysis-timings.md) · [Load testing](load-testing.md)

Allow one PostgreSQL heartbeat connection per active analysis in addition to
the queue and storage connections. Each renewal checks readiness, locks the
operation and commits separately. The worker holds no heartbeat transaction
while running the model. It closes the connection when the attempt ends.

The API bounds its active requests, waiting requests and open connections. It
keeps separate capacity for readiness checks and reuses PostgreSQL connections
for reads. Each request still checks ownership and session revocation.
On a host with spare cores, [multiple API processes](deployment.md#configuration-and-capacity)
can share the listener. Sessions, permissions and quotas live in PostgreSQL.
Each process enforces its own HTTP limits and opens its own read pool.
The first Analyses visit loads history, published models, storage and pending
deletions in one read-only, repeatable-read transaction. Subsequent requests
can update each panel independently.
At HTTP capacity it can return `503` with `Retry-After`. A `429` on job
submission can mean the owner or integration has filled its queue quota. An
owner with a free slot may still wait behind other owners’ jobs. [Request and queue limits](access.md#request-and-queue-limits)

### Multiple application nodes

Use [the cluster overlay](multi-host.md) to run API replicas behind one
TCP pass-through load balancer and to place analysis, training and maintenance
workers on independent machines. PostgreSQL owns sessions, the job queue and
S3 write reservations. Worker attempts check ownership again before publishing.
The S3 provider retains immutable versions, while caches and staging stay
local to the nodes. All writers for a prefix must use the same database,
schema and limits. [Storage and recovery](storage.md#s3-storage)
