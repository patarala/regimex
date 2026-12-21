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
and its pinned model. The API reads job metadata even when the predictions are
already available. A result download reads the saved JSON, checks its digest
and validates its snapshot and model identities.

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

Paths below are relative to `src/regimex/`.

| Area | Code | Responsibility |
| --- | --- | --- |
| Browser | `web/` | Analysis, model training and integration connection management |
| HTTP | `api.py`, `api_workspace.py`, `auth_api.py`, `admin_api.py`, `benchmark_api.py`, `integration_api.py`, `deletion_api.py` | Authenticate requests, validate inputs and call application workflows |
| Shared HTTP contracts | `http_json.py`, `api_operations.py` | Parse strict JSON request bodies, describe them in OpenAPI and expose the same job representation across routes |
| Workflows | `application/` | Check access, manage snapshots and jobs, train and publish model versions |
| Persistence | `infrastructure/` | Database transactions, migrations, queue and object storage |
| Workers | `service_worker.py`, `computation_worker.py` | Claim tasks, supervise child processes and recover unfinished work |
| Administrative jobs | `application/admin_inputs.py`, `application/dataset_generation.py`, `application/admin_computation.py`, `application/admin_results.py` | Check private inputs, generate datasets and references, train or verify models, and check receipts before publication |
| Scientific code | `model_registry.py`, `backends/`, `directions.py`, `segmentation.py`, `trend_partition.py`, `trend_fit.py`, `duration_decoder.py`, `evaluation.py` | Restore models, prepare features, decode predictions and measure quality |
| Inputs and artifacts | `exports.py`, `data_catalog.py`, `model_bundles.py`, `analysis_result.py` | Validate exports, dataset membership, model bundles and saved predictions |
| Generator | `market_sampling.py`, `market.py`, `order_book.py`, `market_journal.py`, `market_export.py` | Draw participant events, settle orders, record optional execution details and export observations |
| Service reports | `application/report.py`, `application/analysis_comparison.py`, `templates/` | Render a single analysis or compare two completed analyses of the same saved snapshot |
| Report directories | `visualization.py`, `comparison.py` | Render saved predictions across experiments or compare model evaluations |
| Model evaluation | `evaluation.py`, `evaluation_contracts.py`, `score_contracts.py`, `infrastructure/evaluation_records.py` | Calculate metrics and check the evidence used for publication and comparison |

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

At discovery each process records the installed parameter schemas. Before
prediction the child checks that its architecture descriptor and schema match
the digest supplied by the worker. The bundle has a separate integrity check.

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
Reports with a different library keep their embedded copy. The CLI can also
build a [report directory](usage.md#read-a-report) from matching exports and results.

## Scaling Regimex

The API accepts and serves work. Analysis workers claim jobs from the same
PostgreSQL queue, and each runs one bounded computation at a time. Training and
maintenance have their own workers. These process boundaries let an operator
add analysis capacity independently and keep model imports out of the web
process. PostgreSQL also commits the intake record and queue delivery together.
A separate message broker would require another mechanism for that guarantee.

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
local to the nodes. All writers for a prefix must use the same coordination
mode, database, schema and limits. [Storage and recovery](storage.md#s3-storage)
