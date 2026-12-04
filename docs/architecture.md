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
first, so it can be reused if analysis submission fails. Both paths enqueue
the same worker task. [Simulator request sequence](integration.md#request-sequence)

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
| HTTP | `api.py`, `auth_api.py`, `admin_api.py`, `benchmark_api.py`, `integration_api.py`, `deletion_api.py` | Authenticate requests, validate inputs and call application workflows |
| Shared HTTP contracts | `http_json.py`, `api_operations.py` | Parse strict JSON request bodies, describe them in OpenAPI and expose the same job representation across routes |
| Workflows | `application/` | Check access, manage snapshots and jobs, train and publish model versions |
| Persistence | `infrastructure/` | Database transactions, migrations, queue and object storage |
| Workers | `service_worker.py`, `computation_worker.py` | Claim tasks, supervise child processes and recover unfinished work |
| Scientific code | `model_registry.py`, `backends/`, `directions.py`, `segmentation.py`, `evaluation.py` | Restore models, prepare features, decode predictions and measure quality |
| Inputs and artifacts | `exports.py`, `data_catalog.py`, `model_bundles.py`, `analysis_result.py` | Validate exports, dataset membership, model bundles and saved predictions |
| Generator | `market.py`, `market_sampling.py`, `market_export.py` | Simulate a sampled market and build the same export format for the CLI and generated datasets |
| Service reports | `application/report.py`, `application/analysis_comparison.py`, `templates/` | Render a single analysis or compare two completed analyses of the same saved snapshot |
| Report directories | `visualization.py`, `comparison.py` | Render saved predictions across experiments or compare model evaluations |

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

A single-slot analysis worker keeps one built-in predictor in a child process.
Consecutive jobs with the same bundle, inference policy and resource limits
reuse that predictor. Each attempt still verifies the bundle digest, gets a
private scratch directory and produces its own result and report. The worker
replaces the child on a model change, failure, cancellation or after 32 jobs.
An idle child exits after about one minute. External backends, diagnostics and
administrative jobs use a fresh process. Worker logs record `predictor_reused`
and `model_load_ms`, which includes integrity checks on a cache hit.

During training, the child writes measured scores and losses to a file in its
attempt directory. The worker sends new rows to PostgreSQL in batches, checking
the attempt token before each write. The browser fetches rows after its last
cursor. Retrying a fit starts a new curve. On success, the worker commits the
metrics from the verified bundle in the same transaction as the model and the
completed run. The browser reads this result from PostgreSQL, so charts remain
available if the owner later deletes the candidate's weights.

**Simulator integration.** The simulator backend checks access to the run,
assembles its observations and holds the integration credential. Regimex checks
the delegated identity and owns the analysis, model and report. A client that
displays the chart alongside a saved result must match both to the same
snapshot. This lets each service keep its own database and release cycle.
See the [integration contract](integration.md).

**Offline reports.** The browser workspace reads jobs and history from the API.
A downloaded HTML report carries the observations, predictions and plotting
code it needs. The in-app preview can reuse a cached copy of Plotly when its
bytes match the version embedded in the report. The CLI can also build a report
directory from matching exports and saved results. See [using reports](usage.md#read-a-report).

## Scaling Regimex

The API accepts and serves work. Analysis workers claim jobs from the same
PostgreSQL queue, and each runs one bounded computation at a time. Training and
maintenance have their own workers. These process boundaries let an operator
add analysis capacity independently and keep model imports out of the web
process. PostgreSQL also commits the intake record and queue delivery together.
A separate message broker would require another mechanism for that guarantee.

### Add capacity on one host

For an existing installation, set the desired worker count and resources in the
project's `.env`. Run Compose from the deployment directory with the same project
name and files used at startup. For [S3 storage](deployment.md#s3-profile),
keep `COMPOSE_FILE=compose.yaml:compose.s3.yaml` in the environment.

```sh
docker compose --profile service up -d --wait --no-deps analysis-worker
```

Each replica has a separate work directory, model cache and health identity.
All replicas share the job queue and the configured object store.

| Setting | Default | Effect |
| --- | --- | --- |
| `REGIMEX_ANALYSIS_REPLICAS` | 1 | Number of analysis worker containers |
| `REGIMEX_ANALYSIS_WORKER_CPUS` | 2 | CPU quota per replica, fractional values allowed |
| `REGIMEX_ANALYSIS_CPUSET` | All CPUs available to the container | Optional CPU IDs, for example `2-3`, for the workers and their computation children |
| `REGIMEX_ANALYSIS_WORKER_MEMORY` | 8g | Container memory limit per replica, including its cache, scratch and child |

When running from source, additional worker processes need distinct
`REGIMEX_WORK_ROOT` values. Use the same database, object store and storage
limits. Stop all replicas before [offline maintenance](storage.md#stop-writers-before-maintenance).

Compare completed analyses per minute, queue delay, worker occupancy and peak
memory while varying replica count. For a comparison at constant resources,
keep the combined worker CPU and memory budgets fixed. For an expansion, leave
headroom for PostgreSQL, the API and administrative work. The model's thread
count is set on registration. More threads and more workers can compete for the
same CPUs.

If upload or polling latency rises while workers have spare capacity, measure
the API and database separately. Each API process admits up to
`REGIMEX_HTTP_CONCURRENCY_LIMIT` active requests. A request holds its slot
until the response finishes. The workspace HTML, static assets and liveness
probe bypass this limit. Concurrent requests for the same browser module
share a file lookup. Up to 64 distinct resource lookups can wait or run at
once, with an extra lookup available for the workspace HTML. Later visits
revalidate the file. Readiness uses
a separate database-check thread and can take one extra HTTP slot when
ordinary slots fill. Ordinary requests arriving together can wait up to two seconds
for an active slot. Readers and submitters acquire slots in arrival order.
The queue holds up to `REGIMEX_HTTP_QUEUE_LIMIT` requests. Requests with more
than 4 KiB of declared body data or a streaming upload share a smaller allowance
within that queue, equal to one batch of active requests. The application reads
their bodies only after admission. When the queue is full or the wait expires,
the API returns `503 capacity_limit` with `Retry-After`.

Each API process reuses read-only PostgreSQL connections for frequent session,
history and analysis reads. Each checkout still checks the restore state.
Session revocation and ownership checks consult the database on each request.
The pool has a separate connection budget. Before raising either limit, check
memory, database connections and latency under a representative load.
If Uvicorn logs `Exceeded concurrency limit`, it has reached the separate
`REGIMEX_HTTP_CONNECTION_LIMIT`, which also counts idle keep-alive sockets.
When a submission returns `429 capacity_limit` because the queue
quota is full, wait for an outstanding job to finish. Both analysis and admin
intake count the owner's queued, running and cancellation-requested operations.
By default, analysis intake refuses new work at eight outstanding operations
and admin intake at four. An integration also has a limit of 32 outstanding
analyses across its users. See [request and queue limits](access.md#request-and-queue-limits).

Analysis jobs share a priority. A free worker claims the ready, unlocked
delivery with the lowest job ID. An owner with room in their quota can still
wait behind another owner's backlog.
Two workers can serve the same owner when that owner is the only one waiting.

The fixed-arrival and burst measurements use a dedicated installation. The
[multi-owner workload](load-testing.md) adds contention between long and short
jobs, repeated submissions, uploads and result reads. Compare waiting time
for each owner alongside overall completions.

### Multiple application nodes

Use [the cluster overlay](multi-host.md) to run API replicas behind one
TCP pass-through load balancer and to place analysis, training and maintenance
workers on independent machines. PostgreSQL owns sessions, the job queue and
S3 write reservations. Worker attempts check ownership again before publishing.
The S3 provider retains immutable versions, while caches and staging stay
local to the nodes. All writers for a prefix must use the same coordination
mode, database, schema and limits. [Storage and recovery](storage.md#s3-storage)

### Accelerators and resident models

The packaged backends support CPU inference. Neural backends use the CPU build
of PyTorch. Model registration pins the device, thread count and batch limit.
[Saved models](models.md#saved-models)

For timing comparisons, group jobs by `predictor_reused` to distinguish a
resident predictor from a fresh load. Use `backend_predict_ms` to isolate the
predictor call from interval decoding and result serialization. A GPU deployment
would also need a compatible worker image and device-aware queue routing.
[Analysis timing measurements](analysis-timings.md)

### Export encoding

The simulator and browser use JSON. The content digest binds the validated
[export representation](integration.md#export-contract). An offline comparison
on four two-instrument 4,096-step exports produced 9,555,637 bytes as JSON,
570,734 bytes as gzip-compressed JSON and 456,804 bytes with typed Protobuf
rows, JSON metadata and gzip. Median CPU time to read and validate a compressed
export was 318 ms for JSON and 342 ms for that prototype. The current HTTP
contract accepts uncompressed JSON.
