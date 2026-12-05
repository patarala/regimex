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

Simulator intake combines upload and submission. It saves the snapshot first so the
caller can reuse it after a failed submission. Replaying a submission returns the
original job and pinned model. Comparisons require access to both analyses of the
same snapshot. [Simulator request sequence](integration.md#request-sequence)

The worker renews its claim while downloading inputs, computing and saving the
report. Both renewal and recovery use the PostgreSQL clock, so workers on
different hosts share the same timeout. A retry gets a new attempt token. The
database checks the token and cancellation state in the transaction that
makes a result visible. If cancellation wins, the job ends as cancelled and
the report stays unpublished.

## Where to find the code

The [source tree](../src/regimex/) groups browser controls in `web/`, workflows in
`application/`, persistence in `infrastructure/` and model implementations in
`backends/`. The [queue worker](../src/regimex/service_worker.py) supervises the
[computation child](../src/regimex/computation_worker.py). For a single saved
analysis, start with the [service report renderer](../src/regimex/application/report.py).
The [CLI report renderer](../src/regimex/visualization.py) builds directories for
multiple experiments.

## Why the components are separate

**Queues and storage.** Procrastinate uses PostgreSQL, so accepting a job and
enqueuing it succeeds or rolls back in one transaction. Analysis, administrative
work and maintenance have separate queues. An administrator can train a model
without occupying an analysis worker. Files can be written before a transaction
commits. Downloads therefore check the database record for ownership and
publication. On deletion, the database removes access first. Storage usage
drops after cleanup succeeds.

A computation child restores weights, preprocessing and decoder settings for the
pinned model. A single-slot worker can reuse a verified predictor across compatible
attempts. Each attempt gets its own scratch space and rechecks the bundle digest.
The [worker supervisor](../src/regimex/analysis_process.py) controls reuse.

Training progress belongs to the current attempt. The worker commits final metrics
with the verified model and completed run so deleting candidate weights later still
leaves the training chart available. [Training API](api.md#3-train-and-publish)

**Simulator integration.** The simulator backend checks access to the run,
assembles its observations and holds the integration credential. Regimex checks
the delegated identity and owns the analysis, model and report. A client that
displays the chart alongside a saved result must match both to the same
snapshot. This lets each service keep its own database and release cycle.
See the [integration contract](integration.md).

Downloaded HTML embeds observations, predictions and plotting code for offline
use. The in-app preview can share cached plotting code after checking its digest.
[Using reports](usage.md#read-a-report)

## Scaling Regimex

Each analysis worker claims one bounded computation at a time. Separate training
and maintenance queues let operators add analysis capacity independently and keep
scientific imports out of the web process.

### Add capacity on one host

For an existing installation, set the desired worker count and resources in the
project's `.env`. Run Compose from the deployment directory with the same project
name and files used at startup. For [S3 storage](deployment.md#s3-profile),
keep `COMPOSE_FILE=compose.yaml:compose.s3.yaml` in the environment.

```sh
docker compose --profile service up -d --wait --no-deps analysis-worker
```

Set `REGIMEX_ANALYSIS_REPLICAS` for the worker count. Each replica shares the
queue and store and has its own cache, work directory and health identity.
The [Compose service](../compose.yaml) defines its CPU, CPU-set and memory defaults.

When running from source, additional worker processes need distinct
`REGIMEX_WORK_ROOT` values. Use the same database, object store and storage
limits. Stop all replicas before [offline maintenance](storage.md#stop-writers-before-maintenance).

Compare completed analyses per minute, queue delay, worker occupancy and peak
memory while varying replica count. For a comparison at constant resources,
keep the combined worker CPU and memory budgets fixed. For an expansion, leave
headroom for PostgreSQL, the API and administrative work. The model's thread
count is set on registration. More threads and more workers can compete for the
same CPUs.

If uploads or polling slow down while workers have spare capacity, measure HTTP
admission and database connections separately. An API process can return
`503 capacity_limit` before a worker sees the job. Inspect the HTTP queue,
active-request and transport limits when diagnosing refusals.
[Configuration and capacity](deployment.md#configuration-and-capacity)

An owner with room in their pending-job quota can still wait behind another
owner's backlog. Compare both owners' queue delays and overall completions.
[Request and queue limits](access.md#request-and-queue-limits) ·
[Two-owner workloads](load-testing.md#two-owner-workloads)

### Multiple application nodes

API replicas share PostgreSQL sessions and jobs. All writers to an S3 prefix
must share its coordination mode, database, schema and limits. Model caches
and staging can stay local to the worker. [Multi-host deployment](multi-host.md) ·
[Storage and recovery](storage.md#s3-storage)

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
