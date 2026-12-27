# Measuring the analysis service under load

To measure a running Compose or source deployment, [point k6 at a dedicated test instance](#running-against-an-existing-test-installation). To compare worker counts at a fixed resource budget, run the disposable stand from a source checkout. It starts its own PostgreSQL cluster, API and workers, registers the model, and records completed analyses and queue timings.

## Can 100 people use the workspace at once?

Run the signed-in workspace workload from a Linux source checkout with PostgreSQL
16 and k6 installed. Set `REGIMEX_PG_BINDIR` if the PostgreSQL binaries are
outside `PATH`. Supply a published model bundle. The command starts a temporary
loopback installation using the service's default HTTP limits. Its health
probes and fixture requests bypass system proxies and reject HTTP redirects.
If you interrupt the command or its driver exits unexpectedly, a separate
process stops the local services and removes the private session files.
The output directory retains the measurements collected so far.

```sh
sh scripts/load_test.sh --workspace --users 100 --duration-seconds 120 \
  --bundle release/models/tcn
```

Add `--bundle-web` to measure the browser modules shipped in the container.
This needs Node.js 24 and npm. The driver installs the locked build tools and
overlays the compiled modules and Plotly Basic in a temporary copy used by
the API and workers. The default serves the source modules and full Plotly
library. Check `bundle_web` in
`run.json` when comparing runs. Both modes use the same latency thresholds.

Each user signs in to a distinct account, uploads the same 256-step,
two-instrument experiment and submits an analysis. The two workers finish
these jobs before timing starts. k6 reads one prepared JSON result as the
reference for this run. This tests repeatability on a fixed input and model.
For model accuracy see the [evaluation protocol](quality.md).

The first visits arrive over 1.5 seconds. Each user's window starts at their
scheduled arrival and includes a cold open of the Analyses page. k6 fetches
the HTML, CSS and JavaScript dependency graph with up to six simultaneous
connections per user. It includes the HTML and HTTP module preload hints in
the first batch and downloads each module once. It requests gzip, checks the
SHA-256 digests after decompression and restores the session with
`GET /session?include=workspace`.
The response must preserve the owner, CSRF token and expiry and contain the
expected experiments, models, storage usage and pending deletions. Users then
read history and status, download results and wait 1.5
seconds between visits. One in ten also submits a job using a session cookie
and CSRF token.

Every user downloads the prepared result and opens its HTML preview during
the window. k6 checks the prediction grid and compares the saved result bytes
with the reference after masking only the analysis and snapshot UUIDs. The
preview must contain the same observations, predictions and result digest.
Each user downloads and verifies the Plotly library on their first preview.
Further previews in that workspace reuse the same library. Each new job has
three minutes from submission through verification of its result and preview,
including any time after the visit window. Final histories must agree with
the completed jobs.

`workspace_plotly_downloads` must match the user count.
`workspace_first_preview_ms` measures the time from the first preview request
through verification of its HTML, data and library. It excludes browser
rendering. `workspace_asset_requests` counts verified asset downloads.
`workspace_asset_bytes` sums the encoded body lengths of the
workspace HTML, CSS, JavaScript and one Plotly download per user. It excludes
HTTP headers, API results and report previews.

A pass requires all users to finish, distinct analysis and operation IDs, zero
failed HTTP requests and p95 below five seconds for the cold open. The
combined session and workspace read, experiments, history, status, result and preview
reads must each have p95 below one second. The `workspace_read_ms{name:workspace}`
metric counts one combined request per user.
Read latency includes connection waits for requests started in the window.
Setup and drain reads are excluded. Only fully checked visits completed in
the window count toward the minimum of one visit per three seconds on average
per user. For a 45-second check use `--duration-seconds 45`. For 100 users
this requires at least 1,500 visits, 10 new results and 110 verified previews.

`summary.json` records latency distributions and counts. `console.log` records
each user index, visit count and any new analysis and operation IDs. The runner
checks those records against the summary and the prepared IDs. `run.json`
records versions, bundle, CPU affinity, worker count, API processes, the request
limit per process and duration. Compare `--api-processes 1` with `--api-processes 2`
on the same host in separate output directories. Keep `--workers` fixed to hold
analysis capacity constant. To measure contention within each API process,
fix both counts and vary `--http-concurrency-limit`. It defaults to the service
setting and accepts values of at least two.

The runner
checks that every configured API process restored a session during the run and
writes counts by process ID to `api-processes.json`. An unplanned restart or a
missing response invalidates the run. If k6 reports a latency threshold
failure, the runner still verifies the completed sessions and saves the
counts when the records agree. The command still exits with an error.

By default the service and k6 share the caller's CPU allocation. To
isolate the load generator, start the stand under `taskset` and give k6 its own
logical CPU IDs via `--client-cpus`. The following command assumes logical CPUs
0–7 are on eight distinct cores.

```sh
taskset -c 0-3 sh scripts/load_test.sh --workspace --users 100 --client-cpus 4,5,6,7 \
  --bundle release/models/tcn
```

`cpu_ids` and `client_cpu_ids` record the effective placement of the service
processes and k6 respectively. Other programs on the host can use those CPUs,
so keep their load comparable across runs. Browser rendering and external
network latency need separate measurements.

### Replace API processes while users browse

Use `--reload-api` with at least two API processes. Reserve capacity for one
extra process and its database pool during each handover.

```sh
sh scripts/load_test.sh --workspace --users 100 --duration-seconds 120 \
  --api-processes 2 --reload-api --bundle release/models/tcn
```

After the first user completes a visit at least a third of the way through
their window, the runner sends one `SIGHUP` to the disposable API supervisor.
The pinned Uvicorn supervisor replaces its children one at a time on the same
listener. It waits for the new child to finish application startup and begin
listening before sending `SIGTERM` to its predecessor and waiting for it to
exit. If startup times out, Uvicorn keeps the old process and aborts the
reload. This check covers a same-version reload on one host. Listener
readiness does not probe `/health/ready` or test the database for each child.

All the usual thresholds apply. The original processes must restore the
sessions. Their counts remain in `api-processes.json`. The runner checks
the order of `api_started` and `api_stopped` events and requires a completed
signed-in analysis status read during replacement. Every new process must
then serve a status read after the last original stops and before the first
user's window ends. This excludes fixture setup and result draining.
`api-reload.json` records the timing and counts. A missing handover, a late
replacement or an incomplete shutdown fails the run. Allow a longer visit
window when increasing the number of processes.

## Prepare a resource-limited stand

Use a Linux account with a delegated cgroup v2 subtree. Set
`REGIMEX_LOAD_CGROUP_PARENT` to its absolute path under `/sys/fs/cgroup`,
or pass `--cgroup-parent`. The account must be able to create children and
move a child process from the launching shell's cgroup into them. The parent
must already have `cpu` and `memory` enabled in `cgroup.subtree_control`.
Each child needs `memory.swap.max`, `memory.peak` and `cgroup.kill`. The
driver configures only groups it creates. [Linux cgroup delegation](https://docs.kernel.org/admin-guide/cgroup-v2.html#delegation)

Install the project's pinned Python and uv versions, Grafana k6 and PostgreSQL
16. The stand finds `initdb` and `postgres` on `PATH` or through
`pg_config --bindir`. Set `REGIMEX_PG_BINDIR` to select a different binary
directory. Supply a saved model bundle, or use `release/models/tcn` from an
unpacked asset pack.

```sh
sh scripts/load_test.sh --stand --cgroup-parent "$REGIMEX_LOAD_CGROUP_PARENT" --bundle release/models/tcn
```

## Workloads

The default stand runs the matrix and sustained profiles. Select `--profile matrix` to compare worker counts, `--profile sustained` for fixed arrivals, or `--profile journeys` for [two-owner workloads](#two-owner-workloads). Use `--profile all` to run all three.

| Profile | Workload | Workers |
|---|---|---:|
| Matrix | Four simultaneous submissions, one per market. Repeat with 512 and 4,096 steps | 1 and 2 at each size |
| Sustained | New 512-step submissions at 6/min for two minutes, then allow outstanding jobs to finish | 2 by default |

Matrix and sustained runs reuse four two-instrument exports (seeds 42–45) and an
immutable model version. The timer starts after snapshot upload and one warm-up.
With two workers, only one worker is guaranteed to have seen the model. Supply
`--runtime-file PATH` to compare different thread counts or batch sizes.

k6 checks that every status response refers to the accepted analysis, queue
operation, snapshot and pinned model. It checks the result against the model
digests, decoder version for the recorded profile, source revision, instruments,
units and time grid. For every step it
checks normalized class probabilities. Decoded intervals must cover the input and represent each
unavailable interval with a null direction.

The whole stand, including PostgreSQL and k6, uses up to two available logical CPUs,
3 GiB of memory and zero swap by default. Use `--cpus`, `--memory-mib` and
`--http-concurrency-limit` to change the budget. By default an API process
handles eight active requests and can queue 128 more for up to two seconds.
The default transport capacity allows at least 800 open connections, including
idle browser connections. Uploads have their own bound within the request
queue. [HTTP limits](deployment.md#configuration-and-capacity)

The sustained executor schedules arrivals independently of completions. The default requests 12 analyses. To vary the arrival rate, window and client pool, run e.g.

```sh
sh scripts/load_test.sh --stand --profile sustained --rate-per-minute 12 \
    --duration-seconds 60 --max-vus 16 --bundle release/models/tcn
```

To compare worker counts, add `--sustained-workers 1 2`. Each count gets its own
installation, the same exports and a fresh arrival window, in the order given.
The option accepts distinct counts from 1 to 8. It applies only to the sustained
phase of `sustained`, `standard` or `all`. Check the cold and warm timings in
`comparison.md` before attributing a delay to queueing. Only one analysis
runs before the timed window, so another worker may still need to load the model.

Choose a whole number of arrivals (`rate × seconds / 60`), up to 100. A documented quota refusal counts separately from a verified result. An exhausted k6 client pool, unexpected HTTP response, incomplete drain, result mismatch or missed threshold fails the run. Compare queue samples from the two halves of the arrival window. Finishing all admitted work during the drain can coexist with a growing queue during arrivals.

k6 counts a failed status check or download on its first attempt. The user-facing CLI retries temporary read failures, so it can recover from an interruption that fails the load test.

## Two-owner workloads

For a disposable installation, run the following command. Each scenario gets a fresh
database, two idle user accounts, two analysis workers and the chosen resource budget.

```sh
sh scripts/load_test.sh --stand --profile journeys \
  --cgroup-parent "$REGIMEX_LOAD_CGROUP_PARENT" --bundle release/models/tcn
```

To repeat a single scenario on a fresh stand, use its name as the profile,
for example `--profile uploads`.

| Scenario | Traffic and completion condition |
| --- | --- |
| `contention` | One owner uploads a 4,096-step, two-instrument export and submits four analyses. The second uploads a 256-step, single-instrument export and submits a short analysis. Poll all five, verify downloads and repeat with the owners swapped. |
| `burst` | Both owners submit a simultaneous burst using fresh keys. Count explicit HTTP or queue capacity refusals, verify every accepted result, then submit a fresh job for each owner after the queue drains. |
| `replay` | Repeat an upload, send two concurrent submissions with the same key, replay after completion and verify exactly one new entry in the existing snapshot history. Reuse that key for different input and check the conflict. The second owner's key remains independent. |
| `browse` | Prepare one complete analysis per owner. Two virtual users make 12 visits in total, loading experiment history, analysis details and the HTML report. |
| `cancel` | Cancel a long analysis, check its terminal state and the absence of published output, and complete a short job for the other owner. A passing run must observe a cancellation. |
| `uploads` | Concurrently upload a short and a long export for both owners. Repeat the four uploads, check ownership and stable snapshot IDs, then analyse two of the snapshots. |

The runner records the planned seeds, grid sizes and instrument counts in
`inputs.json` before generating the exports. Each completed input gains its digest
as soon as it is saved. Before submitting work, k6 checks each file against the
recorded digest, grid size and instrument count.
The runner checks the expected jobs by owner and input kind, one latency
sample per verified result and an empty queue for each owner after the run.
In a burst, the two checks after the queue drains appear as `first-recovery`
and `second-recovery`, separate from the initial requests.
A burst defaults to four submissions per owner. The stand accepts
`--burst-per-owner 2` through `12`. If a later request fails, each scenario
checks the jobs it has already admitted and reports the original failure.
The two-owner scenarios use bounded
iterations. Use the sustained profile to find the arrival rate a deployment can
maintain over time.

Against an existing **test** installation, use tokens for two dedicated idle
owners and a published model version. The script checks that the same upload
receives different snapshot IDs for the two accounts. The snapshots and
analyses persist on the installation.

```sh
export REGIMEX_LOAD_TOKEN_FILE=var/load-instance/first-user.token
export REGIMEX_LOAD_SECOND_TOKEN_FILE=var/load-instance/second-user.token
export REGIMEX_LOAD_MODEL=tcn-0.1.0
export REGIMEX_LOAD_PORT=8000
sh scripts/load_test.sh --journeys contention
```

Use `--journeys all` to run the suite, or substitute a scenario name from the
table. Set `REGIMEX_LOAD_BURST_PER_OWNER` to change burst size on an existing
installation. For a multi-node test, direct traffic to the load balancer using
`REGIMEX_LOAD_SCHEME=https`, `REGIMEX_LOAD_HOST`, and `REGIMEX_LOAD_PORT`.
For a local HTTP installation, the runner also accepts IPv4 loopback addresses
and `[::1]`. For HTTPS, use the certificate hostname and set `SSL_CERT_FILE` when it uses a private CA.

Each scenario directory contains `journey.json` (outcome counts), `summary.json`
(k6 thresholds and timings), and `points.jsonl` (individual samples).
`journey_upload_ms` times the upload HTTP exchange. `journey_submit_to_result_ms`
ends at the return of the result download. Each submitted analysis has a
three-minute deadline, including its final poll and download. `journey_upload_to_result_ms` includes
the initial upload in a contention round. Check the `owner` and `kind` tags to
compare the delays for each participant. `long_jobs_active_at_short_intake`
counts the submitted long jobs still active when the client queries the queue
right after the short submission. The disposable stand also writes exact median
queue wait by scenario, owner and input kind to `timings.json`, including
verified results from a scenario that later failed. It checks the inference
settings in the returned JSON against the runtime used to configure the stand. The client-only
runner works without database access.

## Results and cleanup

Open `comparison.md` in the printed output directory. It reports completed
jobs, latency, peak memory and HTTP failures for each cell. The runner exits
nonzero on a failed cell and keeps partial results. Use a new `--output DIR`
to choose where the stand saves its artifacts.

| File | What to inspect |
| --- | --- |
| `run.json`, cell `envelope.json` | Model and runtime digests, workload parameters, versions and actual CPU/memory limits. Matrix and sustained input hashes are in `run.json`. Journey seeds and hashes are in the cell's `inputs.json`. |
| `comparison.json` | Machine-readable outcomes, queue samples and available stage timings. A missing measurement is reported as unavailable. |
| Cell k6 summary and points | Per-request timings and HTTP statuses, including the failing route. Matrix and sustained files use the phase name, e.g. `sustained.json` and `sustained-points.jsonl`. Journey files are `summary.json` and `points.jsonl`. |
| Cell `timings.json` | Queue wait, worker time, model loading, prediction and report generation. Use `jobs.jsonl` for matrix or sustained submissions and `verified.jsonl` for completed journey jobs. [Timing definitions](analysis-timings.md) |

A four-job p95 describes that batch. Use longer fixed-arrival runs to characterize
tail latency. Peak memory includes page cache and setup. The supervisor stops
each cell and waits for the cgroup to empty before removing credentials, database
files and objects. If cleanup cannot verify shutdown, it reports the retained
private directory and cgroup.

The stand records the installed package version as `versions.regimex` and the
source checkout's declared version as `versions.source_version`. If they
differ, sync the environment before comparing runs from that checkout.

## Time generation, annotation and offline reports

Run the offline benchmark on an idle machine to separate local computation from
queueing and network time. The `sample` command times exchange generation through
sealing the snapshot, then times automatic annotation of the same original grid.
The `report` command takes a saved export and its matching analysis result and
writes the full report to a fresh directory on each run.

```sh
uv run --locked --extra ml python scripts/benchmark_snapshot_workflows.py \
  --repeats 7 sample --seed 314159 --steps 1024 --instruments 1
uv run --locked --extra ml --extra viz python scripts/benchmark_snapshot_workflows.py \
  --repeats 7 report var/run.json var/result.json
```

Each operation has one warm-up. The JSON contains all timed samples in milliseconds,
their median and a digest of the output. The report digest covers its file manifest.
Compare the same inputs, dependencies and CPU allocation across revisions and check
that the output digests match. For worker and HTTP measurements use the service
workloads above, which also include persistence and retrieval.

## Measure the cost of a fresh inference process

Run the offline comparison on a CPU with the release bundle installed.

```sh
uv run --locked --extra ml python scripts/benchmark_inference_process.py
```

The script generates four 512-step, two-instrument exports with seeds 42–45
and verifies the pinned `tcn-0.1.0` bundle. Each export runs first in its own
process, then all four run sequentially in a new process that loads the model
once. Both modes use one inference thread. The command checks each snapshot
identity, original grid size and the byte-for-byte agreement of the probabilities.
The JSON records the generator and installed Regimex versions. To check for
order effects from filesystem caching, repeat the command with `--first reused`.
The `first_mode` field identifies each run's order.

Compare `fresh_total_wall_ms` with `reused_process.wall_ms` for the whole
batch, including interpreter startup. Each process also records bundle
restoration, per-export parsing and backend prediction times. The reused process
revalidates the bundle's files before each subsequent job, as the analysis worker
does. These reads appear under `reverify_ms`. The initial check is included in
`restore_ms`. Linux reports the peak resident memory of the inference program
when `/proc/self/status` is available. To measure queueing, report
rendering, network traffic and publication, use the service workloads above.
For a service comparison, run the same sequential workload against one analysis
worker twice. Use `regimex service worker --queue analysis --fresh-process` for
the first run and omit `--fresh-process` for the second. Compare
`analysis_child_finished` log records. `predictor_reused` distinguishes a fresh
load from digest verification of an already loaded predictor.

## Running against an existing test installation

For a single owner, use a dedicated idle test account with a published model
and an analysis worker. The default command runs one warm-up, four serial
analyses and four parallel analyses. Each analysis has three minutes from submission
through result download. The serial phase allows this time for each job in turn.
These jobs persist in the installation.
Supply the concrete version from **Training** or the imported bundle manifest.

```sh
export REGIMEX_LOAD_TOKEN_FILE=var/credentials/user.token
REGIMEX_LOAD_MODEL=$(python3 -c 'import json; print(json.load(open("release/models/tcn/manifest.json"))["model_version_id"])')
export REGIMEX_LOAD_MODEL
```

For a test deployment following the [Compose guide](deployment.md#start-the-service), use the public CA certificate that signed the server certificate. This command connects to `https://localhost:8443` and verifies the certificate for `localhost`.

```sh
REGIMEX_LOAD_SCHEME=https \
  SSL_CERT_FILE="$PWD/var/secrets/api-ca.crt" sh scripts/load_test.sh
```

For a deployment started with the [source setup](development.md#start-locally), use its HTTP port 8000.

```sh
export REGIMEX_LOAD_PORT=8000
sh scripts/load_test.sh
REGIMEX_LOAD_RATE_PER_MINUTE=12 REGIMEX_LOAD_DURATION_SECONDS=60 \
    sh scripts/load_test.sh --sustained
```

With `--sustained`, `REGIMEX_LOAD_MAX_VUS` sets the preallocated client pool. Use `REGIMEX_LOAD_MAX_RESULT_MS` to impose a submit-to-download latency threshold.

Each phase checks its accepted count against the analysis IDs returned to
all virtual users. Reusing an ID within or across phases fails the run. The
printed output directory contains the k6 summaries and a `jobs.jsonl` list
that records each ID once, under the phase that first received it.
