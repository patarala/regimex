# Working on Regimex

Run commands from the checkout root. The project pins Python in
[`.python-version`](../.python-version) and uv in [`pyproject.toml`](../pyproject.toml).
Install the locked development dependencies and run the core checks.

```sh
uv sync --locked
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked pytest
```

To work on one behavior, pass a test file or a pytest node ID. For example,
`uv run --locked pytest tests/test_exports.py` exercises the export contract.
Optional integrations report skips when their dependencies or services are
unavailable. The [architecture guide](architecture.md#where-to-find-the-code)
maps each part of the service to its source files.

When [running from source](development.md#start-locally), edit the workspace HTML,
JavaScript or CSS under `src/regimex/web/` and reload the browser. The API
reads these files on request, including newly added top-level modules. The
browser loads each workspace section on its first visit. On reload it rechecks
cached JavaScript and CSS with the server and downloads changed files. Changes
to Python handlers take effect when you restart the API process.

The API image [bundles the workspace](../deploy/web/build.mjs) with Rollup.
It keeps a separate entry point for each section and shares `ui.js` across
them. Node.js runs only during the build. The source checkout and the
standalone Python wheel serve individual modules. For Compose, follow the
[component update procedure](deployment.md#update-individual-components).

The same build packages [Plotly Basic](https://github.com/plotly/plotly.js/blob/main/dist/README.md#plotlyjs-basic)
for the API and worker images. When adding a chart, check its trace types
against that bundle. The complete browser suite opens two sandboxed reports
with the packaged library. Standalone Python installations use the full
library from the `viz` extra.

## Look up an entry point

[`scripts/locate.py`](../scripts/locate.py) prints checkout paths and line
numbers. Give it a method and path, a command name without arguments, or
a built-in model ID.

```sh
uv run --locked --extra service python scripts/locate.py GET '/api/v1/training-runs/{run_id}/metrics'
uv run --locked python scripts/locate.py regimex service connections key-revoke
uv run --locked python scripts/locate.py model routed-experts
```

Omit the name after `model` or `regimex service` to list the choices.
HTTP lookup assembles the routes with temporary local settings. It accepts
concrete IDs and templates such as `/training/{run_id}` or
`/training/{run_id:uuid}`, including delegated simulator routes and
previews. Indented lines show direct calls on services captured by the
handler. The lookup does not send a request, run a CLI action or load weights.
Use the [code map](architecture.md#where-to-find-the-code) for related
tests and downstream jobs.

## Checks by change

| Change | What to run |
| --- | --- |
| Model features, training or inference | Run the affected backend tests, e.g. `uv run --locked --extra ml pytest tests/test_adaptive_backend.py`. The baseline and TCN suites are `tests/test_baseline_backend.py` and `tests/test_tcn_backend.py`. For update-based TCN training, include `tests/test_fixed_update_tcn.py`. |
| Interval decoding | Run `tests/test_segmentation.py` and `tests/test_deterministic_decoding.py` to check saved profiles against independent path searches. |
| Python types, including optional dependencies | `uv run --locked --all-extras --all-groups mypy` |
| Workspace or report controls | `node --experimental-vm-modules --test tests/*.test.cjs`. Run the affected `tests/browser/` suite with Chromium to check layout, navigation or offline reports. |
| Analysis API or simulator export | Check the [integration contract](integration.md), `tests/test_simulator_gateway_integration.py` and the adapter in the simulator fork. For intake, polling or result changes, run `node --experimental-vm-modules --test tests/load_analysis.test.cjs` and a [k6 workload](load-testing.md#workloads) on a dedicated test instance. |
| Workspace startup, request admission or database read pooling | Run the [concurrent workspace workload](load-testing.md#can-100-people-use-the-workspace-at-once) to check cold opens, read latency, submissions and completed results across distinct accounts. |
| PostgreSQL, queue, backup or object storage | Use the [integration test setup](storage.md#integration-test-setup) for a disposable database, recovery tools and the HTTPS S3 fixture. |
| Dependencies or packaging | After changing scientific dependencies, run the scientific imports and CPU tensor check in CI. After changing package contents, run `uv build --no-build-isolation` and test the installed wheel outside the checkout. [CI commands](../.github/workflows/ci.yml) |
| Container startup or deployment | Follow the [container smoke test](deployment.md#verify-a-container-installation) to run an analysis and restore it into a fresh deployment. |
| Documentation | Follow the changed links from the README and run the examples with their stated prerequisites. Check model parameters against the backend and scores against the named evaluation. |

For browser tests, install the full Chromium build in the Playwright environment.
The tests run headlessly and exercise native navigation between tabs.
On Linux with the browser's system libraries installed, run e.g.

```sh
uv run --locked --group browser-test playwright install --no-shell chromium
REGIMEX_REQUIRE_BROWSER_TESTS=1 uv run --locked --all-extras --group browser-test \
  pytest tests/browser/test_web_startup_browser.py
```

### Check an algorithm proof

For each [Lean proof](../proofs/), check the theorem's assumptions against the
Python implementation. For example, the [benchmark overlap proof](../proofs/ExposureOverlap.lean)
shows that when a candidate's seeds identify their generator, at most two
history lookups per candidate key suffice. The [registry tests](../tests/test_benchmarks.py)
also cover older records whose seeds omit the generator. To time a single candidate
against 10,000 indexed experiments, run
`PYTHONHASHSEED=11 uv run --locked python scripts/benchmark_exposure_lookup.py`.
The timer starts after the history has been indexed.

With `elan` installed, run the following command from the checkout root.
The [toolchain file](../proofs/lean-toolchain) selects the compiler. An existing
installation of that Lean version on `PATH` also works offline.

```sh
sh proofs/check.sh
```

The [proof workflow](../.github/workflows/proofs.yml) runs the same command when
proof files or the workflow change. Lean is a development tool used only for this check.

## Review a user journey

Pick an outcome you can observe, such as opening two saved analyses for comparison.
In a Chromium test, hold the first status response, navigate or change the selection,
then release the response. Repeat with a temporary failure and a retry. Check the URL,
both selected IDs and the controls that are still usable. For owner-scoped views, try
signing out and signing in as a different owner before the response arrives.
[Example upload, worker and downloads](../tests/browser/test_analysis_service_browser.py) ·
[Comparison recovery test](../tests/browser/test_analysis_workspace_browser.py) ·
[Training preparation tests](../tests/browser/test_training_preparation_browser.py)

For a slow read, vary the amount of unrelated history while keeping the requested
record fixed. In disposable PostgreSQL, compare `EXPLAIN (ANALYZE, BUFFERS)`
for the two populations. Record rows visited and the size of the returned document
as well as elapsed time. Check the result using the normal API route, including a
request from another owner. The [evaluation repository tests](../tests/test_admin_repository.py)
include a large report and a separate read of its stored object reference.

## What CI runs

CI runs on pull requests into `main` and direct pushes to `main`. On these
events it checks local documentation links and selects Python, integration,
container and Lean jobs from the changed files. Release branches run the full
suite. A plain push to a topic branch can be checked locally or with
**Actions → CI → Run workflow**. Leave **full checks** selected for a release
candidate. Use the aggregate **CI result** job as the required branch check.
On a release branch, the summary compares each successful job with the
corresponding job on the previous tagged release. For complete runs it shows
the elapsed time across the parallel checks and the sum of their durations.
Both figures exclude job selection and the final status check.

On a push to `main`, CI always checks documentation and any changed workflows.
The first attempt can reuse the other selected jobs if they all passed in
one attempt on the same Git tree, even when a merge changed the commit ID.
CI looks among the last 20 runs for a push to the matching release branch,
a manual run or a pull request from this repository. For a pull request,
both its head tree and the merge tree checked out by the runner must match
`main`. If the base branch advanced and those trees differ, CI runs the jobs.

CI compares update times so a later failure, including one on `main`, rules
out an older success. It runs the selected jobs if another matching run is
still active, the latest update is ambiguous, or it cannot verify and link
the exact attempt in the Actions summary. Use **Re-run all jobs** on the
`main` run to repeat the selected checks. To run the entire suite, dispatch
CI with **full checks**.

The optional pre-commit hooks run Ruff on the Python files in the commit.
Run the CI entry points from the checkout root:

```sh
sh scripts/ci/check.sh fast
uv run --locked --only-group docs-test python scripts/ci/check_docs.py
sh proofs/check.sh
```

The fast and full integration suites need Node.js 24, npm and uv. The full
run checks that pytest can collect tests with `queue-test`, `service` and
`ml` installed separately. It then builds the workspace with the locked
dependencies in `deploy/web/` and runs the suite once with all extras,
using Chromium for the bundled sections.

On GitHub the Python job runs `sh scripts/ci/check.sh browser` after packaging.
It covers `tests/browser/`, including the live training and analysis workflows.
The scientific job runs `sh scripts/ci/check.sh backend` on the rest of the
suite in parallel. Each job has its own PostgreSQL and HTTPS S3 fixtures.
Quick checks stop after the fast suite and need neither service.
A targeted test
uses the source modules unless `REGIMEX_TEST_WEB_BUNDLE` points to a directory
made by `build.mjs`.

The two suites keep separate environments in
`var/ci/`, so installing ML dependencies for development leaves the fast test
selection reproducible. Set `UV_PROJECT_ENVIRONMENT` to choose another check
environment. For the integration suite, prepare a
[disposable PostgreSQL database and test clients](storage.md#integration-test-setup)
and install the Chromium runtime. With `REGIMEX_TEST_DATABASE_DSN` pointing
at that database, run:

```sh
uv run --locked --group browser-test playwright install --with-deps --no-shell chromium
sh scripts/ci/check.sh integration
```

The local command defaults to one process. CI uses `REGIMEX_TEST_WORKERS=auto`
to run whole files in parallel on up to four CPUs. Each worker can start
Chromium and model processes. Set an explicit count such as
`REGIMEX_TEST_WORKERS=2` on a machine with limited memory.

CI puts its disposable PostgreSQL data directory on tmpfs. To reuse a migrated
template on your own test cluster, set `REGIMEX_TEST_DATABASE_CLONES=1`.
Without `CREATEDB`, service tests migrate a fresh schema instead. Offline
restore tests require that privilege to create an empty target database.

To run a single integration test, append its pytest node ID. The script starts
its own HTTPS S3 fixture and checks the scientific imports and Python types.
Use the [Compose smoke test](deployment.md#verify-a-container-installation) for
an end-to-end backup, restore and saved-model analysis.

## Start locally

To run from source, use Linux with Python 3.14.4, uv 0.13.0 and PostgreSQL 16.
A PostgreSQL administrator can create the role and database on a running server.

```sh
sudo -u postgres createuser --pwprompt regimex
sudo -u postgres createdb --owner=regimex regimex
```

Put the password in a private `~/.pgpass` file with mode `0600`. For the
connection below the entry is `127.0.0.1:5432:regimex:regimex:YOUR_PASSWORD`.
For a fresh installation, prepare the local configuration and issue the tokens
from the checkout root.

```sh
uv sync --locked --all-extras
umask 077
mkdir -p var/credentials var/objects var/work
cat > var/environment.sh <<'EOF'
export REGIMEX_DATABASE_DSN='host=127.0.0.1 port=5432 dbname=regimex user=regimex'
export REGIMEX_OBJECT_ROOT="$PWD/var/objects"
export REGIMEX_WORK_ROOT="$PWD/var/work"
export REGIMEX_PUBLIC_ORIGIN='http://127.0.0.1:8000'
export REGIMEX_ALLOW_LOOPBACK_HTTP=true
EOF
. var/environment.sh
uv run --locked --all-extras regimex service migrate
uv run --locked --all-extras regimex service token-create --owner admin --role admin --output var/credentials/admin.token
uv run --locked --all-extras regimex service token-create --owner researcher --role user --output var/credentials/user.token
```

With a source-only installation, start the processes below, sign in as an
administrator and [train and publish a model](training.md). If your release
includes saved models, verify the assets before importing one.

```sh
(cd release && sha256sum -c SHA256SUMS)
```

To import weights, [register the verified bundle](cli.md#choose-where-training-runs)
with an administrator token and select it in Training.

Open four terminals in the checkout root and run `. var/environment.sh` in
each. Start one process per terminal.

```sh
uv run --locked --all-extras regimex service serve
uv run --locked --all-extras regimex service worker --queue analysis
uv run --locked --all-extras regimex service worker --queue admin
uv run --locked --all-extras regimex service worker --queue maintenance
```

Open `http://127.0.0.1:8000/` to sign in. The API reference is at `/docs`.
Ctrl+C stops each process. Keep the PostgreSQL database and `var/objects` to
retain saved work.
