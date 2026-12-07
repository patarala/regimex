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
to Python handlers take effect when you restart the API process. In a packaged
Compose deployment, use the [component update procedure](deployment.md#update-individual-components)
to deploy the corresponding image.

## Checks by change

| Change | What to run |
| --- | --- |
| Model features, training or inference | Run the affected backend tests, e.g. `uv run --locked --extra ml pytest tests/test_adaptive_backend.py`. The baseline and TCN suites are `tests/test_baseline_backend.py` and `tests/test_tcn_backend.py`. For update-based TCN training or interval decoding, include `tests/test_fixed_update_tcn.py` or `tests/test_segmentation.py`. |
| Python types, including optional dependencies | `uv run --locked --all-extras --all-groups mypy src tests` |
| Workspace or report controls | `node --experimental-vm-modules --test tests/*.test.cjs`. Run the affected `tests/*_browser.py` suite with Chromium to check layout, navigation or offline reports. |
| Analysis API or simulator export | Check the [integration contract](integration.md), `tests/test_simulator_gateway_integration.py` and the adapter in the simulator fork. For intake, polling or result changes, run `node --experimental-vm-modules --test tests/load_analysis.test.cjs` and a [k6 workload](load-testing.md#workloads) on a dedicated test instance. |
| Workspace startup, request admission or database read pooling | Run the [concurrent workspace workload](load-testing.md#can-100-people-use-the-workspace-at-once) to check cold opens, read latency, submissions and completed results across distinct accounts. |
| PostgreSQL, queue, backup or object storage | Use the [integration test setup](storage.md#integration-test-setup) for a disposable database, recovery tools and the HTTPS S3 fixture. |
| Dependencies or packaging | After changing scientific dependencies, run the scientific imports and CPU tensor check in CI. After changing package contents, run `uv build --no-build-isolation` and test the installed wheel outside the checkout. [CI commands](../.github/workflows/ci.yml) |
| Container startup or deployment | Follow the [container smoke test](deployment.md#verify-a-container-installation) to run an analysis and restore it into a fresh deployment. |
| Documentation | Follow the changed links from the README and run the examples with their stated prerequisites. Check model parameters against the backend and scores against the named evaluation. |

For a browser test, install Chromium once in the Playwright environment.
On Linux with the browser's system libraries installed, run e.g.

```sh
uv run --locked --group browser-test playwright install --only-shell chromium
REGIMEX_REQUIRE_BROWSER_TESTS=1 uv run --locked --all-extras --group browser-test \
  pytest tests/test_web_startup_browser.py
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

The [workflow measurements](../proofs/measurements/workflow-speedups.md) pair
individual optimizations with their Lean assumptions, timings and complete-workflow controls.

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
[Comparison recovery test](../tests/test_analysis_workspace_browser.py) ·
[Training preparation tests](../tests/test_training_preparation_browser.py)

For a slow read, vary the amount of unrelated history while keeping the requested
record fixed. In disposable PostgreSQL, compare `EXPLAIN (ANALYZE, BUFFERS)`
for the two populations. Record rows visited and the size of the returned document
as well as elapsed time. Check the result using the normal API route, including a
request from another owner. The [evaluation repository tests](../tests/test_admin_repository.py)
include a large report and a separate read of its stored object reference.

## What CI runs

Every branch push checks Python formatting and lint, runs the core Python tests and
JavaScript checks, builds the distributions and installs the wheel outside the
checkout. Pushes to `release/*` and pull requests into `main` also exercise
scientific dependencies, PostgreSQL, HTTPS S3, Chromium and the Compose deployment.

To run the same checks on another branch, open
**Actions → CI → Run workflow**, choose the branch and enable **Run scientific,
storage and container checks**. The manual run checks the branch tip at dispatch.
The workflow lists the dependency groups, service versions and commands for each job.
[CI workflow](../.github/workflows/ci.yml)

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

For a pack containing `models/routed-experts-20261129`, follow the
[routed model registration instructions](releasing.md#register-the-routed-model-from-a-release-archive)
to include its evaluation in Training. For a pack containing `models/tcn`,
the following command registers it as the first active model.

```sh
MODEL_MANIFEST_SHA256=$(awk '$2 == "models/tcn/manifest.json" {print $1}' release/SHA256SUMS)
uv run --locked --all-extras regimex service register-model \
  --bundle release/models/tcn --manifest-sha256 "$MODEL_MANIFEST_SHA256" \
  --token-file var/credentials/admin.token --activate
```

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
