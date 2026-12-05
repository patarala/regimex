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

For a focused run, pass a test file or pytest node ID. Optional integrations
report skips when their services or dependencies are unavailable.
[Code map](architecture.md#where-to-find-the-code)

When running from source, reload the browser after editing workspace files in
`src/regimex/web/`. Restart the API for Python handler changes. For a packaged
deployment, use the [component update procedure](deployment.md#update-individual-components).

## Checks by change

For changes to one backend, start with its tests and the matching extra, for
example `uv run --locked --extra ml pytest tests/test_tcn_backend.py`.
For browser or report controls, run `node --experimental-vm-modules --test tests/*.test.cjs`
and the affected Chromium test. The [CI workflow](../.github/workflows/ci.yml)
contains the commands for type checking, scientific imports and testing the installed wheel.

| When the change crosses a service boundary | Check |
| --- | --- |
| Analysis API or simulator export | Run the [gateway contract tests](integration.md#contract-tests) and check the adapter in the simulator fork. For intake, polling or result changes, run `node --experimental-vm-modules --test tests/load_analysis.test.cjs` and a [k6 workload](load-testing.md#workloads) on a dedicated test instance. |
| Workspace startup, request admission or database read pooling | Run the [concurrent workspace workload](load-testing.md#can-100-people-use-the-workspace-at-once) to measure cold opens, read latency and completed results across distinct accounts. |
| PostgreSQL, queue, backup or object storage | Use the [storage integration setup](storage.md#integration-test-setup) for a disposable database, recovery tools and the HTTPS S3 fixture. |
| Container startup or deployment | Run the [container smoke test](deployment.md#verify-a-container-installation) to analyze an export and restore the result into a fresh deployment. |

For a changed documentation example, use the stated prerequisites and check any
model parameters and scores against the named backend, fitted model and population.

For a browser test, install Chromium once in the Playwright environment.
On Linux with the browser's system libraries installed, run e.g.

```sh
uv run --locked --group browser-test playwright install --only-shell chromium
REGIMEX_REQUIRE_BROWSER_TESTS=1 uv run --locked --all-extras --group browser-test \
  pytest tests/test_web_startup_browser.py
```

### Check an algorithm proof

The [Lean proofs](../proofs/) cover snapshot validation order, observation masks,
segment partitioning, decoder split eligibility, interval scoring and pause detection.
Each file names the Python operation it models. For example, the scoring proof
shows that intersecting spans counts the same steps as expanding both grids.
When changing an operation, check its theorem assumptions and run its Python tests
to exercise the serializers, arrays or floating-point arithmetic used at runtime.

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

The [CI workflow](../.github/workflows/ci.yml) defines the checks for each
event. Pull requests into `main` run the scientific and deployment integrations.
For a release from a direct push, open **Actions → CI → Run workflow**, select
the branch and enable **Run scientific, storage and container checks**. The
manual run tests the branch tip at dispatch.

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

The [repository instruction audit](evaluations/agent-context/README.md) records the
blind comparison, document inventory and executable checks behind the current setup.
