#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."

check_collection() {
    echo "Collect tests with $*"
    if ! uv run --isolated --locked "$@" python -m pytest --collect-only -q -rN >"$work/collection.log"; then
        tail -100 "$work/collection.log"
        exit 1
    fi
    tail -1 "$work/collection.log"
}

check_isolated_extras() {
    # The complete environment hides imports between independent extras.
    check_collection --group queue-test
    check_collection --extra service
    check_collection --extra ml
}

check_scientific_imports() {
    uv run --no-sync python - <<'PYTHON'
import numpy as np
import sklearn
import torch

assert torch.version.cuda is None
assert torch.ones(2, device="cpu").sum().item() == 2
assert np.arange(3).sum() == 3
print(f"NumPy {np.__version__}, scikit-learn {sklearn.__version__}, PyTorch {torch.__version__}")
PYTHON
}

case "${1:-}" in
    fast)
        command -v node >/dev/null || { echo "Install Node.js 24 and put node on PATH." >&2; exit 1; }
        export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-"$PWD/var/ci/core-venv"}
        uv sync --locked
        uv run --no-sync ruff format --check .
        uv run --no-sync ruff check .
        uv run --no-sync python -m pytest
        for asset in src/regimex/templates/*.js; do node --check "$asset"; done
        for asset in src/regimex/web/*.js; do node --input-type=module --check < "$asset"; done
        node --experimental-vm-modules --test tests/*.test.cjs

        work=$(mktemp -d)
        trap 'rm -rf -- "$work"' EXIT
        uv build --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-build-isolation --out-dir "$work/dist"
        UV_PROJECT_ENVIRONMENT="$work/venv" uv sync --locked --no-default-groups --no-install-project
        uv pip install --python "$work/venv/bin/python" --no-deps "$work"/dist/*.whl
        source_root=$PWD
        cd "$work"
        unset PYTHONPATH PYTHONHOME
        venv/bin/regimex --help
        venv/bin/regimex --version
        venv/bin/python -I -m regimex --version
        venv/bin/python -I "$source_root/scripts/ci/check_wheel.py"
        ;;
    integration|backend|browser)
        suite=$1
        shift
        if [ "$suite" != integration ] && [ "$#" -ne 0 ]; then
            echo "For targeted tests use: sh scripts/ci/check.sh integration [pytest arguments ...]" >&2
            exit 2
        fi
        : "${REGIMEX_TEST_DATABASE_DSN:?Set REGIMEX_TEST_DATABASE_DSN to a disposable PostgreSQL database}"
        export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-"$PWD/var/ci/integration-venv"}
        for client in "${PGDUMP_BIN:-pg_dump}" "${PGRESTORE_BIN:-pg_restore}"; do
            command -v "$client" >/dev/null || { echo "Missing PostgreSQL client: $client" >&2; exit 1; }
        done
        uv sync --locked --all-extras --all-groups
        collecting=
        installing=
        if [ "$#" -eq 0 ]; then
            work=$(mktemp -d)
            trap 'rm -rf -- "$work"' EXIT
            if [ "$suite" != browser ]; then
                if [ "${REGIMEX_TEST_WORKERS:-}" = auto ]; then
                    check_isolated_extras &
                    collecting=$!
                else
                    check_isolated_extras
                fi
            fi
            if [ "$suite" != backend ] && [ "${REGIMEX_TEST_INSTALL_CHROMIUM:-0}" = 1 ]; then
                uv run --no-sync playwright install --with-deps --no-shell chromium &
                installing=$!
            fi
        fi
        # Join every prerequisite even if another failed. Only CI installs system packages.
        status=0
        if [ "$suite" != browser ]; then
            check_scientific_imports || status=$?
            uv run --no-sync mypy || status=$?
        fi
        for pid in "$collecting" "$installing"; do
            if [ -n "$pid" ]; then wait "$pid" || status=$?; fi
        done
        if [ "$status" -ne 0 ]; then exit "$status"; fi

        # Exercise the production modules in the complete browser suite. A
        # targeted test can use the editable sources without running npm.
        if [ "$#" -eq 0 ]; then
            if [ "$suite" != backend ]; then
                cp deploy/web/build.mjs deploy/web/package*.json "$work/"
                npm ci --prefix "$work" --include=dev --omit=optional --ignore-scripts --no-audit --no-fund
                node "$work/build.mjs" src/regimex/web "$work/bundle"
                export REGIMEX_TEST_WEB_BUNDLE="$work/bundle"
            fi
            set -- --durations=15 --durations-min=1
            case "$suite" in
                browser) set -- "$@" tests/browser ;;
                backend) set -- "$@" --ignore=tests/browser ;;
            esac
            if [ -n "${REGIMEX_TEST_WORKERS:-}" ]; then
                # Each worker can start its own model process and browser.
                if [ "$REGIMEX_TEST_WORKERS" = auto ]; then
                    set -- --maxprocesses=4 "$@"
                fi
                # Keep module fixtures on one worker. A worker crash must fail the run.
                set -- -n "$REGIMEX_TEST_WORKERS" --dist loadfile --max-worker-restart=0 "$@"
            fi
        fi
        # The provider validates a supplied binary. Otherwise it downloads the pinned fixture.
        if [ -n "${REGIMEX_TEST_SEAWEEDFS_BIN:-}" ]; then
            set -- --binary "$REGIMEX_TEST_SEAWEEDFS_BIN" --tls -- python -m pytest "$@"
        else
            set -- --download-dir "${XDG_CACHE_HOME:-$HOME/.cache}/regimex/seaweedfs" --tls -- python -m pytest "$@"
        fi
        REGIMEX_REQUIRE_BROWSER_TESTS=1 uv run --no-sync python tests/support/run_storage_tests.py \
            "$@"
        ;;
    *)
        echo "Usage: sh scripts/ci/check.sh fast | integration [pytest arguments ...] | backend | browser" >&2
        exit 2
        ;;
esac
