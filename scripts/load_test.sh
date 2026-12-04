#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
case "${1:-}" in
    --stand)
        shift
        exec uv run --locked --extra service --extra ml --extra viz python scripts/load_stand.py "$@"
        ;;
    --journeys)
        shift
        exec uv run --locked --extra ml python scripts/load_journeys.py "$@"
        ;;
    --workspace)
        shift
        exec uv run --locked --extra service --extra ml --extra viz python scripts/load_workspace.py "$@"
        ;;
esac
if [ "$#" -gt 0 ] && { [ "$#" -ne 1 ] || [ "$1" != --sustained ]; }; then
    echo "Usage: sh scripts/load_test.sh [--stand [OPTIONS] | --workspace [OPTIONS] | --journeys [PROFILE] | --sustained]" >&2
    exit 2
fi
case "${REGIMEX_LOAD_MODEL:-}" in
    ""|active) echo "Set REGIMEX_LOAD_MODEL to an immutable model version." >&2; exit 2 ;;
esac
command -v k6 >/dev/null || { echo "Install Grafana k6 and add it to PATH." >&2; exit 1; }
token_file=${REGIMEX_LOAD_TOKEN_FILE:-var/load-instance/credentials/user.token}
token=$(uv run --locked --extra ml python -c '
from pathlib import Path
import sys
from regimex.service_client import read_token

try:
    print(read_token(Path(sys.argv[1])))
except (OSError, ValueError) as error:
    sys.exit(str(error))
' "$token_file")

mkdir -p var/load-test
REGIMEX_LOAD_DIR=$(mktemp -d "$PWD/var/load-test/run-XXXXXXXX")
export REGIMEX_LOAD_DIR
echo "Inputs and k6 summaries: $REGIMEX_LOAD_DIR"
for seed in 42 43 44 45; do
    uv run --locked --extra ml regimex generate --seed "$seed" --steps 512 --instruments 2 \
        --output "$REGIMEX_LOAD_DIR/market-$seed.json"
done

phase() {
    echo "Running $1"
    k6_error=
    REGIMEX_LOAD_TOKEN="$token" REGIMEX_LOAD_PHASE="$1" REGIMEX_LOAD_CLIENTS="$2" REGIMEX_LOAD_JOBS="$3" \
        k6 run --no-usage-report --log-format=raw --console-output "$REGIMEX_LOAD_DIR/$1-console.log" \
        --summary-export "$REGIMEX_LOAD_DIR/$1.json" scripts/load_analysis.js || k6_error=$?
    uv run --locked --extra ml python scripts/load_acceptances.py "$REGIMEX_LOAD_DIR" "$1" || return "${k6_error:-1}"
    return "${k6_error:-0}"
}

phase warmup 1 1
if [ "${1:-}" = --sustained ]; then
    phase sustained 1 1
else
    phase serial 1 4
    phase parallel 4 4
fi
