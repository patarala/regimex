#!/bin/sh
# Build the container's browser entries outside the checkout.
set -eu
cd "$(dirname "$0")/.."
work=${1:?Supply a new build directory}
mkdir "$work"
cp deploy/web/build.mjs deploy/web/package*.json "$work/"
npm ci --prefix "$work" --include=dev --omit=optional --ignore-scripts --no-audit --no-fund
node "$work/build.mjs" src/regimex/web "$work/bundle"
