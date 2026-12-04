#!/bin/sh
set -eu
cd "$(dirname "$0")"

toolchain=$(cat lean-toolchain)
version=$(lean --version)
case "$version" in
    "Lean (version ${toolchain#leanprover/lean4:v},"*) ;;
    *) printf 'Expected %s. Found %s\n' "$toolchain" "$version" >&2; exit 1 ;;
esac

for proof in ./*.lean; do
    printf 'Checking %s\n' "${proof#./}"
    lean -DwarningAsError=true "$proof"
done
