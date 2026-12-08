#!/usr/bin/env bash
set -euo pipefail
blind=$(realpath "$1")
output=$(realpath -m "$2")
build=$(realpath -m "${3:-${TMPDIR:-/tmp}/concept-engine-rc12-build}")
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bash rc30/predict.sh "$blind" "$work/baseline.json" "$build"
mkdir -p "$(dirname "$output")"
python3 -m rc31.predict "$blind" "$output" --baseline "$work/baseline.json"
