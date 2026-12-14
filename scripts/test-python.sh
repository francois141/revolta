#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
./scripts/generate-bindings.sh
uv run --no-sync python -m pytest crates/pipeline_tests
