#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
./scripts/python-env.sh

export REVOLTA_PYTHON="${REVOLTA_PYTHON:-$PWD/target/revolta-python/bin/python}"
export PYO3_PYTHON="${PYO3_PYTHON:-$REVOLTA_PYTHON}"

cargo test --release --workspace --no-fail-fast -- --test-threads 16
