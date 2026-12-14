#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
cargo test --release -p revolta_pipeline --test amd_tests -- lean_tests::
echo "Wrote target/lean/sigmoid.lean"
