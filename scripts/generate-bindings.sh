#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
uv sync -q --locked --all-packages --no-install-workspace --inexact
uv run --no-sync maturin develop -q --release -m crates/integration/revolta_py/Cargo.toml
