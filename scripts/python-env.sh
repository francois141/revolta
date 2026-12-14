#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
uv venv -q --allow-existing --python ">=3.11" target/revolta-python
uv pip install -q --python target/revolta-python/bin/python "numpy>=2"
