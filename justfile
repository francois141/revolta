python_sources := "crates/integration/revolta_py crates/pipeline_tests crates/frontend/revolta_trainium_analysis/tracer"

[private]
help:
    @just --list --unsorted

# =======================================================================
# Install
# =======================================================================

# Build the CLI and set up Python, Trainium, Lean, Mathlib and Claude Code
install:
    ./scripts/install.sh

# =======================================================================
# Quickstart
# =======================================================================

# Run all five examples, including two expected PTX rejections
quickstart:
    @uv run --no-sync python examples/quickstart/example.py

# Verify NVIDIA PTX addition
ptx_example:
    @uv run --no-sync python examples/quickstart/verify_add_ptx.py

# Verify AMD gfx950 addition
amd_example:
    @uv run --no-sync python examples/quickstart/verify_add_amd.py

# Verify Trainium NKI addition
trainium_example:
    @uv run --no-sync python examples/quickstart/verify_add_nki.py

# Prove the AMD sigmoid example with Lean and Claude Code
lean_example:
    @. ./scripts/lean-env.sh && uv run --no-sync python examples/lean/prove_sigmoid_amd.py

# =======================================================================
# Workspace checks
# =======================================================================

# Format Rust and Python in place
fmt:
    cargo fmt --all
    uv run --locked --package revolta --only-dev ruff format {{ python_sources }}

# Apply automatic Rust and Python lint fixes
lint:
    cargo clippy --workspace --fix --allow-dirty --allow-staged
    uv run --locked --package revolta --only-dev ruff check --fix {{ python_sources }}

# Run all Rust and Python tests
test:
    ./scripts/test-rust.sh
    ./scripts/test-python.sh

# Check formatting and lints without editing source files, then run all tests
check: && test
    cargo fmt --all --check
    uv run --locked --package revolta --only-dev ruff format --check {{ python_sources }}
    cargo check --workspace
    cargo clippy --workspace --all-targets
    uv run --locked --package revolta --only-dev ruff check {{ python_sources }}

# =======================================================================
# Integration tests by ISA
# =======================================================================

# Run the PTX pipeline suite
ptx:
    cargo test --release -p revolta_pipeline --test ptx_tests

# Run the AMD pipeline suite
amd:
    cargo test --release -p revolta_pipeline --test amd_tests

# Run the Trainium pipeline suite
trainium:
    ./scripts/python-env.sh
    cargo test --release -p revolta_pipeline --test trainium_tests
