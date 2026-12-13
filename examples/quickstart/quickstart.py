from pathlib import Path

import revolta

# Every add kernel below must compute this formula.
add_spec = "dim N; array a[N]; array b[N]; array out[N]; out[i] = a[i] + b[i];"


def add_launch(threads: int) -> dict:
    """`threads` threads, each adding one f32 element; the arrays laid out from 0x10000."""
    return {
        "block": threads,
        "arrays": [
            {"name": "a", "kind": "in", "dtype": "f32", "shape": [threads]},
            {"name": "b", "kind": "in", "dtype": "f32", "shape": [threads]},
            {"name": "out", "kind": "out", "dtype": "f32", "shape": [threads]},
        ],
        "params": [{"ptr": "a"}, {"ptr": "b"}, {"ptr": "out"}],
    }


# NVIDIA PTX: 128 threads in one block.
result = revolta.verify_kernel("examples/quickstart/add.ptx", add_spec, add_launch(128), dims={"N": 128})
print("PTX add:", result.isa, "verified")

# AMD gfx950: one wave of 64 work-items.
result = revolta.verify_kernel("crates/revolta_pipeline/tests/amd/success/add.s", add_spec, add_launch(64), dims={"N": 64})
print("AMD add:", result.isa, "verified")

# AWS Trainium NKI: the kernel's asserts give its 16 x 16 shapes, so it needs no config.
result = revolta.verify_kernel("crates/revolta_pipeline/tests/trainium/success/add.py", spec=add_spec, dims={"N": 256})
print("NKI add:", result.isa, "verified")

# AMD sigmoid: each output within 1/1000 of the formula, as Lean propositions to prove.
sigmoid_spec = "dim N; array a[N]; array out[N]; out[i] = 1 / (1 + exp(-a[i]));"

sigmoid = {
    "block": 64,
    "arrays": [
        {"name": "a", "kind": "in", "dtype": "f32", "shape": [64]},
        {"name": "out", "kind": "out", "dtype": "f32", "shape": [64]},
    ],
    "params": [{"ptr": "a"}, {"ptr": "out"}],
}

result = revolta.verify_kernel(
    "crates/revolta_pipeline/tests/amd/success/sigmoid.s",
    sigmoid_spec,
    sigmoid,
    dims={"N": 64},
    backend="lean",
    tolerance="1/1000",
)
lean_file = Path("sigmoid.lean")
lean_file.write_text(result.lean)
print(f"AMD sigmoid: wrote {result.statements} proof obligations to {lean_file.resolve()}")
