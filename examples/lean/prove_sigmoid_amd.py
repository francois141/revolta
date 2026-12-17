import revolta

config = {
    "block": 1024,  # One workgroup; each work-item computes four outputs.
    "arrays": [
        {"name": "a", "kind": "in", "dtype": "f32", "shape": [4096]},
        {"name": "out", "kind": "out", "dtype": "f32", "shape": [4096]},
    ],
    "params": [{"ptr": "a"}, {"ptr": "out"}],
}

result = revolta.verify_kernel(
    "examples/lean/sigmoid_4096.s",
    spec="examples/lean/sigmoid.rvspec",
    config=config,
    dims={"N": 4096},
    backend="lean",
    tolerance="1/1000",
    output_dir="target/lean/sigmoid_amd_4096",
    log_level="info",  # Print each step, then the time and cost.
)

print(result)
