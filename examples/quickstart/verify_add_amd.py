import revolta

config = {
    "block": 64,
    "arrays": [
        {"name": "a", "kind": "in", "dtype": "f32", "shape": [64]},
        {"name": "b", "kind": "in", "dtype": "f32", "shape": [64]},
        {"name": "out", "kind": "out", "dtype": "f32", "shape": [64]},
    ],
    "params": [{"ptr": "a"}, {"ptr": "b"}, {"ptr": "out"}],
}

result = revolta.verify_kernel(
    "crates/revolta_pipeline/tests/amd/success/add.s",
    spec="examples/quickstart/add.spec",
    config=config,
    dims={"N": 64},
)

print(result)
