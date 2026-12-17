import revolta

config = {
    "block": 128,
    "arrays": [
        {"name": "a", "kind": "in", "dtype": "f32", "shape": [128]},
        {"name": "b", "kind": "in", "dtype": "f32", "shape": [128]},
        {"name": "out", "kind": "out", "dtype": "f32", "shape": [128]},
    ],
    "params": [{"ptr": "a"}, {"ptr": "b"}, {"ptr": "out"}],
}

result = revolta.verify_kernel(
    "examples/quickstart/add.ptx",
    spec="examples/quickstart/add.rvspec",
    config=config,
    dims={"N": 128},
)

print(result)
