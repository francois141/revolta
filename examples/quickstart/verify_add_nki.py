import revolta

# Trainium reads the 16 x 16 tensor shapes from the kernel, so no config is needed.
result = revolta.verify_kernel(
    "crates/revolta_pipeline/tests/trainium/success/add.py",
    spec="examples/quickstart/add.spec",
    dims={"N": 256},
)

print(result)
