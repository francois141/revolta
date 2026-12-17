from pathlib import Path

import revolta

epsilon = "1/1000"  # Maximum absolute error per output: 0.001.

result = revolta.verify_kernel(
    "crates/revolta_pipeline/tests/trainium/success/sigmoid.py",
    spec="dims N\ninput a[N]\noutput out[N]\nout = sigmoid(a)",
    dims={"N": 8},
    backend="lean",
    tolerance=epsilon,
)

output = Path("target/lean/sigmoid_nki.lean")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(result.lean, encoding="utf-8")
print(f"Wrote {output}")
