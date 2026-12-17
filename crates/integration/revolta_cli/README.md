# revolta_cli

The `revolta` command runs the [verification pipeline](../../revolta_pipeline)
on PTX, AMD assembly and Trainium NKI files. Use `--config` for a JSON launch file.

| Command | Purpose |
| --- | --- |
| `verify-race` | Check for races, deadlocks and synchronization errors. |
| `verify-kernel` | Run the same checks and compare outputs with a spec. |
| `verify-kernel --lean` | Run the graph checks and write Lean statements for a prover. |

## Smoke test

From the repository root, verify all 256 sums in the Trainium example.

```sh
cargo run --release -p revolta_cli -- verify-kernel \
  examples/quickstart/add.py \
  --spec examples/quickstart/add.rvspec --dim N=256
```
