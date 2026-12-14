# revolta_pipeline

Combines kernel analysis, graph checks and output verification for NVIDIA
PTX (`.ptx`), AMD gfx950 (`.s`) and Trainium NKI (`.py`).

| Entry point | What it checks |
| --- | --- |
| `verify_race(&kernel)` | Check the execution graph for races, deadlocks and synchronization errors. |
| `verify_kernel(&kernel, &spec, &backend)` | Require a `Verified` graph before comparing outputs with the spec. |

Use `CanonicalBackend` for symbolic comparison or `LeanBackend` to generate
proof obligations. A generated statement still needs a proof.

## Tests

From the repository root, run `just ptx`, `just amd` or `just trainium`.
Run `just test` for the full workspace.
