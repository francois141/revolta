# revolta_py

Python bindings for the [verification pipeline](../../revolta_pipeline).
From the repository root, run `just install` to build the `revolta` module,
then `just quickstart` to run the [five examples](../../../examples/quickstart/example.py).

| Python call | Purpose |
| --- | --- |
| `revolta.verify_race(path)` | Check the kernel for races and synchronization errors. |
| `revolta.verify_kernel(path, spec)` | Also compare outputs with a spec file or inline formula. |
| `revolta.check_lean_proof(directory)` | Check an existing Lean proof. |

Pass launch settings as a `config` dictionary or JSON file path. Graph failures
raise `GraphCheckError`. After `verify_kernel`, read `result.spec_verdict` to
distinguish full equivalence from a sampled result or an unproved Lean claim.
