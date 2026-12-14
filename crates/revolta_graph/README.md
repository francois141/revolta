# revolta_graph

Checks one candidate execution for data races, deadlocks and violations of
synchronization rules. Trace order alone never establishes happens-before.

Frontends use `GraphBuilder` to [record an execution](framework.md).
Run the [graph checks](checks.md) with `check_graph(&graph).conclusion()`.

| Conclusion | Meaning |
| --- | --- |
| `Verified` | Execution completed and every check passed. |
| `Rejected` | A check failed or execution deadlocked. |
| `Unknown` | No failure was established, but execution or a check was incomplete. |

## Tests

Run `cargo test -p revolta_graph`.
