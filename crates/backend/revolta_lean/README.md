# revolta_lean

Generates Lean 4 statements about symbolic outputs and checks proofs of
exact equality or a specified absolute error bound.

| Function | Purpose |
| --- | --- |
| `to_lean` | Generate the statements. They still need proofs. |
| `prove` | Ask Claude Code to write a proof, then check it in Lean. |
| `check_lean_proof` | Check an existing proof against the original statements. |

Proof checking requires a Lake project with Mathlib built. Set
`REVOLTA_LEAN_PROJECT` to its directory. See the [sigmoid example](../../../README.md#prove-sigmoid-in-lean).

## Tests

Run `./scripts/extract-lean.sh` from the repository root to test statement
generation without a prover.
