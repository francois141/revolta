# Revolta

Revolta checks PTX, AMD, and Trainium kernels for data races and verifies
their outputs against specifications or other kernels.

Before editing a crate, read its `README.md` and find the closest existing
example in its code and tests.

## Programming rules

- Encode invariants in the type system. Give distinct kinds of indices
  their own types so the compiler catches mix-ups.
- Prefer a two-variant enum when a `bool` would leave the meaning of a
  choice unclear at the call site.
- Prefer pure functions and explicit inputs and outputs. Accept a small
  performance cost when it avoids shared mutable state.
- Prefer exhaustive matches when a new variant needs a semantic decision.

## Comments

- Write no comments by default. First try clearer names, types, or control flow.
- Add a comment only when it is strictly necessary to explain a non-obvious
  invariant, assumption, or design decision that the code cannot express.
- Never narrate the code or record development history, temporary status,
  or plans for future work. Describe only lasting constraints.
- Use at most three comment lines per code block. Never split a longer
  explanation into multiple comments to bypass this limit.

## Vertical spacing

- Inside function bodies, aim for at most five or six consecutive non-empty lines.
- Separate logical steps with one blank line. Keep related statements together.
- Keep multiline expressions, method chains, struct literals, and match arms
  intact even when they exceed that target.
- Favor readability over vertical compactness.

## READMEs

- Keep a `README.md` in every crate. When its API, behavior, structure, or
  tests change, update the affected guidance in the same commit.
- Cover the crate's purpose, public contract, usage, limitations, and how
  to run its tests. Include only what readers need to use or work on the crate.
- Keep implementation details out of READMEs. Omit private helpers, internal
  data structures, algorithm walkthroughs, and lists of individual fixtures.
- Edit the relevant section in place. If the guidance is still accurate and
  complete, leave it alone. Never append a change log or task summary.
- Update this file only when repository-wide rules or boundaries change.

## Architecture and soundness

- Before coding, identify which crate owns each component's behavior. When
  reviewing the diff, double-check that the logic lives in that crate. If a
  caller needs new behavior, extend the owning crate's API and call it.
- Keep pipeline logic in `revolta_pipeline`. Limit `revolta_py` and `revolta_cli`
  to adapting inputs, calling the pipeline, and presenting results and errors.
- Frontends record one candidate execution and its event graph. They produce
  no verdict. Only `revolta_pipeline` composes analysis, graph checks, and solving.
- Keep graph verification and equivalence independent. Put arithmetic idioms
  shared across instruction sets in `revolta_expr`.
- Trace order alone never establishes happens-before. Use the graph relation
  required by the property being checked.
- Never turn unsupported behavior into a pass. Require `Verified` before
  comparing a kernel's outputs. A numeric match alone cannot prove equivalence.
- Preserve exact rational arithmetic in constant folding and canonicalization.

## Tests and validation

- Put Rust kernel tests in `crates/revolta_pipeline/tests/<isa>/`. Reuse the
  existing suite for the expected outcome. For a rejected kernel, assert the
  specific error or typed witness so an unrelated failure cannot pass the test.
- Put spec-to-spec equivalence tests in `revolta_equivalence` and Python
  end-to-end tests in `crates/pipeline_tests/`.
- Reproduce a bug with a focused regression test. For a soundness fix, include
  a nearby valid case when it helps catch an overly broad rejection.
- Run the affected suites, including consumers of changed shared code.
  Use `just fmt` to format files and `just lint` to apply automatic lint fixes.
  `just check` checks formatting and lints without editing source files, then
  runs the full test suite. Use `just test` to run the tests alone.
- Use `REVOLTA_BLESS=1` only for intentional snapshot changes. Review the
  diff and rerun the affected tests with the variable unset.
