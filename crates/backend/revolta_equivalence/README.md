# revolta_equivalence

Compares symbolic outputs from kernels or specifications, element by element.

Pass two `SymbolicOutputs` and the array names to `check_output_equivalence`.
Choose at least one array. Both sides must write the same indices in each
selected array.

Use `check_output_equivalence_with` to sample elements. The result covers only
the elements checked. Numeric agreement alone cannot prove equivalence.

## Tests

Run `cargo test --release -p revolta_equivalence` for unit and spec-to-spec tests.
