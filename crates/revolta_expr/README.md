# revolta_expr

The shared language for symbolic values in kernels and specifications.

- `FullOutputs` preserves the operations that produced each written element.
- `FullOutputs::lower()` simplifies those expressions into `SymbolicOutputs`
  for comparison. Use `element(array, index)` to look up a result.

The arithmetic model treats floats as real numbers and folds finite constants
with exact rationals. It excludes NaN and floating-point rounding.

## Tests

Run `cargo test -p revolta_expr`.
