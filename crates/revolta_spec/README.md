# revolta_spec

Turns a mathematical specification (`.spec`) into a symbolic expression for
each output element.

```text
dim N;
array a[N];
array b[N];
array out[N];
out[i] = a[i] + b[i];
```

Pass the text and a concrete value for each dimension to
`extract_expressions_from_spec`. For example, `N = 256` produces 256 sums.
For index arrays, use `extract_expressions_from_spec_with_indices` and supply
their integer values in row-major order.

## Tests

Run `cargo test -p revolta_spec`.
