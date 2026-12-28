# revolta_spec

Turns a specification (`.rvspec`) into one symbolic expression per output element, built
with the same constructors the kernel interpreters use, so a kernel is checked against its
spec as against a second kernel.

```python
dims M, N, K
input  x[M, K], w[N, K], bias[N]
output y[M, N]

y = relu(x @ w.T + bias)
```

The same spec, element by element:

```python
y[m, n] = max(sum(x[m, k] * w[n, k] for k) + bias[n], 0)
```

Both forms can be mixed freely; each tensor-level expression is rewritten to the
element-by-element form before anything else happens.

## The language

### Declarations

| Statement | Declares |
| --- | --- |
| `dims M, N` | Sizes, given values when the spec is instantiated (`--dim M=128`). |
| `param alpha` | A symbolic scalar, matched to the kernel parameter of the same name. |
| `input x[M, N]` | Values the kernel reads. `input padded x[...]` reads 0 outside its shape. |
| `index idx[K]` | Integers the caller gives, used in subscripts (a gather's offsets). |
| `output y[M, N]` | Values the kernel must write; the spec defines each one. |

An extent is an integer expression over dims: `output y[C, H // S, W // S]`. A name with no
brackets declares a scalar. These words start a declaration only when a name follows them, so
they are not reserved: `input = x + 1` defines a tensor named `input`.

### Definitions

```python
y[i, j] = a[i, j] + b[j]     # element by element: i and j range over y's axes
y = a + b                    # the whole tensor at once
eps = 1e-6                   # a scalar constant
scores = q @ k.T / 8         # an intermediate, defined like an output
```

Every output is defined exactly once. Any other name a definition introduces is an
intermediate: a formula, not a buffer. It is built once per element however often it is
read. A name can be read only after its definition, so a spec reads top to bottom.

An intermediate defined element by element gets its extents from the subscripts its
variables appear in alone. In `k_prefix[j, c] = k_buffer[NB - 1 - j, c]`, `c` ranges over
`k_buffer`'s second axis, while `j`'s range is unknown. Such a tensor can still be read
element by element, or sliced with explicit bounds (`k_prefix[:P]`).

### Expressions

Operators bind as in Python, loosest first:

| Operators | Meaning |
| --- | --- |
| `<` `<=` `>` `>=` `==` `!=` | Comparisons, only as the condition of `where`. |
| `\|` `^` `&` `<<` `>>` | Opaque operations on 32-bit words. |
| `+` `-` | |
| `*` `/` `//` `%` `@` | `//` and `%` are on integers only and round as in Python; `@` is matrix product. |
| `-x` `~x` | Negation and the complement of a 32-bit word. |
| `x ** n` | A power with a constant integer exponent from 1 to 64. |

An expression is either an integer (built from integer literals, dims, index variables and
`index` tensors) or a value. Subscripts and ranges must be integers; extents and slice
bounds must be built from dims and integer literals. Integers are 64-bit, and one that
overflows is an error.

Builtins: `exp`, `log`, `sqrt`, `abs`, `sign`, `erf`, `popc`, `min(a, b)`,
`max(a, b)`, `matmul(a, b)` (the same as `a @ b`) and `where(condition, then, otherwise)`. A `where` whose condition compares
integers is decided while unfolding, so the branch it does not take may read past a
tensor.

`unwritten` as an output element's whole value, chosen by a `where` on integers, marks an
element the kernel does not write. It can appear nowhere else.

### Reductions

```python
sum(q[d, i] * k[d, j] for d)               # d ranges over the axis it subscripts alone
sum(x[k] for k in range(t + 1))            # an explicit range: 0, 1, ..., t
sum(x[r] for r in range(s + 1, t + 1))     # s + 1, ..., t
mean(x[c, i * S + a] for a in range(S) for b in range(S))
```

`sum`, `mean`, `max` and `min` take one or more `for` clauses; the first is the outermost
loop. A bare `for k` needs `k` to be a whole subscript somewhere in the body, and every
such axis must have the same extent; otherwise write its `range`. A `mean` divides by
the product of its range lengths, so its ranges cannot read each other's variables, and a
`mean` of no elements is an error. A `max` of no elements is `-inf`, and a `min` `inf`.

On whole tensors they reduce axes, each listed once: `sum(x)` (every axis),
`sum(x, dim=1)`, `mean(x, dim=(2, 4))`, `max(x, dim=-1)`.

### Tensor-level operations

- **Broadcasting**: an elementwise operation's shorter operand must equal the longer one's
  trailing axes (`[M, N] + [N]`). Axes of size 1 are never stretched.
- **Subscripts**: `x[i]` fixes the first axis and keeps the rest; `x[:, 0]`, `x[a:b]` slice,
  within the axis; a subscript that is itself an integer tensor gathers
  (`data[:, offsets[0]]`), its axes in place. NumPy would move them first when a slice
  separates them from an integer subscript, so a spec cannot write that. Only a named
  tensor is read element by element: name `x.reshape(...)` before writing `r[i]`.
- **Bounds**: reading an input, an output or an intermediate outside its shape is an
  error, except for a `padded` input, which reads 0. An intermediate's axis that no
  subscript bounds has no shape to leave.
- **Shape**: `x.T`, `x.permute(0, 2, 1)`, `x.reshape(C, H // S, S, W // S, S)`.
  A reshape's element count is checked once dims have values.
- **Products and rows**: `a @ b` (as `torch.matmul`, without broadcasting batch axes),
  `softmax(x, dim=-1)`, `gather(x, index, dim=1)` (as `torch.gather`) and
  `cat(a, b, dim=0)` of up to 64 tensors.

### Functions

```python
softplus(x, threshold=20) = where(x > threshold, x, log(1 + exp(x)))
```

A function applies elementwise to tensors of any shape, and sees only its parameters and
the functions defined before it, so no function calls itself. Arguments bind as in Python: positional ones first, none given twice.
The prelude, [`prelude.rvspec`](src/resolve/prelude.rvspec), defines
`tanh`, `relu`, `sigmoid`, `silu`, `softplus`, `gelu` and `gelu_tanh`. A spec cannot
redefine a builtin or a prelude function, and cannot bind `range` or `unwritten`.

### Lines and comments

A line break ends a statement, except inside brackets, after a line that ends with an
operator, `=`, `,`, `:` or `.`, and before a line that starts with an operator. `#` starts a
comment.

Limits, all in [`limits.rs`](src/limits.rs), keep a spec from exhausting the checker's
stack or memory. Brackets and unary operators nest at most 64 levels. An expression, with
the functions it calls inlined, and an element's computation, through the definitions it
reads, nest at most 128 levels. An element's formula has at most 100,000 nodes.

### Errors

Each error is located at its cause. Besides syntax errors, a spec is rejected when it
declares no output, a name is unknown, defined twice or reserved by the language, a
`for` variable reuses a name already visible where it is bound, a function is used as a
value, an input or intermediate is never read, an output is never defined, shapes do not
broadcast, or a bare `for` has no range to infer. When several outputs are never defined
or several names never read, the error names the first in the source.

## How it works

Each stage is a function of the one before:

```text
source ──parse──▶ SpecAst ──resolve──▶ Spec ──instantiate──▶ Instance ──unfold──▶ FullOutputs
```

| File | Role |
| --- | --- |
| `src/lib.rs` | The public API and the stages in order. |
| `src/syntax/` | `lexer.rs` turns text into tokens and decides where statements end; `parser.rs` builds the syntax tree of `ast.rs`. No names are resolved here. |
| `src/resolve/mod.rs` | Walks the statements: declarations, functions, definitions, and the final checks for outputs never defined and names never read. |
| `src/resolve/scope.rs` | What each name refers to: the globals every statement sees, and the variables and arguments bound around an expression. |
| `src/resolve/check/` | Expressions to typed terms: names resolved, shapes computed, ranges inferred. `mod.rs` holds the `Checker` and dispatches on the expression; `operators.rs` checks arithmetic, `**` and `@`; `subscripts.rs` checks positions, slices and gathers; `methods.rs` checks `.T`, `.permute` and `.reshape`; `reductions.rs` checks `sum`, `mean`, `max` and `min`; `calls.rs` checks calls to the other builtins and to prelude and spec functions; `arguments.rs` sorts a call's arguments and reads its axes; `builtin.rs` lists the builtins and reserved names. |
| `src/resolve/term.rs` | Typed terms, and the shape rules of the operations that build them; `shape.rs` compares extents. |
| `src/resolve/lower.rs` | A tensor-level term to the formula for one element, given an index per axis. |
| `src/resolve/formula.rs` | Checks on a lowered formula: where `unwritten` appears, and how deeply an element's computation nests. |
| `src/core.rs` | The resolved spec: declared tensors and one `Definition` per output or intermediate. |
| `src/instantiate.rs` | Values for every dim and index tensor; concrete shapes. |
| `src/unfold/` | `evaluator.rs` builds each element's expression, memoizing intermediates and reductions; `integers.rs` computes subscripts and conditions on indices; `footprint.rs` finds the elements each output writes. |
| `src/error.rs` | The one error type, its kinds grouped by stage. |
| `src/limits.rs` | Every bound on a spec's size, which keeps each stage's stack, memory and time bounded. |

## Use

```rust
let spec = revolta_spec::compile(source)?;              // parse and resolve once
let instance = revolta_spec::instantiate(&spec, &dims, &indices)?;
let outputs = revolta_spec::unfold(&instance, Sample::All)?;
```

`extract_expressions(source, &dims, &indices)` runs all three.

## Tests

Run `cargo test -p revolta_spec`. `tests/gallery.rs` writes real kernels' specs both
element by element and with tensor-level operations, and checks that each pair is
equivalent.
