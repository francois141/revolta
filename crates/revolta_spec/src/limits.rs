//! Bounds on a spec's size. Every stage recurses over expressions, and functions,
//! reshapes and reductions can multiply a formula's size, so without these a short spec
//! could exhaust the stack, the memory or the time of any stage. Each bound is several
//! times what the specs in this repository need.

/// How deeply brackets and unary operators nest, as the parser recurses into them.
pub const MAX_NESTING: usize = 64;

/// How deeply one written expression nests.
pub const MAX_EXPRESSION_DEPTH: usize = 128;

/// How many operators one chain such as `a + b + ...` links. The parser builds a chain
/// without recursing, so it counts the operators to stop a tree too deep to drop.
pub const MAX_OPERATOR_CHAIN: usize = 128;

/// How many `for` clauses one reduction takes.
pub const MAX_FOR_CLAUSES: usize = 64;

/// How deeply an expression nests once the functions it calls are inlined, which bounds
/// how deeply checking and lowering recurse.
pub const MAX_INLINED_DEPTH: usize = 128;

/// How many expressions checking may visit, counting a function body once per call.
pub const MAX_CHECKED_EXPRESSIONS: usize = 1_000_000;

/// How many nodes one element's formula has.
pub const MAX_FORMULA_NODES: usize = 100_000;

/// How deeply computing one element recurses, through the definitions it reads.
pub const MAX_ELEMENT_DEPTH: usize = 128;

/// How many tensors one `cat` joins; an element chooses among them one by one.
pub const MAX_CAT_PARTS: usize = 64;

/// The largest exponent of `**`, which multiplies its base by itself.
pub const MAX_EXPONENT: i64 = 64;

/// How many terms an extent expands to before it is compared as written.
pub const MAX_EXTENT_TERMS: usize = 64;
