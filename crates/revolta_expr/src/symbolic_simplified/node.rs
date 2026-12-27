//! The expression language's values and nodes, and the arena that stores them.

use std::collections::HashSet;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use id_collections::{IdVec, id_type};

pub use crate::concrete_real_arithmetic::{IntegerRounding, NanError, Real, RealRepr};

/// Global counter for generating fresh symbol IDs
static SYMBOL_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A unique identifier for a symbolic variable
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SymbolId(pub u64);

impl SymbolId {
    /// Generate a fresh symbol ID
    pub fn fresh() -> Self {
        Self(SYMBOL_COUNTER.fetch_add(1, Ordering::SeqCst))
    }
}

impl fmt::Display for SymbolId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "s{}", self.0)
    }
}

/// The identity of a symbolic atom, shared by every backend (canon, numeric oracle).
/// Only launch-config names carry identity (scoped PTX names get fresh machine
/// [`Symbol`](ExprNode::Symbol)s), and the three namespaces are disjoint by construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolRef<'a> {
    /// A launch-config symbolic parameter (`sym:NAME`), by config name.
    Param(&'a str),
    /// One element of a launch-config input array, by config array name
    /// and element index.
    Element { array: &'a str, index: u64 },
    /// A machine-generated `Symbol`, identified by its `SymbolId`.
    Machine(SymbolId),
}

// =========================================================================
// Arena IDs
// =========================================================================

/// A lightweight handle to an expression node in an `ExprArena`. Serde encodes the bare index,
/// meaningful only with the `ExprArena` that produced it.
#[id_type(serde = true)]
pub struct ExprId(pub u32);

/// A handle to a string stored in the arena's string table.
#[id_type(serde = true)]
pub struct StringId(pub u32);

// =========================================================================
// Expression node
// =========================================================================

/// A single expression node. Children are referenced by `ExprId`. Following the paper, tensor
/// values are modeled as real numbers.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ExprNode {
    // =====================================================================
    // Atoms
    // =====================================================================
    /// Integer constant
    IntConst(i64),
    /// Exact real constant (see [`Real`]): every float constant is stored
    /// as the exact rational (or infinity) it denotes, never as an f64.
    RealConst(Real),
    /// Boolean constant (for predicates)
    BoolConst(bool),
    /// Machine-generated symbolic variable: a fresh unknown with no
    /// launch-config identity, correlated with nothing (see [`SymbolRef`]).
    Symbol(SymbolId),
    /// A launch-config symbolic parameter (`sym:NAME`), by config name.
    ParamSymbol(StringId),
    /// Element `index` of the launch-config input array named `array`.
    InputElement { array: StringId, index: u64 },

    // =====================================================================
    // Arithmetic (over reals)
    // =====================================================================
    /// Addition: a + b
    Add(ExprId, ExprId),
    /// Subtraction: a - b
    Sub(ExprId, ExprId),
    /// Multiplication: a * b
    Mul(ExprId, ExprId),
    /// Division: a / b
    Div(ExprId, ExprId),
    /// Remainder: a % b (integer remainder; uninterpreted for equivalence)
    Rem(ExprId, ExprId),
    /// Negation: -a
    Neg(ExprId),

    // =====================================================================
    // Transcendental functions
    // =====================================================================
    /// Exponential: e^a
    Exp(ExprId),
    /// Natural logarithm: ln(a)
    Log(ExprId),
    /// Square root: sqrt(a)
    Sqrt(ExprId),
    /// The error function: erf(a)
    Erf(ExprId),
    /// PyTorch's tanh approximation of GELU (`torch.nn.GELU(approximate='tanh')`):
    /// `x/2 * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))`.
    Gelu(ExprId),

    // =====================================================================
    // Min/Max
    // =====================================================================
    /// Maximum: max(a, b)
    Max(ExprId, ExprId),
    /// Minimum: min(a, b)
    Min(ExprId, ExprId),
    /// Absolute value: |a|
    Abs(ExprId),
    /// Sign: -1 / 0 / +1 depending on a's sign.
    Sign(ExprId),
    /// The integer nearest `a`, ties to even (`rintf`).
    RoundEven(ExprId),
    /// `a` rounded toward zero (`truncf`).
    Trunc(ExprId),
    /// The greatest integer at most `a`.
    Floor(ExprId),

    // =====================================================================
    // Bitwise operations
    // =====================================================================
    /// Bitwise AND: a & b
    BitAnd(ExprId, ExprId),
    /// Bitwise OR: a | b
    BitOr(ExprId, ExprId),
    /// Bitwise XOR: a ^ b
    BitXor(ExprId, ExprId),
    /// Bitwise NOT: ~a
    BitNot(ExprId),
    /// Population count of an integer word: the number of its set bits.
    Popc(ExprId),
    /// Left shift: a << b
    Shl(ExprId, ExprId),
    /// Arithmetic right shift: a >> b (sign-extending)
    Shr(ExprId, ExprId),
    /// Logical right shift: a >>> b (zero-extending)
    LShr(ExprId, ExprId),

    // =====================================================================
    // Comparisons (return boolean expressions)
    // =====================================================================
    /// Equal: a == b
    Eq(ExprId, ExprId),
    /// Not equal: a != b
    Ne(ExprId, ExprId),
    /// Less than: a < b
    Lt(ExprId, ExprId),
    /// Less than or equal: a <= b
    Le(ExprId, ExprId),
    /// Greater than: a > b
    Gt(ExprId, ExprId),
    /// Greater than or equal: a >= b
    Ge(ExprId, ExprId),

    // =====================================================================
    // Boolean operations
    // =====================================================================
    /// Logical AND: a && b
    And(ExprId, ExprId),
    /// Logical OR: a || b
    Or(ExprId, ExprId),
    /// Logical NOT: !a
    Not(ExprId),

    // =====================================================================
    // Conditional
    // =====================================================================
    /// Select: cond ? then_val : else_val
    Select(ExprId, ExprId, ExprId),

    // =====================================================================
    // Type conversions
    // =====================================================================
    /// Convert to float (from int)
    ToFloat(ExprId),

    // =====================================================================
    // Special
    // =====================================================================
    /// Symbolic read `array[index]` from a launch-config input array at a symbolic index; once
    /// `index` becomes a concrete `i`, it resolves to the lazily materialized `InputElement`.
    SymbolicRead { array: StringId, index: ExprId },
    /// Discarded per-thread value. Set during re-aggregation when static
    /// liveness analysis proves the register will be overwritten before being
    /// read. If the evaluator reads this, the liveness analysis has a bug.
    Discarded,
    /// Undefined value (for detecting use of uninitialized data)
    Undefined,
}

impl ExprNode {
    /// Call `f` on every child `ExprId` of this node. An exhaustive match
    /// (no wildcard) so a new variant fails to compile here instead of
    /// silently having its children skipped.
    pub fn for_each_child(&self, mut f: impl FnMut(ExprId)) {
        match self {
            ExprNode::IntConst(_)
            | ExprNode::RealConst(_)
            | ExprNode::BoolConst(_)
            | ExprNode::Symbol(_)
            | ExprNode::ParamSymbol(_)
            | ExprNode::InputElement { .. }
            | ExprNode::Discarded
            | ExprNode::Undefined => {}

            ExprNode::Neg(a)
            | ExprNode::Exp(a)
            | ExprNode::Log(a)
            | ExprNode::Sqrt(a)
            | ExprNode::Abs(a)
            | ExprNode::Sign(a)
            | ExprNode::Erf(a)
            | ExprNode::Gelu(a)
            | ExprNode::RoundEven(a)
            | ExprNode::Trunc(a)
            | ExprNode::Floor(a)
            | ExprNode::BitNot(a)
            | ExprNode::Popc(a)
            | ExprNode::Not(a)
            | ExprNode::ToFloat(a)
            | ExprNode::SymbolicRead { index: a, .. } => f(*a),

            ExprNode::Add(a, b)
            | ExprNode::Sub(a, b)
            | ExprNode::Mul(a, b)
            | ExprNode::Div(a, b)
            | ExprNode::Rem(a, b)
            | ExprNode::Max(a, b)
            | ExprNode::Min(a, b)
            | ExprNode::BitAnd(a, b)
            | ExprNode::BitOr(a, b)
            | ExprNode::BitXor(a, b)
            | ExprNode::Shl(a, b)
            | ExprNode::Shr(a, b)
            | ExprNode::LShr(a, b)
            | ExprNode::Eq(a, b)
            | ExprNode::Ne(a, b)
            | ExprNode::Lt(a, b)
            | ExprNode::Le(a, b)
            | ExprNode::Gt(a, b)
            | ExprNode::Ge(a, b)
            | ExprNode::And(a, b)
            | ExprNode::Or(a, b) => {
                f(*a);
                f(*b);
            }

            ExprNode::Select(a, b, c) => {
                f(*a);
                f(*b);
                f(*c);
            }
        }
    }

    /// The symbol identity this node denotes, if it is a symbolic atom -
    /// the single mapping from node representation to [`SymbolRef`].
    pub fn symbol_ref<'a>(&self, arena: &'a ExprArena) -> Option<SymbolRef<'a>> {
        match self {
            ExprNode::ParamSymbol(sid) => Some(SymbolRef::Param(arena.string(*sid))),
            ExprNode::InputElement { array, index } => Some(SymbolRef::Element {
                array: arena.string(*array),
                index: *index,
            }),
            ExprNode::Symbol(sym) => Some(SymbolRef::Machine(*sym)),
            _ => None,
        }
    }

    /// Whether this node is a real constant - the one case an infinity
    /// absorption rule must not treat as a finite real (see
    /// [`ExprArena::add`]).
    pub(super) fn is_real_const(&self) -> bool {
        matches!(self, ExprNode::RealConst(_))
    }

    /// This node with every child `c` replaced by `f(c)`.
    fn map_children(&self, mut f: impl FnMut(ExprId) -> ExprId) -> ExprNode {
        use ExprNode::*;
        match self.clone() {
            node @ (IntConst(_)
            | RealConst(_)
            | BoolConst(_)
            | Symbol(_)
            | ParamSymbol(_)
            | InputElement { .. }
            | Discarded
            | Undefined) => node,
            Neg(a) => Neg(f(a)),
            Exp(a) => Exp(f(a)),
            Log(a) => Log(f(a)),
            Sqrt(a) => Sqrt(f(a)),
            Abs(a) => Abs(f(a)),
            Sign(a) => Sign(f(a)),
            Erf(a) => Erf(f(a)),
            Gelu(a) => Gelu(f(a)),
            RoundEven(a) => RoundEven(f(a)),
            Trunc(a) => Trunc(f(a)),
            Floor(a) => Floor(f(a)),
            BitNot(a) => BitNot(f(a)),
            Popc(a) => Popc(f(a)),
            Not(a) => Not(f(a)),
            ToFloat(a) => ToFloat(f(a)),
            SymbolicRead { array, index } => SymbolicRead {
                array,
                index: f(index),
            },
            Add(a, b) => Add(f(a), f(b)),
            Sub(a, b) => Sub(f(a), f(b)),
            Mul(a, b) => Mul(f(a), f(b)),
            Div(a, b) => Div(f(a), f(b)),
            Rem(a, b) => Rem(f(a), f(b)),
            Max(a, b) => Max(f(a), f(b)),
            Min(a, b) => Min(f(a), f(b)),
            BitAnd(a, b) => BitAnd(f(a), f(b)),
            BitOr(a, b) => BitOr(f(a), f(b)),
            BitXor(a, b) => BitXor(f(a), f(b)),
            Shl(a, b) => Shl(f(a), f(b)),
            Shr(a, b) => Shr(f(a), f(b)),
            LShr(a, b) => LShr(f(a), f(b)),
            Eq(a, b) => Eq(f(a), f(b)),
            Ne(a, b) => Ne(f(a), f(b)),
            Lt(a, b) => Lt(f(a), f(b)),
            Le(a, b) => Le(f(a), f(b)),
            Gt(a, b) => Gt(f(a), f(b)),
            Ge(a, b) => Ge(f(a), f(b)),
            And(a, b) => And(f(a), f(b)),
            Or(a, b) => Or(f(a), f(b)),
            Select(a, b, c) => Select(f(a), f(b), f(c)),
        }
    }

    /// The `StringId` this node references, if any.
    fn string_id(&self) -> Option<StringId> {
        match self {
            ExprNode::ParamSymbol(sid) => Some(*sid),
            ExprNode::InputElement { array, .. } => Some(*array),
            ExprNode::SymbolicRead { array, .. } => Some(*array),
            _ => None,
        }
    }
}

// =========================================================================
// Arena
// =========================================================================

/// Arena-based storage for expression nodes, referenced by copyable `ExprId` handles. The serde
/// impls are the `.vcdump` format (`revolta_equivalence::vc_dump`): `IdVec` encodes exactly like a `Vec`,
/// serialized in place (no transient clone of GiB-scale arenas).
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ExprArena {
    pub(super) nodes: IdVec<ExprId, ExprNode>,
    pub(super) strings: IdVec<StringId, String>,
}

impl ExprArena {
    /// Create an empty arena.
    pub fn new() -> Self {
        Self {
            nodes: IdVec::new(),
            strings: IdVec::new(),
        }
    }

    /// Look up the node for a given id.
    pub fn node(&self, id: ExprId) -> &ExprNode {
        &self.nodes[id]
    }

    /// Number of nodes in the arena.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Look up a string by its id.
    pub fn string(&self, id: StringId) -> &str {
        &self.strings[id]
    }

    /// Check that every node's children precede it (which also bounds them) and every `StringId`
    /// is in range. Built arenas always pass; this guards dumps, where a forward or self-reference
    /// could cause unbounded recursion or an out-of-bounds panic deep inside a check.
    pub fn validate(&self) -> Result<(), String> {
        let n_strings = self.strings.len();
        for (id, node) in self.nodes.as_slice().iter().enumerate() {
            let mut bad_child = None;
            node.for_each_child(|child| {
                if id_collections::Id::to_index(child) as usize >= id && bad_child.is_none() {
                    bad_child = Some(child);
                }
            });
            if let Some(child) = bad_child {
                return Err(format!(
                    "node {} references child expression {}, but children must \
                     precede their parents (forward, self, or out-of-bounds \
                     reference)",
                    id,
                    id_collections::Id::to_index(child),
                ));
            }
            if let Some(sid) = node.string_id()
                && id_collections::Id::to_index(sid) as usize >= n_strings
            {
                return Err(format!(
                    "node {} references string {} but the arena has {} strings",
                    id,
                    id_collections::Id::to_index(sid),
                    n_strings
                ));
            }
        }
        Ok(())
    }

    // =================================================================
    // Query methods
    // =================================================================

    /// Try to evaluate as a concrete i64. Real constants coerce through the nearest f64 with `as`
    /// semantics (truncating, saturating); a real used as an integer is never exact anyway.
    pub fn as_i64(&self, id: ExprId) -> Option<i64> {
        match self.node(id) {
            ExprNode::IntConst(v) => Some(*v),
            ExprNode::RealConst(v) => Some(v.to_f64() as i64),
            ExprNode::BoolConst(b) => Some(if *b { 1 } else { 0 }),
            _ => None,
        }
    }

    /// Try to read an integer constant. Unlike [`Self::as_i64`] this does not coerce float or
    /// bool constants, so value-boundary canonicalization leaves bit-moved floats
    /// (`mov.b32 %r, %f`) untouched.
    pub fn as_int_const(&self, id: ExprId) -> Option<i64> {
        match self.node(id) {
            ExprNode::IntConst(v) => Some(*v),
            _ => None,
        }
    }

    /// Try to evaluate as a concrete u64 (see [`Self::as_i64`] for the
    /// real-constant coercion).
    pub fn as_u64(&self, id: ExprId) -> Option<u64> {
        match self.node(id) {
            ExprNode::IntConst(v) => Some(*v as u64),
            ExprNode::RealConst(v) => Some(v.to_f64() as u64),
            ExprNode::BoolConst(b) => Some(if *b { 1 } else { 0 }),
            _ => None,
        }
    }

    /// Try to evaluate as a concrete f64 (rounding: real constants are
    /// exact rationals; this is a diagnostic approximation, never fold
    /// input).
    pub fn as_f64(&self, id: ExprId) -> Option<f64> {
        match self.node(id) {
            ExprNode::IntConst(v) => Some(*v as f64),
            ExprNode::RealConst(v) => Some(v.to_f64()),
            _ => None,
        }
    }

    /// Try to evaluate as a concrete bool.
    pub fn as_bool(&self, id: ExprId) -> Option<bool> {
        match self.node(id) {
            ExprNode::BoolConst(b) => Some(*b),
            ExprNode::IntConst(v) => Some(*v != 0),
            _ => None,
        }
    }

    /// Check if this is a concrete value (int, real, or bool constant).
    pub fn is_concrete(&self, id: ExprId) -> bool {
        matches!(
            self.node(id),
            ExprNode::IntConst(_) | ExprNode::RealConst(_) | ExprNode::BoolConst(_)
        )
    }

    /// Check if this is an undefined value.
    pub fn is_undefined(&self, id: ExprId) -> bool {
        matches!(self.node(id), ExprNode::Undefined)
    }

    pub(crate) fn push(&mut self, node: ExprNode) -> ExprId {
        self.nodes.push(node)
    }

    pub(crate) fn clear(&mut self) {
        self.nodes.clear();
        self.strings.clear();
    }

    pub(super) fn push_unfolded_with_children(
        &mut self,
        id: ExprId,
        remap_child: impl FnMut(ExprId) -> ExprId,
    ) -> ExprId {
        let node = self.node(id).map_children(remap_child);
        self.push(node)
    }
}

impl Default for ExprArena {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ExprArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExprArena")
            .field("num_nodes", &self.nodes.count().to_value())
            .field("num_strings", &self.strings.count().to_value())
            .finish()
    }
}

impl Clone for ExprArena {
    fn clone(&self) -> Self {
        Self {
            nodes: self.nodes.clone(),
            strings: self.strings.clone(),
        }
    }
}

pub(crate) fn structurally_equal(
    left_arena: &ExprArena,
    left_root: ExprId,
    right_arena: &ExprArena,
    right_root: ExprId,
) -> bool {
    let same_arena = std::ptr::eq(left_arena, right_arena);
    if same_arena && left_root == right_root {
        return true;
    }
    if std::mem::discriminant(left_arena.node(left_root))
        != std::mem::discriminant(right_arena.node(right_root))
    {
        return false;
    }

    let mut pending = vec![(left_root, right_root)];
    let mut visited_pairs = HashSet::new();

    while let Some((left_id, right_id)) = pending.pop() {
        if (same_arena && left_id == right_id) || !visited_pairs.insert((left_id, right_id)) {
            continue;
        }

        let left_node = left_arena.node(left_id);
        let right_node = right_arena.node(right_id);

        // Compare string-backed atoms by text because `StringId` indices differ across arenas.
        let nodes_match = match (left_node, right_node) {
            (ExprNode::ParamSymbol(left_name), ExprNode::ParamSymbol(right_name)) => {
                left_arena.string(*left_name) == right_arena.string(*right_name)
            }
            (
                ExprNode::InputElement {
                    array: left_array,
                    index: left_index,
                },
                ExprNode::InputElement {
                    array: right_array,
                    index: right_index,
                },
            ) => {
                left_index == right_index
                    && left_arena.string(*left_array) == right_arena.string(*right_array)
            }
            (
                ExprNode::SymbolicRead {
                    array: left_array, ..
                },
                ExprNode::SymbolicRead {
                    array: right_array, ..
                },
            ) => left_arena.string(*left_array) == right_arena.string(*right_array),
            _ => left_node.map_children(|_| ExprId(0)) == right_node.map_children(|_| ExprId(0)),
        };
        if !nodes_match {
            return false;
        }

        let mut left_buffer = [ExprId(0); 3];
        let mut right_buffer = [ExprId(0); 3];
        let left_children = node_children(left_node, &mut left_buffer);
        let right_children = node_children(right_node, &mut right_buffer);
        debug_assert_eq!(left_children.len(), right_children.len());

        pending.extend(
            left_children
                .iter()
                .copied()
                .zip(right_children.iter().copied()),
        );
    }

    true
}

fn node_children<'a>(node: &ExprNode, buffer: &'a mut [ExprId; 3]) -> &'a [ExprId] {
    let mut count = 0;
    node.for_each_child(|child| {
        buffer[count] = child;
        count += 1;
    });
    &buffer[..count]
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test that `structurally_equal` matches `Sign` nodes, compares string-backed atoms by text
    // across distinct arenas, and walks shared DAGs without exponential blowup.
    #[test]
    fn structurally_equal_handles_sign_and_shared_dags_across_arenas() {
        let mut left_arena = ExprArena::new();
        let mut right_arena = ExprArena::new();

        // Offset `right_arena`'s string table so matching names receive different `StringId`s.
        let _offset = right_arena.intern_string("offset");

        let build_shared_dag = |arena: &mut ExprArena| {
            let array_name = arena.intern_string("x");
            let element = arena.input_element(array_name, 2);
            let index_param = arena.param_symbol("k");
            let table_read = arena.symbolic_read("table", index_param);

            let signed_element = arena.sign(element);
            let mut root = arena.add(signed_element, table_read);
            for _ in 0..40 {
                root = arena.add(root, root);
            }
            root
        };

        let left_root = build_shared_dag(&mut left_arena);
        let right_root = build_shared_dag(&mut right_arena);
        assert!(structurally_equal(
            &left_arena,
            left_root,
            &right_arena,
            right_root
        ));

        let negated_root = right_arena.neg(right_root);
        assert!(!structurally_equal(
            &left_arena,
            left_root,
            &right_arena,
            negated_root
        ));
    }
}
