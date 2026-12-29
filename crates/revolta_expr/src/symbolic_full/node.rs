//! Unfolded expression nodes, machine types, and the arena tracking each node's folded value.

use std::fmt;

use id_collections::{IdVec, id_type};

use super::prmt::PrmtSelector;
use crate::symbolic_simplified;

pub use crate::concrete_real_arithmetic::{IntegerRounding, NanError, Real, RealRepr};
pub use crate::symbolic_simplified::SymbolId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Width(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Signedness {
    Signed,
    Unsigned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    /// Mathematical real with no machine width.
    Real,
    Float(Width),
    Int(Signedness, Width),
    Bits(Width),
    Pred,
}

impl Type {
    pub(crate) fn width(self) -> Option<Width> {
        match self {
            Type::Float(width) | Type::Int(_, width) | Type::Bits(width) => Some(width),
            Type::Real | Type::Pred => None,
        }
    }
}

#[id_type(serde = true)]
pub struct ExprId(pub u32);

#[id_type(serde = true)]
pub struct StringId(pub u32);

#[derive(Debug, Clone, PartialEq)]
pub enum ExprNode {
    IntConst(i64),
    RealConst(Real),
    BoolConst(bool),
    /// Fresh unknown value with no launch-config identity.
    Symbol(SymbolId),
    /// Launch-config symbolic parameter (`sym:NAME`).
    ParamSymbol(StringId),
    InputElement {
        array: StringId,
        index: u64,
    },

    Add(ExprId, ExprId),
    Sub(ExprId, ExprId),
    Mul(ExprId, ExprId),
    Div(ExprId, ExprId),
    Rem(ExprId, ExprId),
    Neg(ExprId),

    Exp(ExprId),
    Exp2(ExprId),
    Log(ExprId),
    Log2(ExprId),
    Sqrt(ExprId),
    Rcp(ExprId),
    Erf(ExprId),
    Gelu(ExprId),
    Tanh(ExprId),
    Rsqrt(ExprId),
    Sigmoid(ExprId),

    Max(ExprId, ExprId),
    Min(ExprId, ExprId),
    Median3(ExprId, ExprId, ExprId),
    Abs(ExprId),
    Sign(ExprId),
    RoundEven(ExprId),
    Trunc(ExprId),
    Floor(ExprId),

    BitAnd(ExprId, ExprId),
    BitOr(ExprId, ExprId),
    BitXor(ExprId, ExprId),
    BitNot(ExprId),
    Popc(ExprId),
    Shl(ExprId, ExprId),
    Shr(ExprId, ExprId),
    LShr(ExprId, ExprId),
    /// Select four bytes from two 32-bit words according to `selector`.
    Prmt {
        a: ExprId,
        b: ExprId,
        selector: PrmtSelector,
    },

    Eq(ExprId, ExprId),
    Ne(ExprId, ExprId),
    Lt(ExprId, ExprId),
    Le(ExprId, ExprId),
    Gt(ExprId, ExprId),
    Ge(ExprId, ExprId),

    And(ExprId, ExprId),
    Or(ExprId, ExprId),
    Not(ExprId),

    Select(ExprId, ExprId, ExprId),
    Copysign(ExprId, ExprId),
    ToFloat(ExprId),
    Fma(ExprId, ExprId, ExprId),
    SymbolicRead {
        array: StringId,
        index: ExprId,
    },
    Discarded,
    Undefined,
}

impl ExprNode {
    pub fn for_each_child(&self, mut visit: impl FnMut(ExprId)) {
        use ExprNode::*;
        match self {
            IntConst(_)
            | RealConst(_)
            | BoolConst(_)
            | Symbol(_)
            | ParamSymbol(_)
            | InputElement { .. }
            | Discarded
            | Undefined => {}

            Neg(operand)
            | Exp(operand)
            | Exp2(operand)
            | Log(operand)
            | Log2(operand)
            | Sqrt(operand)
            | Rcp(operand)
            | Erf(operand)
            | Gelu(operand)
            | Tanh(operand)
            | Rsqrt(operand)
            | Sigmoid(operand)
            | Abs(operand)
            | Sign(operand)
            | RoundEven(operand)
            | Trunc(operand)
            | Floor(operand)
            | BitNot(operand)
            | Popc(operand)
            | Not(operand)
            | ToFloat(operand)
            | SymbolicRead { index: operand, .. } => visit(*operand),

            Add(left, right)
            | Sub(left, right)
            | Mul(left, right)
            | Div(left, right)
            | Rem(left, right)
            | Max(left, right)
            | Min(left, right)
            | BitAnd(left, right)
            | BitOr(left, right)
            | BitXor(left, right)
            | Shl(left, right)
            | Shr(left, right)
            | LShr(left, right)
            | Eq(left, right)
            | Ne(left, right)
            | Lt(left, right)
            | Le(left, right)
            | Gt(left, right)
            | Ge(left, right)
            | And(left, right)
            | Or(left, right)
            | Copysign(left, right)
            | Prmt {
                a: left, b: right, ..
            } => {
                visit(*left);
                visit(*right);
            }

            Select(first, second, third)
            | Fma(first, second, third)
            | Median3(first, second, third) => {
                visit(*first);
                visit(*second);
                visit(*third);
            }
        }
    }

    pub(super) fn is_constant(&self) -> bool {
        matches!(
            self,
            ExprNode::IntConst(_) | ExprNode::RealConst(_) | ExprNode::BoolConst(_)
        )
    }
}

/// Unfolded expression nodes paired with each node's collapsed value.
pub struct ExprArena {
    pub(super) nodes: IdVec<ExprId, ExprNode>,
    pub(crate) strings: IdVec<StringId, String>,
    pub(super) types: IdVec<ExprId, Option<Type>>,
    pub(super) values: IdVec<ExprId, ExprId>,
    pub(super) domain_facts: IdVec<ExprId, symbolic_simplified::DomainFact>,
    pub(super) scratch: symbolic_simplified::ExprArena,
}

impl ExprArena {
    pub fn new() -> Self {
        Self {
            nodes: IdVec::new(),
            strings: IdVec::new(),
            types: IdVec::new(),
            values: IdVec::new(),
            domain_facts: IdVec::new(),
            scratch: symbolic_simplified::ExprArena::new(),
        }
    }

    /// Machine type of an operation node, or `None` for an atom.
    pub fn ty(&self, expr_id: ExprId) -> Option<Type> {
        self.types[expr_id]
    }

    pub fn node(&self, expr_id: ExprId) -> &ExprNode {
        &self.nodes[expr_id]
    }

    pub fn string(&self, string_id: StringId) -> &str {
        &self.strings[string_id]
    }

    /// Collapsed constant, operand, or `InputElement` node ID for `expr_id`, or `expr_id` itself.
    pub fn value(&self, expr_id: ExprId) -> ExprId {
        self.values[expr_id]
    }

    pub fn value_node(&self, expr_id: ExprId) -> &ExprNode {
        self.node(self.value(expr_id))
    }

    /// Read a concrete constant as `i64`, truncating real constants via `f64 as i64`.
    pub fn as_i64(&self, expr_id: ExprId) -> Option<i64> {
        match self.value_node(expr_id) {
            ExprNode::IntConst(value) => Some(*value),
            ExprNode::RealConst(value) => Some(value.to_f64() as i64),
            ExprNode::BoolConst(value) => Some(i64::from(*value)),
            _ => None,
        }
    }

    pub fn as_int_const(&self, expr_id: ExprId) -> Option<i64> {
        match self.value_node(expr_id) {
            ExprNode::IntConst(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_f64(&self, expr_id: ExprId) -> Option<f64> {
        match self.value_node(expr_id) {
            ExprNode::IntConst(value) => Some(*value as f64),
            ExprNode::RealConst(value) => Some(value.to_f64()),
            _ => None,
        }
    }

    pub fn as_bool(&self, expr_id: ExprId) -> Option<bool> {
        match self.value_node(expr_id) {
            ExprNode::BoolConst(value) => Some(*value),
            ExprNode::IntConst(value) => Some(*value != 0),
            _ => None,
        }
    }

    pub fn is_concrete(&self, expr_id: ExprId) -> bool {
        self.value_node(expr_id).is_constant()
    }

    pub fn is_undefined(&self, expr_id: ExprId) -> bool {
        matches!(self.value_node(expr_id), ExprNode::Undefined)
    }

    pub fn undefined_dependence(&self) -> IdVec<ExprId, bool> {
        let mut depends_on_undefined: IdVec<ExprId, bool> = IdVec::new();
        for (node_id, node) in self.nodes.iter() {
            let value_id = self.value(node_id);
            // Follow the collapsed value so dead branches of concrete `Select`s are ignored.
            let has_undefined = if value_id != node_id {
                depends_on_undefined[value_id]
            } else {
                let mut child_has_undefined = matches!(node, ExprNode::Undefined);
                node.for_each_child(|child_id| {
                    child_has_undefined |= depends_on_undefined[child_id];
                });
                child_has_undefined
            };
            let _ = depends_on_undefined.push(has_undefined);
        }
        depends_on_undefined
    }

    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub(super) fn push_operation(
        &mut self,
        node: ExprNode,
        op_type: Type,
        value: Option<ExprId>,
        fact: symbolic_simplified::DomainFact,
    ) -> ExprId {
        self.push(node, Some(op_type), value, fact)
    }

    pub(super) fn atom(&mut self, node: ExprNode) -> ExprId {
        use symbolic_simplified::DomainFact;
        let fact = match &node {
            ExprNode::IntConst(value) => DomainFact::from_int(*value),
            ExprNode::RealConst(real) => DomainFact::from_real(real),
            ExprNode::Symbol(_) | ExprNode::ParamSymbol(_) | ExprNode::InputElement { .. } => {
                DomainFact::Finite
            }
            ExprNode::BoolConst(_) | ExprNode::Discarded | ExprNode::Undefined => {
                DomainFact::Unknown
            }
            _ => unreachable!("only leaf atoms pass through ExprArena::atom"),
        };
        self.push(node, None, None, fact)
    }

    fn push(
        &mut self,
        node: ExprNode,
        op_type: Option<Type>,
        value: Option<ExprId>,
        fact: symbolic_simplified::DomainFact,
    ) -> ExprId {
        let node_id = self.nodes.push(node);
        let type_slot = self.types.push(op_type);
        let value_slot = self.values.push(value.unwrap_or(node_id));
        let fact_slot = self.domain_facts.push(fact);
        debug_assert!(type_slot == node_id && value_slot == node_id && fact_slot == node_id);
        node_id
    }
}

impl Default for ExprArena {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for ExprArena {
    fn clone(&self) -> Self {
        Self {
            nodes: self.nodes.clone(),
            strings: self.strings.clone(),
            types: self.types.clone(),
            values: self.values.clone(),
            domain_facts: self.domain_facts.clone(),
            scratch: symbolic_simplified::ExprArena::new(),
        }
    }
}

impl fmt::Debug for ExprArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExprArena")
            .field("num_nodes", &self.nodes.len())
            .field("num_strings", &self.strings.len())
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatSignMask {
    SignBit,
    Magnitude,
}

impl FloatSignMask {
    pub(crate) fn matches_bits(self, word: i64, width: Width) -> bool {
        let bit_width = width.0;
        let masked_word = word as u64 & (u64::MAX >> (64 - bit_width));
        let sign_bit = 1u64 << (bit_width - 1);

        let expected_mask = match self {
            Self::SignBit => sign_bit,
            Self::Magnitude => sign_bit - 1,
        };
        masked_word == expected_mask
    }
}
