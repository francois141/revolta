//! ISA-independent compiler and IEEE-754 idioms lifted to real operations on
//! [`crate::symbolic_full`] during frontend symbolic execution.

pub mod clamp;
pub mod compare;
pub mod convert;
pub mod encoding;
pub mod exponent;
pub mod float_fields;
pub mod lut;
pub mod packed;
pub mod permute;
pub mod select;
pub mod sign;

use crate::symbolic_full::{ExprArena, ExprId, ExprNode, RealRepr, Type};

const MAX_COMMUTATIVE_DEPTH: u32 = 4;

/// Check whether two expressions denote the same value up to bounded commutativity of
/// `Add`, `Mul`, `Max`, and `Min`, matching equal constants, inputs, and parameters across nodes.
pub fn same_value(arena: &ExprArena, left: ExprId, right: ExprId) -> bool {
    same_value_within(arena, left, right, MAX_COMMUTATIVE_DEPTH)
}

fn same_value_within(arena: &ExprArena, left: ExprId, right: ExprId, depth: u32) -> bool {
    let (left_id, right_id) = (arena.value(left), arena.value(right));
    if left_id == right_id {
        return true;
    }

    let (left_node, right_node) = (arena.node(left_id), arena.node(right_id));
    if matches!(
        left_node,
        ExprNode::IntConst(_)
            | ExprNode::RealConst(_)
            | ExprNode::BoolConst(_)
            | ExprNode::InputElement { .. }
            | ExprNode::ParamSymbol(_)
    ) {
        return left_node == right_node;
    }

    if depth == 0 || arena.ty(left_id) != arena.ty(right_id) {
        return false;
    }

    let (left_a, left_b, right_a, right_b) = match (left_node, right_node) {
        (ExprNode::Add(a, b), ExprNode::Add(u, v))
        | (ExprNode::Mul(a, b), ExprNode::Mul(u, v))
        | (ExprNode::Max(a, b), ExprNode::Max(u, v))
        | (ExprNode::Min(a, b), ExprNode::Min(u, v)) => (*a, *b, *u, *v),
        _ => return false,
    };

    let same = |lhs, rhs| same_value_within(arena, lhs, rhs, depth - 1);
    (same(left_a, right_a) && same(left_b, right_b))
        || (same(left_a, right_b) && same(left_b, right_a))
}

fn is_float_value(arena: &ExprArena, expr: ExprId) -> bool {
    // Kernel `InputElement` nodes carry no machine `Type` and always represent real inputs.
    matches!(arena.ty(expr), Some(Type::Float(_) | Type::Real))
        || matches!(arena.node(expr), ExprNode::InputElement { .. })
}

fn concrete_word(arena: &ExprArena, expr: ExprId) -> Option<u32> {
    arena
        .as_int_const(expr)
        .and_then(|value| u32::try_from(value).ok())
}

fn rational_constant(arena: &ExprArena, expr: ExprId) -> Option<&rug::Rational> {
    match arena.value_node(expr) {
        ExprNode::RealConst(real) => match real.repr() {
            RealRepr::Rational(rational) => Some(rational),
            RealRepr::NegInf | RealRepr::PosInf => None,
        },
        _ => None,
    }
}

fn same_operand(arena: &ExprArena, left: ExprId, right: ExprId) -> bool {
    // Separate source-modifier reads (`|v|` or `-v`) allocate distinct nodes for the same input.
    left == right
        || matches!(
            (arena.value_node(left), arena.value_node(right)),
            (ExprNode::Abs(x), ExprNode::Abs(y)) | (ExprNode::Neg(x), ExprNode::Neg(y)) if x == y
        )
}
