//! ISA-independent compiler and IEEE-754 idioms lifted to real operations on
//! [`crate::symbolic_full`] during frontend symbolic execution.

pub mod clamp;
pub mod compare;
pub mod convert;
pub mod encoding;
pub mod exponent;
pub mod float_fields;
pub mod lut;
pub mod select;
pub mod sign;

use std::collections::HashSet;

use crate::symbolic_full::{ExprArena, ExprId, ExprNode, RealRepr, Type};

/// Whether two expressions are the same value: one node, or equal constants, input elements
/// or parameters, which separate executions create as separate nodes, or one operation of
/// the same values, a commutative one's in either order (two lanes combining a swapped pair).
pub fn same_value(arena: &ExprArena, a: ExprId, b: ExprId) -> bool {
    same_value_within(arena, a, b, COMMUTED_DEPTH, &mut HashSet::new())
}

/// How many commutative operations deep `same_value` looks for swapped operands.
const COMMUTED_DEPTH: u32 = 4;

fn same_value_within(
    arena: &ExprArena,
    a: ExprId,
    b: ExprId,
    depth: u32,
    same: &mut HashSet<(ExprId, ExprId)>,
) -> bool {
    let (a, b) = (arena.value(a), arena.value(b));
    if a == b || same.contains(&(a, b)) {
        return true;
    }
    let (a_ty, b_ty) = (arena.ty(a), arena.ty(b));
    let (a_node, b_node) = (arena.node(a), arena.node(b));
    let atom = matches!(
        a_node,
        ExprNode::IntConst(_)
            | ExprNode::RealConst(_)
            | ExprNode::BoolConst(_)
            | ExprNode::InputElement { .. }
            | ExprNode::ParamSymbol(_)
    );
    if atom {
        return a_node == b_node;
    }
    let (Some(a_operands), Some(b_operands)) = (operands(a_node), operands(b_node)) else {
        return false;
    };
    if a_ty != b_ty || std::mem::discriminant(a_node) != std::mem::discriminant(b_node) {
        return false;
    }

    let mut in_order = || {
        a_operands
            .iter()
            .zip(&b_operands)
            .all(|(&x, &u)| same_value_within(arena, x, u, depth, same))
    };
    let commutative = matches!(
        a_node,
        ExprNode::Add(..) | ExprNode::Mul(..) | ExprNode::Max(..) | ExprNode::Min(..)
    );
    let equal = in_order()
        || (commutative && depth > 0 && {
            let ([x, y], [u, v]) = (
                [a_operands[0], a_operands[1]],
                [b_operands[0], b_operands[1]],
            );
            same_value_within(arena, x, v, depth - 1, same)
                && same_value_within(arena, y, u, depth - 1, same)
        });
    if equal {
        same.insert((a, b));
    }
    equal
}

/// The operands of an operation that is determined by them and its kind alone.
fn operands(node: &ExprNode) -> Option<Vec<ExprId>> {
    use ExprNode::*;
    match node {
        IntConst(_) | RealConst(_) | BoolConst(_) | Symbol(_) | ParamSymbol(_) => None,
        InputElement { .. } | Prmt { .. } | SymbolicRead { .. } | Discarded | Undefined => None,
        Neg(_) | Exp(_) | Exp2(_) | Log(_) | Log2(_) | Sqrt(_) | Rcp(_) | Erf(_) | Gelu(_)
        | Tanh(_) | Rsqrt(_) | Sigmoid(_) | Abs(_) | Sign(_) | RoundEven(_) | Trunc(_)
        | Floor(_) | BitNot(_) | Popc(_) | Not(_) | ToFloat(_) | Add(..) | Sub(..) | Mul(..)
        | Div(..) | Rem(..) | Max(..) | Min(..) | BitAnd(..) | BitOr(..) | BitXor(..) | Shl(..)
        | Shr(..) | LShr(..) | Eq(..) | Ne(..) | Lt(..) | Le(..) | Gt(..) | Ge(..) | And(..)
        | Or(..) | Copysign(..) | Select(..) | Fma(..) | Median3(..) => {
            let mut operands = Vec::new();
            node.for_each_child(|child| operands.push(child));
            Some(operands)
        }
    }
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
