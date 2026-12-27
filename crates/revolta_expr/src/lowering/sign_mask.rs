//! Float-typed sign-bit masks: `x ^ sign_bit` lowers to `-x` and `x & magnitude_mask` lowers
//! to `|x|`, while integer and untyped bit operations stay bitwise.

use revolta_common::commutative::either;

use crate::symbolic_full::{self as full, FloatSignMask};
use crate::symbolic_simplified as simplified;

pub(super) fn masked_float_operand(
    target: &simplified::ExprArena,
    ty: full::Type,
    left: simplified::ExprId,
    right: simplified::ExprId,
    mask: FloatSignMask,
) -> Option<simplified::ExprId> {
    let full::Type::Float(width @ full::Width(1..=64)) = ty else {
        return None;
    };

    either(left, right, |operand, mask_node| {
        let is_mask = matches!(
            *target.node(mask_node),
            simplified::ExprNode::IntConst(word) if mask.matches_bits(word, width)
        );
        // Integer constants, booleans, and `Undefined` cannot hold a real-valued float operand.
        let is_float_operand = !matches!(
            target.node(operand),
            simplified::ExprNode::IntConst(_)
                | simplified::ExprNode::BoolConst(_)
                | simplified::ExprNode::Undefined
        );
        (is_mask && is_float_operand).then_some(operand)
    })
}
