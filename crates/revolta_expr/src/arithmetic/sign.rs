//! A float's sign bit under an untyped bit operation: libdevice's sign transfer `(x & sign) |
//! y` and nvcc's `and` with the magnitude mask on a value a float operation produced. (A
//! float-typed sign mask needs no reading: lowering writes it as `-x` or `|x|`.)

use revolta_common::commutative::either;

use super::is_float_value;
use crate::symbolic_full::{ExprArena, ExprId, ExprNode, FloatSignMask, Type, Width};

/// Lift `(x & sign_bit) | y` on floats `x` and `y` to `x < 0 ? -|y| : y`.
pub fn sign_transfer(
    arena: &mut ExprArena,
    ty: Type,
    left: ExprId,
    right: ExprId,
) -> Option<ExprId> {
    let width @ Width(16..=64) = ty.width()? else {
        return None;
    };
    let is_sign_mask = |operand: ExprId| {
        arena
            .as_int_const(operand)
            .is_some_and(|word| FloatSignMask::SignBit.matches_bits(word, width))
    };

    let (sign_source, value) = either(left, right, |masked, target| {
        let ExprNode::BitAnd(and_left, and_right) = *arena.node(masked) else {
            return None;
        };
        let source = either(and_left, and_right, |candidate, mask| {
            is_sign_mask(mask).then_some(candidate)
        })?;
        (is_float_value(arena, source) && is_float_value(arena, target)).then_some((source, target))
    })?;

    let float_ty = Type::Float(width);
    let zero = arena.int(0);
    let is_negative = arena.lt(Type::Pred, sign_source, zero);
    let magnitude = arena.abs(float_ty, value);
    let negated = arena.neg(float_ty, magnitude);
    Some(arena.select(float_ty, is_negative, negated, value))
}

/// Lift an untyped `x & magnitude_mask` on a float result `x` of the same width to `|x|`.
pub fn abs_mask(arena: &mut ExprArena, ty: Type, left: ExprId, right: ExprId) -> Option<ExprId> {
    if matches!(ty, Type::Float(_)) {
        return None;
    }
    let width = ty.width()?;
    if !matches!(width, Width(16 | 32 | 64)) {
        return None;
    }

    let is_magnitude_mask = |operand: ExprId| {
        arena
            .as_int_const(operand)
            .is_some_and(|word| FloatSignMask::Magnitude.matches_bits(word, width))
    };
    let is_matching_float = |operand: ExprId| arena.ty(operand) == Some(Type::Float(width));

    let float_operand = either(left, right, |candidate, mask| {
        (is_magnitude_mask(mask) && is_matching_float(candidate)).then_some(candidate)
    })?;
    Some(arena.abs(Type::Float(width), float_operand))
}
