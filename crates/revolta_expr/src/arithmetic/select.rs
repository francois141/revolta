//! Lift `select` idioms — redundant equality guards, ordering clamps, `expf` overflow/underflow
//! guards, and denormal-safe root rescaling — into their exact real operations.

use revolta_common::commutative::either;

use crate::concrete_real_arithmetic::f32_log2_e_sign;
use crate::symbolic_full::{ExprArena, ExprId, ExprNode, Real, RealRepr, Type};

use super::{rational_constant, same_operand, same_value};

/// Collapse `(x == y) ? x : y` (or `(y == x) ? x : y`) to `y`.
pub fn equal_arms(
    arena: &ExprArena,
    condition: ExprId,
    then: ExprId,
    otherwise: ExprId,
) -> Option<ExprId> {
    if arena.has_undefined(condition) || arena.has_undefined(then) {
        return None;
    }
    match *arena.node(condition) {
        ExprNode::Eq(x, y)
            if (same_value(arena, x, then) && same_value(arena, y, otherwise))
                || (same_value(arena, x, otherwise) && same_value(arena, y, then)) =>
        {
            Some(otherwise)
        }
        _ => None,
    }
}

pub fn real_arms(
    arena: &mut ExprArena,
    ty: Type,
    condition: ExprId,
    then: ExprId,
    otherwise: ExprId,
) -> Option<ExprId> {
    exp_range_guard(arena, condition, then, otherwise)
        .or_else(|| scaled_root(arena, ty, condition, then, otherwise))
        .or_else(|| clamp_against_constant(arena, ty, condition, then, otherwise))
}

/// Lift an ordering select between two values (such as `x <= y ? y : x`) into `max` or `min`.
pub fn ordered_arms(
    arena: &mut ExprArena,
    ty: Type,
    condition: ExprId,
    then: ExprId,
    otherwise: ExprId,
) -> Option<ExprId> {
    let (low, high) = match *arena.node(condition) {
        ExprNode::Le(x, y) | ExprNode::Lt(x, y) => (x, y),
        ExprNode::Ge(x, y) | ExprNode::Gt(x, y) => (y, x),
        _ => return None,
    };

    if same_value(arena, then, high) && same_value(arena, otherwise, low) {
        Some(arena.max(ty, otherwise, then))
    } else if same_value(arena, then, low) && same_value(arena, otherwise, high) {
        Some(arena.min(ty, otherwise, then))
    } else {
        None
    }
}

fn clamp_against_constant(
    arena: &mut ExprArena,
    ty: Type,
    condition: ExprId,
    then: ExprId,
    otherwise: ExprId,
) -> Option<ExprId> {
    let is_constant = |id| {
        matches!(
            arena.value_node(id),
            ExprNode::RealConst(_) | ExprNode::IntConst(_)
        )
    };
    if !is_constant(then) && !is_constant(otherwise) {
        return None;
    }
    ordered_arms(arena, ty, condition, then, otherwise)
}

/// Strip LLVM `expf`'s `f32` underflow (`0`) and overflow (`+inf`) guards around
/// `exp2(x * ±log2(e))`, which do not apply over unbounded mathematical reals.
fn exp_range_guard(
    arena: &ExprArena,
    condition: ExprId,
    then: ExprId,
    otherwise: ExprId,
) -> Option<ExprId> {
    let exp_argument = |id: ExprId| {
        let ExprNode::Exp2(argument) = *arena.value_node(id) else {
            return None;
        };
        let ExprNode::Mul(p, q) = *arena.value_node(argument) else {
            return None;
        };
        either(p, q, |x, factor| {
            let ExprNode::RealConst(real) = arena.value_node(factor) else {
                return None;
            };
            f32_log2_e_sign(real).map(|sign| (x, sign))
        })
    };

    let (exponential, constant, constant_when) = match (exp_argument(then), exp_argument(otherwise))
    {
        (Some(_), None) => (then, otherwise, false),
        (None, Some(_)) => (otherwise, then, true),
        _ => return None,
    };
    let (x, sign) = exp_argument(exponential)?;

    // Match `x` or `-x` in the comparison since LLVM folds `exp(-y)`'s negation into `y`'s guard.
    let sign_of = |operand: ExprId| {
        if same_operand(arena, operand, x) {
            return Some(sign);
        }
        match (arena.value_node(operand), arena.value_node(x)) {
            (&ExprNode::Neg(inner), _) if same_operand(arena, inner, x) => Some(-sign),
            (_, &ExprNode::Neg(inner)) if same_operand(arena, inner, operand) => Some(-sign),
            _ => None,
        }
    };

    let (left, right, is_upper_cmp) = match *arena.node(condition) {
        ExprNode::Lt(l, r) | ExprNode::Le(l, r) => (l, r, true),
        ExprNode::Gt(l, r) | ExprNode::Ge(l, r) => (l, r, false),
        _ => return None,
    };
    let (operand_sign, raw_bound, takes_constant_below) = match (sign_of(left), sign_of(right)) {
        (Some(s), None) => (s, arena.as_f64(right)?, is_upper_cmp == constant_when),
        (None, Some(s)) => (s, arena.as_f64(left)?, is_upper_cmp != constant_when),
        _ => return None,
    };
    let (bound, below) = if operand_sign > 0.0 {
        (raw_bound, takes_constant_below)
    } else {
        (-raw_bound, !takes_constant_below)
    };

    let underflow = -149.0 * std::f64::consts::LN_2;
    let overflow = f64::from(f32::MAX).ln();
    let is_valid_guard = match arena.value_node(constant) {
        ExprNode::RealConst(real) => match real.repr() {
            RealRepr::Rational(_) => *real == Real::zero() && below && bound <= underflow,
            RealRepr::PosInf => !below && bound >= overflow,
            RealRepr::NegInf => false,
        },
        _ => false,
    };
    is_valid_guard.then_some(exponential)
}

/// Collapse OCML's denormal-safe root `c ? k * r(c ? v * s : v) : r(c ? v * s : v)` to `r(v)`
/// when `k^2 = s` (`rsqrt`) or `k^2 * s = 1` (`sqrt`).
fn scaled_root(
    arena: &mut ExprArena,
    ty: Type,
    condition: ExprId,
    then: ExprId,
    otherwise: ExprId,
) -> Option<ExprId> {
    if arena.has_undefined(condition) {
        return None;
    }
    let root_input = |arena: &ExprArena, id: ExprId, take_then: bool| {
        let (operand, is_reciprocal) = match *arena.value_node(id) {
            ExprNode::Rsqrt(operand) => (operand, true),
            ExprNode::Sqrt(operand) => (operand, false),
            _ => return None,
        };
        match *arena.value_node(operand) {
            ExprNode::Select(selected, then_arm, else_arm) if selected == condition => {
                let arm = if take_then { then_arm } else { else_arm };
                Some((arm, is_reciprocal))
            }
            _ => None,
        }
    };

    for (scaled_arm, scaled_when, plain_arm, plain_when) in [
        (then, true, otherwise, false),
        (otherwise, false, then, true),
    ] {
        let Some((v, is_reciprocal)) = root_input(arena, plain_arm, plain_when) else {
            continue;
        };
        let ExprNode::Mul(p, q) = *arena.value_node(scaled_arm) else {
            continue;
        };
        let Some((root, outer_scale)) =
            either(p, q, |root, k| Some((root, rational_constant(arena, k)?)))
        else {
            continue;
        };
        // Reject non-positive multipliers before squaring so `-k * sqrt(s * v)` cannot collapse
        // to `+sqrt(v)`.
        if outer_scale.cmp0() != std::cmp::Ordering::Greater {
            continue;
        }

        let Some((input, scaled_is_reciprocal)) = root_input(arena, root, scaled_when) else {
            continue;
        };
        let ExprNode::Mul(p, q) = *arena.value_node(input) else {
            continue;
        };
        let Some(inner_scale) = either(p, q, |x, s| {
            same_operand(arena, x, v)
                .then(|| rational_constant(arena, s))
                .flatten()
        }) else {
            continue;
        };

        let square = rug::Rational::from(outer_scale * outer_scale);
        let scales_cancel = if is_reciprocal {
            square == *inner_scale
        } else {
            square * inner_scale == 1
        };
        if scaled_is_reciprocal == is_reciprocal && scales_cancel {
            return Some(if is_reciprocal {
                arena.rsqrt(ty, v)
            } else {
                arena.sqrt(ty, v)
            });
        }
    }

    None
}
