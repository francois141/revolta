//! Lowering of base-2 exponential and logarithm operations (`2^x` and `log2(x)`), collapsing
//! FP32-scaled `2^(x * log2 e)` and `log2(x) * ln 2` compiler idioms under [`Lowering::Folded`].

use crate::concrete_real_arithmetic::{
    RealRepr, f32_log2_e_sign, f32_recip_log2_e_rational, is_folded_ln2_rational,
};
use crate::lower::Lowering;
use crate::symbolic_simplified as simplified;

pub(super) fn lower_exp2(
    target: &mut simplified::ExprArena,
    exponent: simplified::ExprId,
    lowering: Lowering,
) -> simplified::ExprId {
    if lowering == Lowering::Folded
        && let Some(natural_exponent) = factor_f32_log2e(target, exponent)
    {
        return target.exp(natural_exponent);
    }
    let ln2 = ln2_node(target, lowering);
    let scaled = target.mul(exponent, ln2);
    target.exp(scaled)
}

pub(super) fn lower_log2(
    target: &mut simplified::ExprArena,
    operand: simplified::ExprId,
    lowering: Lowering,
) -> simplified::ExprId {
    let natural_log = target.log(operand);
    let ln2 = ln2_node(target, lowering);
    target.div(natural_log, ln2)
}

/// Collapse `log2(v) * f32(ln 2)` (`(log(v) / ln 2) * f32(ln 2)`) to `log(v)`.
pub(super) fn lower_mul(
    target: &mut simplified::ExprArena,
    left: simplified::ExprId,
    right: simplified::ExprId,
) -> simplified::ExprId {
    for (quotient_id, factor_id) in [(left, right), (right, left)] {
        if is_folded_ln2(target, factor_id)
            && let simplified::ExprNode::Div(log_id, divisor_id) = *target.node(quotient_id)
            && is_folded_ln2(target, divisor_id)
            && matches!(target.node(log_id), simplified::ExprNode::Log(_))
        {
            return log_id;
        }
    }
    target.mul(left, right)
}

fn ln2_node(target: &mut simplified::ExprArena, lowering: Lowering) -> simplified::ExprId {
    match lowering {
        Lowering::Folded => {
            target.real(simplified::Real::from_rational(f32_recip_log2_e_rational()))
        }
        Lowering::Exact => {
            let two = target.int(2);
            target.log(two)
        }
    }
}

fn is_folded_ln2(target: &simplified::ExprArena, expr_id: simplified::ExprId) -> bool {
    let simplified::ExprNode::RealConst(real) = target.node(expr_id) else {
        return false;
    };
    matches!(real.repr(), RealRepr::Rational(rational) if is_folded_ln2_rational(rational))
}

/// Factor an exact FP32 `±log2(e)` constant out of a product or sum so `exponent == log2(e) *
/// factor_f32_log2e(exponent)`.
fn factor_f32_log2e(
    target: &mut simplified::ExprArena,
    exponent: simplified::ExprId,
) -> Option<simplified::ExprId> {
    match target.node(exponent).clone() {
        simplified::ExprNode::Mul(left, right) => {
            for (const_id, other_id) in [(left, right), (right, left)] {
                let simplified::ExprNode::RealConst(real) = target.node(const_id) else {
                    continue;
                };
                if let Some(sign) = f32_log2_e_sign(real) {
                    return Some(if sign < 0.0 {
                        target.neg(other_id)
                    } else {
                        other_id
                    });
                }
            }
            None
        }
        simplified::ExprNode::Add(left, right) => {
            let factored_left = factor_f32_log2e(target, left)?;
            let factored_right = factor_f32_log2e(target, right)?;
            Some(target.add(factored_left, factored_right))
        }
        _ => None,
    }
}
