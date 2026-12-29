//! Logarithm rewrites: LLVM's denormal-guarded `log` and CUDA libdevice's polynomial `logf`.

use std::borrow::Cow;

use rug::Rational;

use super::patterns::{Matcher, dyadic_float, dyadic_floats, within_relative_tolerance};
use crate::{ExprArena, ExprId, ExprNode, RealRepr};

/// Collapse LLVM's denormal-guarded logarithm `ln2 * log2(cond ? v * 2^32 : v) + (cond ? -32 * ln2
/// : 0)` (including factored `v * s` and `(v - 1) * s + s` forms for `s = cond ? 2^32 : 1`) to
/// `log(v)`.
pub(super) fn denormal_log(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let (base_expr, add_one) = matcher.match_add(expr_id, |scaled_log, correction| {
        let ExprNode::Select(condition, shift_branch, zero_branch) = *matcher.node(correction)
        else {
            return None;
        };
        let shift_const = matcher.constant(shift_branch)?;
        let expected_shift = -f64::from(DENORMAL_SCALE_BITS) * std::f64::consts::LN_2;
        if !(matcher.is(zero_branch, 0)
            && within_relative_tolerance(&shift_const, expected_shift, DENORMAL_LOG_TOLERANCE))
        {
            return None;
        }
        let log_arg = match_natural_log(matcher, scaled_log)?;
        unscale_denormal_arg(matcher, log_arg, condition)
    })?;

    let target = arena.to_mut();
    let argument = if add_one {
        let one = target.int(1);
        target.add(base_expr, one)
    } else {
        base_expr
    };
    Some(target.log(argument))
}

/// Collapse libdevice's bit-extracted polynomial `logf` (with `-inf` at `0`, `+inf` below `0`, and
/// `2^23` subnormal rescaling below `2^-126`) to `log(input)`.
pub(super) fn libdevice_log(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let ExprNode::Select(is_zero, neg_inf_branch, nonzero_branch) = *matcher.node(expr_id) else {
        return None;
    };
    let ExprNode::Eq(scaled_input, zero_eq) = *matcher.node(is_zero) else {
        return None;
    };
    let ExprNode::Select(is_non_negative, finite_body, pos_inf_branch) =
        *matcher.node(nonzero_branch)
    else {
        return None;
    };
    let ExprNode::Ge(checked_input, zero_ge) = *matcher.node(is_non_negative) else {
        return None;
    };
    let is_inf = |node_id: ExprId, expected: &RealRepr| matches!(matcher.node(node_id), ExprNode::RealConst(real) if real.repr() == expected);
    if !(matcher.is(zero_eq, 0)
        && matcher.is(zero_ge, 0)
        && matcher.same(checked_input, scaled_input)
        && is_inf(neg_inf_branch, &RealRepr::NegInf)
        && is_inf(pos_inf_branch, &RealRepr::PosInf))
    {
        return None;
    }

    let (raw_input, subnormal_cond) = peel_subnormal_scale(matcher, scaled_input);
    matcher.match_add(finite_body, |exponent_product, mantissa_series| {
        let exponent_expr = matcher.match_mul(exponent_product, |exp_field, const_id| {
            (matcher.constant(const_id)? == dyadic_float(LIBDEVICE_LN2)).then_some(exp_field)
        })?;
        let floor_exponent = match_mantissa_log(matcher, mantissa_series, scaled_input)?;
        matches_exponent_field(matcher, exponent_expr, floor_exponent, subnormal_cond).then_some(())
    })?;

    Some(arena.to_mut().log(raw_input))
}

const DENORMAL_LOG_TOLERANCE: f64 = 1e-6;
const DENORMAL_SCALE_BITS: u32 = 32;

const LIBDEVICE_LOG_POLYNOMIAL: [(i64, u32); 9] = [
    (-8736807, 26),
    (4726011, 25),
    (-4076403, 25),
    (9382229, 26),
    (-11196601, 26),
    (13430027, 26),
    (-8388497, 25),
    (1398095, 22),
    (-1, 1),
];
const LIBDEVICE_LN2: (i64, u32) = (1453635, 21);
const MANTISSA_SPLIT_BOUND: (i64, u32) = (11184811, 24);
const SMALLEST_NORMAL_F32: (i64, u32) = (1, 126);

fn match_natural_log(matcher: Matcher, expr_id: ExprId) -> Option<ExprId> {
    matcher.match_mul(expr_id, |ln2_factor, quotient| {
        let ExprNode::Div(log_node, ln2_divisor) = *matcher.node(quotient) else {
            return None;
        };
        let ExprNode::Log(log_arg) = *matcher.node(log_node) else {
            return None;
        };
        let factors = [
            matcher.constant(ln2_factor)?,
            matcher.constant(ln2_divisor)?,
        ];
        factors
            .iter()
            .all(|constant| {
                within_relative_tolerance(constant, std::f64::consts::LN_2, DENORMAL_LOG_TOLERANCE)
            })
            .then_some(log_arg)
    })
}

fn unscale_denormal_arg(
    matcher: Matcher,
    log_arg: ExprId,
    condition: ExprId,
) -> Option<(ExprId, bool)> {
    let scale_factor = Rational::from(1) << DENORMAL_SCALE_BITS;
    let is_scale_select = |candidate: ExprId| match *matcher.node(candidate) {
        ExprNode::Select(select_cond, shifted_val, unit_val) => {
            matcher.same(select_cond, condition)
                && matcher.constant(shifted_val) == Some(scale_factor.clone())
                && matcher.is(unit_val, 1)
        }
        _ => false,
    };

    if let ExprNode::Select(select_cond, scaled_branch, raw_branch) = *matcher.node(log_arg) {
        let (scale, unscaled_id) = matcher.scaled(scaled_branch);
        return (matcher.same(select_cond, condition)
            && scale == scale_factor
            && matcher.same(unscaled_id, raw_branch))
        .then_some((raw_branch, false));
    }
    if let Some(raw_id) = matcher.match_mul(log_arg, |raw_id, scale_id| {
        is_scale_select(scale_id).then_some(raw_id)
    }) {
        return Some((raw_id, false));
    }
    matcher.match_add(log_arg, |product_id, scale_id| {
        let predecessor_id = matcher.match_mul(product_id, |base_id, matched_scale| {
            matcher.same(matched_scale, scale_id).then_some(base_id)
        })?;
        is_scale_select(scale_id).then_some((predecessor_id, true))
    })
}

fn peel_subnormal_scale(matcher: Matcher, scaled_input: ExprId) -> (ExprId, Option<ExprId>) {
    let ExprNode::Select(subnormal_cond, rescaled_branch, raw_input) = *matcher.node(scaled_input)
    else {
        return (scaled_input, None);
    };
    let ExprNode::Lt(compared_input, bound_id) = *matcher.node(subnormal_cond) else {
        return (scaled_input, None);
    };
    let is_scaled_by_2_pow_23 = matcher
        .match_mul(rescaled_branch, |operand, factor_id| {
            (matcher.same(operand, raw_input) && matcher.is(factor_id, 1 << 23)).then_some(())
        })
        .is_some();
    if is_scaled_by_2_pow_23
        && matcher.same(compared_input, raw_input)
        && matcher.constant(bound_id) == Some(dyadic_float(SMALLEST_NORMAL_F32))
    {
        (raw_input, Some(subnormal_cond))
    } else {
        (scaled_input, None)
    }
}

fn match_mantissa_log(matcher: Matcher, expr_id: ExprId, scaled_input: ExprId) -> Option<ExprId> {
    matcher.match_add(expr_id, |quadratic_term, frac_offset| {
        let polynomial = matcher.match_mul(quadratic_term, |inner_product, matched_frac| {
            matcher
                .same(matched_frac, frac_offset)
                .then(|| {
                    matcher.match_mul(inner_product, |same_frac, poly_id| {
                        matcher.same(same_frac, frac_offset).then_some(poly_id)
                    })
                })
                .flatten()
        })?;
        if matcher.horner(polynomial, frac_offset, None)?
            != dyadic_floats(&LIBDEVICE_LOG_POLYNOMIAL)
        {
            return None;
        }

        let mantissa = matcher.minus_one(frac_offset)?;
        let floor_exponent = matcher.match_mul(mantissa, |matched_input, power_node| {
            let exp_arg = matcher.exp_arg(power_node)?;
            let negated_exp = matcher.match_mul(exp_arg, |neg_candidate, ln2_id| {
                matcher
                    .is_ln2(ln2_id)
                    .then(|| matcher.negated(neg_candidate))
                    .flatten()
            })?;
            matcher
                .same(matched_input, scaled_input)
                .then_some(negated_exp)
        })?;
        is_mantissa_split_floor(matcher, floor_exponent, scaled_input).then_some(floor_exponent)
    })
}

fn is_mantissa_split_floor(matcher: Matcher, floor_exponent: ExprId, scaled_input: ExprId) -> bool {
    let ExprNode::Floor(quotient) = *matcher.node(floor_exponent) else {
        return false;
    };
    let ExprNode::Div(log_node, ln2_id) = *matcher.node(quotient) else {
        return false;
    };
    let ExprNode::Log(ratio_id) = *matcher.node(log_node) else {
        return false;
    };
    let ExprNode::Div(matched_input, split_const) = *matcher.node(ratio_id) else {
        return false;
    };
    matcher.is_ln2(ln2_id)
        && matcher.same(matched_input, scaled_input)
        && matcher.constant(split_const) == Some(dyadic_float(MANTISSA_SPLIT_BOUND))
}

fn matches_exponent_field(
    matcher: Matcher,
    expr_id: ExprId,
    floor_exponent: ExprId,
    subnormal_cond: Option<ExprId>,
) -> bool {
    let is_converted_exponent = |candidate: ExprId| {
        matcher
            .match_mul(candidate, |converted_id, scale_id| {
                let ExprNode::ToFloat(shifted_bits) = *matcher.node(converted_id) else {
                    return None;
                };
                matcher.match_mul(shifted_bits, |matched_exp, shift_factor| {
                    (matcher.same(matched_exp, floor_exponent)
                        && matcher.is(shift_factor, 1 << 23)
                        && matcher.constant(scale_id)? == Rational::from((1, 1 << 23)))
                    .then_some(())
                })
            })
            .is_some()
    };

    let Some(subnormal_cond) = subnormal_cond else {
        return is_converted_exponent(expr_id);
    };
    matcher
        .match_add(expr_id, |field_id, bias_select| {
            let ExprNode::Select(condition, bias_branch, zero_branch) = *matcher.node(bias_select)
            else {
                return None;
            };
            (is_converted_exponent(field_id)
                && matcher.same(condition, subnormal_cond)
                && matcher.is(bias_branch, -23)
                && matcher.is(zero_branch, 0))
            .then_some(())
        })
        .is_some()
}
