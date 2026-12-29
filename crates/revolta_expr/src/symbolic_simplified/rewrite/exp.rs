//! Exponential rewrites: LLVM's denormal-guarded `exp`, CUDA libdevice's split-constant accurate
//! `expf`, and ROCm OCML's polynomial `expm1f`.

use std::borrow::Cow;

use revolta_common::commutative::either;
use rug::Rational;

use super::patterns::{Matcher, dyadic_float, dyadic_floats, scaled_node};
use crate::concrete_real_arithmetic::{f32_log2_e_rational, f32_recip_log2_e_rational};
use crate::{ExprArena, ExprId, ExprNode};

/// Collapse LLVM's denormal-guarded exponential `cond ? K * exp(arg + d) : exp(arg)` to `exp(arg)`
/// when `K` matches `e^{-d}` within FP32 rounding tolerance.
pub(super) fn denormal_exp(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let ExprNode::Select(condition, true_branch, false_branch) = *matcher.node(expr_id) else {
        return None;
    };

    let (base_expr, scale) = match_guarded_exp(
        matcher,
        condition,
        true_branch,
        false_branch,
        SelectSide::TrueBranch,
    )
    .or_else(|| {
        match_guarded_exp(
            matcher,
            condition,
            true_branch,
            false_branch,
            SelectSide::FalseBranch,
        )
    })?;

    let target = arena.to_mut();
    let argument = scaled_node(target, &scale, base_expr);
    Some(target.exp(argument))
}

/// Collapse libdevice's accurate `expf(u) = ex2(u * H + u * L - n) * 2^n` to `exp(u)` once the
/// clamped integer exponent `n` cancels and every remaining coefficient carries the `(H + L)`
/// split of `log2(e)`.
pub(super) fn accurate_exp(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let ExprNode::Mul(left, right) = *matcher.node(expr_id) else {
        return None;
    };
    let left_exponent = power_of_two_exponent(matcher, matcher.exp_arg(left)?)?;
    let right_exponent = power_of_two_exponent(matcher, matcher.exp_arg(right)?)?;
    let (combined_terms, constant_offset) =
        matcher.sum_linear_terms(&[left_exponent, right_exponent])?;
    if constant_offset != 0 {
        return None;
    }

    let split_log2e = f32_log2_e_rational() + dyadic_float(LOG2E_LOW_SPLIT);
    let mut recovered_terms = Vec::new();
    for (term_id, coeff) in combined_terms {
        if coeff == 0 {
            continue;
        }
        if coeff.denom().significant_bits() < MIN_SPLIT_DENOMINATOR_BITS {
            return None;
        }
        let recovered_scale = coeff / &split_log2e;
        if recovered_scale.denom().significant_bits() > MAX_RECOVERED_DENOMINATOR_BITS {
            return None;
        }
        recovered_terms.push((term_id, recovered_scale));
    }
    if recovered_terms.is_empty() {
        return None;
    }

    let target = arena.to_mut();
    let mut sum_expr: Option<ExprId> = None;
    for (term_id, scale) in recovered_terms {
        let scaled_term = if scale == -1 {
            target.neg(term_id)
        } else {
            scaled_node(target, &scale, term_id)
        };
        sum_expr = Some(match sum_expr {
            Some(accumulated) => target.add(accumulated, scaled_term),
            None => scaled_term,
        });
    }
    Some(target.exp(sum_expr.expect("recovered_terms is non-empty")))
}

/// Collapse OCML's `expm1f` (`x < -17 ? -1 : 2^n * (t + t^2 * P(t)) + (2^n - 1)`, doubled when
/// `n == 128`) to `exp(x) - 1`.
pub(super) fn ocml_expm1(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let split = matcher.split(expr_id)?;
    if split.threshold != EXPM1_SATURATES_BELOW || !matcher.is(split.below, -1) {
        return None;
    }
    let input = split.operand;
    let unscaled_body = strip_overflow_doubling(matcher, split.above);
    let (power_node, series_node) = matcher.match_add(unscaled_body, |product_id, offset_id| {
        let (power_node, series_node) = matcher.match_mul(product_id, |exp_id, poly_id| {
            matcher.exp_arg(exp_id).map(|_| (exp_id, poly_id))
        })?;
        (matcher.offset(offset_id, power_node)? == -1).then_some((power_node, series_node))
    })?;

    let rounded_exponent = match_clamped_exp2_exponent(matcher, power_node)?;
    let ExprNode::RoundEven(scaled_input) = *matcher.node(rounded_exponent) else {
        return None;
    };
    let (scale, matched_input) = matcher.scaled(scaled_input);
    if !(scale == f32_log2_e_rational() && matcher.same(matched_input, input)) {
        return None;
    }

    let expected_linear = vec![
        Rational::from(1),
        dyadic_float(LN2_LOW) - dyadic_float(LN2_HIGH),
    ];
    let reduced_arg = matcher.match_add(series_node, |_, candidate_arg| {
        let (coefficients, constant) = matcher.linear(candidate_arg, &[input, rounded_exponent])?;
        (coefficients == expected_linear && constant == 0).then_some(candidate_arg)
    })?;
    if matcher.polynomial(series_node, reduced_arg, None) != Some(expected_expm1_series()) {
        return None;
    }

    let target = arena.to_mut();
    let exp_input = target.exp(input);
    let one = target.int(1);
    Some(target.sub(exp_input, one))
}

const DENORMAL_EXP_TOLERANCE: f64 = 1e-6;

// `LOG2E_LOW_SPLIT` carries a 2^-44 denominator, distinguishing split `expf` coefficients from
// plain `ex2` products (`coeff = 1`), while dividing out `H + L` leaves user constants within 64
// denominator bits (rejecting single-word `H`-only `exp2` scaling, which divides to ~70+ bits).
const MIN_SPLIT_DENOMINATOR_BITS: u32 = 40;
const MAX_RECOVERED_DENOMINATOR_BITS: u32 = 64;
const LOG2E_LOW_SPLIT: (i64, u32) = (338819, 44);

const EXPM1_POLYNOMIAL: [(i64, u32); 6] = [
    (13710257, 36),
    (46743, 25),
    (8947705, 30),
    (11184769, 28),
    (11184811, 26),
    (1, 1),
];
const LN2_HIGH: (i64, u32) = (1453635, 21);
const LN2_LOW: (i64, u32) = (1072225, 49);
const EXPM1_SATURATES_BELOW: i64 = -17;
const EXPM1_CLAMPED_EXPONENT: i64 = 128;

#[derive(Clone, Copy)]
enum SelectSide {
    TrueBranch,
    FalseBranch,
}

impl SelectSide {
    fn pick(self, true_branch: ExprId, false_branch: ExprId) -> (ExprId, ExprId) {
        match self {
            SelectSide::TrueBranch => (true_branch, false_branch),
            SelectSide::FalseBranch => (false_branch, true_branch),
        }
    }
}

fn match_guarded_exp(
    matcher: Matcher,
    condition: ExprId,
    true_branch: ExprId,
    false_branch: ExprId,
    rescaled_side: SelectSide,
) -> Option<(ExprId, Rational)> {
    let (rescaled_branch, plain_branch) = rescaled_side.pick(true_branch, false_branch);

    let (rescale_factor, rescaled_exp) = matcher.scaled(rescaled_branch);
    let exp_arg = matcher.exp_arg(rescaled_exp)?;
    if !matcher.same(exp_arg, matcher.exp_arg(plain_branch)?) {
        return None;
    }

    let (outer_scale, inner_node) = peel_signed_scale(matcher, exp_arg);
    let ExprNode::Select(inner_cond, inner_true, inner_false) = *matcher.node(inner_node) else {
        return None;
    };
    if !matcher.same(inner_cond, condition) {
        return None;
    }

    let (shifted_branch, unshifted_branch) = rescaled_side.pick(inner_true, inner_false);
    let (shifted_scale, shifted_base, shifted_offset) = peel_affine(matcher, shifted_branch);
    let (unshifted_scale, unshifted_base, unshifted_offset) =
        peel_affine(matcher, unshifted_branch);

    if !(matcher.same(shifted_base, unshifted_base)
        && shifted_scale == unshifted_scale
        && shifted_offset != 0
        && unshifted_offset == 0)
    {
        return None;
    }

    let exponent_shift = outer_scale.clone() * shifted_offset;
    let factor_f64 = rescale_factor.to_f64();
    let undoes_shift = factor_f64 > 0.0
        && (factor_f64.ln() + exponent_shift.to_f64()).abs() <= DENORMAL_EXP_TOLERANCE;
    undoes_shift.then(|| (unshifted_base, outer_scale * unshifted_scale))
}

fn peel_signed_scale(matcher: Matcher, mut expr_id: ExprId) -> (Rational, ExprId) {
    let mut total_scale = Rational::from(1);
    loop {
        let (factor, inner_id) = matcher.scaled(expr_id);
        total_scale *= factor;
        match *matcher.node(inner_id) {
            ExprNode::Neg(negated_id) => {
                total_scale = -total_scale;
                expr_id = negated_id;
            }
            _ => return (total_scale, inner_id),
        }
    }
}

fn peel_affine(matcher: Matcher, mut expr_id: ExprId) -> (Rational, ExprId, Rational) {
    let mut sign = 1i32;
    let mut offset = Rational::new();
    loop {
        let step = match *matcher.node(expr_id) {
            ExprNode::Add(..) => matcher.match_add(expr_id, |const_id, rest| {
                Some((matcher.constant(const_id)?, 1, rest))
            }),
            ExprNode::Sub(left, right) => matcher
                .constant(right)
                .map(|constant| (-constant, 1, left))
                .or_else(|| matcher.constant(left).map(|constant| (constant, -1, right))),
            _ => None,
        };
        let Some((delta, factor_sign, next_id)) = step else {
            break;
        };
        offset += sign * delta;
        sign *= factor_sign;
        expr_id = next_id;
    }
    let (scale, base_id) = peel_signed_scale(matcher, expr_id);
    (scale * sign, base_id, offset)
}

fn power_of_two_exponent(matcher: Matcher, argument: ExprId) -> Option<ExprId> {
    let ex2_scale = f32_recip_log2_e_rational();
    matcher.match_mul(argument, |exponent, scale_id| {
        let is_base2_scale = matcher
            .constant(scale_id)
            .is_some_and(|constant| constant == ex2_scale)
            || matcher.is_ln2(scale_id);
        is_base2_scale.then_some(exponent)
    })
}

fn strip_overflow_doubling(matcher: Matcher, expr_id: ExprId) -> ExprId {
    let ExprNode::Select(condition, doubled_branch, base_branch) = *matcher.node(expr_id) else {
        return expr_id;
    };
    let is_clamp_check = matches!(
        *matcher.node(condition),
        ExprNode::Eq(left, right)
            if matcher.is(left, EXPM1_CLAMPED_EXPONENT)
                || matcher.is(right, EXPM1_CLAMPED_EXPONENT)
    );
    let (scale, unscaled) = matcher.scaled(doubled_branch);
    if is_clamp_check && scale == 2 && matcher.same(unscaled, base_branch) {
        base_branch
    } else {
        expr_id
    }
}

fn match_clamped_exp2_exponent(matcher: Matcher, power_node: ExprId) -> Option<ExprId> {
    let (scale, exponent_node) = matcher.scaled(matcher.exp_arg(power_node)?);
    if scale != f32_recip_log2_e_rational() {
        return None;
    }
    let ExprNode::Select(condition, clamped_branch, raw_exponent) = *matcher.node(exponent_node)
    else {
        return Some(exponent_node);
    };
    let ExprNode::Eq(left, right) = *matcher.node(condition) else {
        return None;
    };
    let compared = either(left, right, |operand, bound| {
        matcher.is(bound, EXPM1_CLAMPED_EXPONENT).then_some(operand)
    })?;
    (matcher.is(clamped_branch, EXPM1_CLAMPED_EXPONENT - 1) && matcher.same(compared, raw_exponent))
        .then_some(raw_exponent)
}

fn expected_expm1_series() -> Vec<Rational> {
    let mut series = vec![Rational::new(), Rational::from(1)];
    series.extend(dyadic_floats(&EXPM1_POLYNOMIAL).into_iter().rev());
    series
}
