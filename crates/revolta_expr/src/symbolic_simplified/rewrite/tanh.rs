//! Hyperbolic-tangent rewrites: CUDA libdevice's and ROCm OCML's polynomial-plus-exponential
//! `tanhf` approximations, rewritten into [`ExprArena::tanh`].

use std::borrow::Cow;

use rug::Rational;

use super::patterns::{Matcher, dyadic_float, dyadic_floats};
use crate::{ExprArena, ExprId, ExprNode};

/// Collapse libdevice's `tanhf` (`|x| < 0.6 ? x + x^3 * P(x^2) : copysign(|x| >= 9.01 ? 1 :
/// 1 - 2 / (e^{2|x|} + 1), x)`) to `(e^{2x} - 1) / (e^{2x} + 1)`.
pub(super) fn libdevice_tanh(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let ExprNode::Select(condition, small_branch, large_branch) = *matcher.node(expr_id) else {
        return None;
    };
    let ExprNode::Lt(magnitude, bound_id) = *matcher.node(condition) else {
        return None;
    };
    let input = matcher.abs(magnitude)?;
    let matches_libdevice = matcher.constant(bound_id)? == dyadic_float(LIBDEVICE_SMALL_BELOW)
        && matches_libdevice_odd_poly(matcher, small_branch, input)
        && matches_saturated_tail(matcher, matcher.signed_by(large_branch, input)?, input);
    matches_libdevice.then(|| arena.to_mut().tanh(input))
}

/// Collapse OCML's `tanhf` (`copysign(|x| < 0.625 ? |x| + |x|^3 * P(x^2) :
/// 1 - 2 / (e^{2|x|} + 1), x)`) to `(e^{2x} - 1) / (e^{2x} + 1)`.
pub(super) fn ocml_tanh(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let (input, magnitude_expr) = matcher.copysign(expr_id)?;
    let split = matcher.split(magnitude_expr)?;
    let matches_ocml = matcher.is_abs_of(split.operand, input)
        && split.threshold == dyadic_float(OCML_SMALL_BELOW)
        && matches_complement_ratio(matcher, split.above, input)
        && matcher.polynomial(split.below, split.operand, Some(input)) == Some(ocml_odd_series());
    matches_ocml.then(|| arena.to_mut().tanh(input))
}

const LIBDEVICE_SMALL_POLY: [(i64, u32); 4] = [
    (4225089, 28),
    (-7020119, 27),
    (8935745, 26),
    (-11184621, 25),
];
const LIBDEVICE_SMALL_BELOW: (i64, u32) = (5033165, 23);
const LIBDEVICE_SATURATES_FROM: (i64, u32) = (2362157, 18);

const OCML_SMALL_POLY: [(i64, u32); 5] = [
    (-12240701, 31),
    (11077833, 29),
    (-7212583, 27),
    (4473281, 25),
    (-11184793, 25),
];
const OCML_SMALL_BELOW: (i64, u32) = (5, 3);

fn matches_libdevice_odd_poly(matcher: Matcher, expr_id: ExprId, input: ExprId) -> bool {
    matcher
        .match_add(expr_id, |cubic_product, linear_term| {
            let scaled_poly = matcher.match_mul(cubic_product, |poly_term, matched_input| {
                matcher.same(matched_input, input).then_some(poly_term)
            })?;
            let square_node = matcher.match_mul(scaled_poly, |square_candidate, _| {
                matcher
                    .is_square_of(square_candidate, input)
                    .then_some(square_candidate)
            })?;
            let coefficients = matcher.horner(scaled_poly, square_node, None)?;
            let mut expected = dyadic_floats(&LIBDEVICE_SMALL_POLY);
            expected.push(Rational::new());
            (matcher.same(linear_term, input) && coefficients == expected).then_some(())
        })
        .is_some()
}

fn matches_saturated_tail(matcher: Matcher, expr_id: ExprId, input: ExprId) -> bool {
    let ExprNode::Select(condition, unit_branch, ratio_branch) = *matcher.node(expr_id) else {
        return false;
    };
    let ExprNode::Ge(magnitude, bound_id) = *matcher.node(condition) else {
        return false;
    };
    matcher.is_abs_of(magnitude, input)
        && matcher.constant(bound_id) == Some(dyadic_float(LIBDEVICE_SATURATES_FROM))
        && matcher.is(unit_branch, 1)
        && matches_complement_ratio(matcher, ratio_branch, input)
}

/// Match `1 - 2 / (e^{2|input|} + 1)` written as `(1 / (e^{2|input|} + 1)) * -2 + 1`.
fn matches_complement_ratio(matcher: Matcher, expr_id: ExprId, input: ExprId) -> bool {
    matcher
        .match_add(expr_id, |scaled_reciprocal, unit_term| {
            let reciprocal = matcher.match_mul(scaled_reciprocal, |quotient, factor_id| {
                matcher.is(factor_id, -2).then_some(quotient)
            })?;
            let ExprNode::Div(numerator, denominator) = *matcher.node(reciprocal) else {
                return None;
            };
            let exponent = matcher.match_add(denominator, |exp_node, den_unit| {
                matcher
                    .is(den_unit, 1)
                    .then(|| matcher.exp_arg(exp_node))
                    .flatten()
            })?;
            let (scale, base_mag) = matcher.scaled(exponent);
            (matcher.is(unit_term, 1)
                && matcher.is(numerator, 1)
                && scale == 2
                && matcher.is_abs_of(base_mag, input))
            .then_some(())
        })
        .is_some()
}

fn ocml_odd_series() -> Vec<Rational> {
    let mut series = vec![Rational::new(), Rational::from(1)];
    for coeff in dyadic_floats(&OCML_SMALL_POLY).into_iter().rev() {
        series.extend([Rational::new(), coeff]);
    }
    series
}
