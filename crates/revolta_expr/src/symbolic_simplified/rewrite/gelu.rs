//! PyTorch's tanh-approximate GELU (`0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`)
//! across PyTorch, CUTLASS `GELU_taylor`, and CK `FastGelu` sigmoid arrangements.

use std::borrow::Cow;

use rug::Rational;

use super::patterns::{Matcher, within_relative_tolerance};
use crate::{ExprArena, ExprId, ExprNode};

pub(super) fn torch_gelu(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let (input, exponent, sign) =
        match_tanh_gelu(matcher, expr_id).or_else(|| match_sigmoid_gelu(matcher, expr_id))?;
    let (outer_scale, cubic_expr) = matcher.scaled(exponent);
    let (cubic_scale, cubic_coeff) = match_cubic(matcher, cubic_expr, input)?;
    let half_scale = (outer_scale * cubic_scale * sign) / 2u32;

    let matches_constants =
        within_relative_tolerance(&half_scale, SQRT_2_OVER_PI, GELU_CONSTANT_TOLERANCE)
            && within_relative_tolerance(&cubic_coeff, CUBIC_COEFFICIENT, GELU_CONSTANT_TOLERANCE);
    matches_constants.then(|| arena.to_mut().gelu(input))
}

const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const CUBIC_COEFFICIENT: f64 = 0.044_715;
// Accommodates FP32 rounding and hand-folded products (CK folds `0.797885 * 0.044715` to
// `0.035677`, 1.2e-5 off).
const GELU_CONSTANT_TOLERANCE: f64 = 2e-5;

/// Match `(x * 0.5) * (tanh(w) + 1)`, `(x * 0.5) * tanh(w) + (x * 0.5)`, or
/// `0.5 * (x * tanh(w) + x)`, returning `(x, 2w, 1)`.
fn match_tanh_gelu(matcher: Matcher, expr_id: ExprId) -> Option<(ExprId, ExprId, i32)> {
    let (input, exponent) = if let Some(found) = matcher.match_mul(expr_id, |first, second| {
        if let Some(exponent) = matcher.match_add(second, |tanh_node, unit_id| {
            match_expanded_tanh(matcher, tanh_node).filter(|_| matcher.is(unit_id, 1))
        }) {
            return Some((match_halved(matcher, first)?, exponent));
        }
        matcher
            .is(first, (1, 2))
            .then(|| match_factored_tanh_sum(matcher, second))
            .flatten()
    }) {
        found
    } else {
        matcher.match_add(expr_id, |product_id, addend_id| {
            matcher.match_mul(product_id, |half_input, tanh_node| {
                let exponent = match_expanded_tanh(matcher, tanh_node)?;
                let input = match_halved(matcher, half_input)?;
                matcher
                    .same(half_input, addend_id)
                    .then_some((input, exponent))
            })
        })?
    };
    Some((input, exponent, 1))
}

/// Match `x / (1 + e^u)` or `x * (1 / (1 + e^u))`, which equals `0.5 * x * (1 + tanh(w))` for
/// `u = -2w`, returning `(x, u, -1)`.
fn match_sigmoid_gelu(matcher: Matcher, expr_id: ExprId) -> Option<(ExprId, ExprId, i32)> {
    let (input, denominator) = match *matcher.node(expr_id) {
        ExprNode::Div(input, denominator) => (input, denominator),
        ExprNode::Mul(..) => matcher.match_mul(expr_id, |input, reciprocal| {
            match *matcher.node(reciprocal) {
                ExprNode::Div(one, denominator) if matcher.is(one, 1) => Some((input, denominator)),
                _ => None,
            }
        })?,
        _ => return None,
    };
    let exponent = matcher.match_add(denominator, |unit_id, exp_id| {
        matcher
            .is(unit_id, 1)
            .then(|| matcher.exp_arg(exp_id))
            .flatten()
    })?;
    Some((input, exponent, -1))
}

fn match_factored_tanh_sum(matcher: Matcher, expr_id: ExprId) -> Option<(ExprId, ExprId)> {
    matcher.match_add(expr_id, |product_id, input| {
        matcher.match_mul(product_id, |matched_input, tanh_node| {
            let exponent = match_expanded_tanh(matcher, tanh_node)?;
            matcher
                .same(matched_input, input)
                .then_some((input, exponent))
        })
    })
}

/// Match `(e^{2w} - 1) / (e^{2w} + 1)` and return the exponent `2w`.
fn match_expanded_tanh(matcher: Matcher, expr_id: ExprId) -> Option<ExprId> {
    let ExprNode::Div(numerator, denominator) = *matcher.node(expr_id) else {
        return None;
    };
    let ExprNode::Sub(exp_node, one) = *matcher.node(numerator) else {
        return None;
    };
    if !matcher.is(one, 1) {
        return None;
    }
    let exponent = matcher.exp_arg(exp_node)?;
    matcher.match_add(denominator, |term, unit| {
        (matcher.same(term, exp_node) && matcher.is(unit, 1)).then_some(exponent)
    })
}

fn match_halved(matcher: Matcher, expr_id: ExprId) -> Option<ExprId> {
    matcher.match_mul(expr_id, |operand, half| {
        matcher.is(half, (1, 2)).then_some(operand)
    })
}

/// Match `scale * (variable + cubic_coeff * variable^3)` in unfactored or factored
/// `variable * (scale + scale * cubic_coeff * variable^2)` form, returning `(scale, cubic_coeff)`.
fn match_cubic(
    matcher: Matcher,
    expr_id: ExprId,
    variable: ExprId,
) -> Option<(Rational, Rational)> {
    if let Some(cube) = matcher.match_add(expr_id, |linear, cube_term| {
        matcher
            .monomial(cube_term, variable)
            .filter(|_| matcher.same(linear, variable))
    }) {
        return (cube.degree == 3).then(|| (Rational::from(1), cube.coefficient));
    }

    let quadratic = matcher.match_mul(expr_id, |linear, poly| {
        matcher.same(linear, variable).then_some(poly)
    })?;
    let (scale, square) = matcher.match_add(quadratic, |const_id, square_term| {
        Some((
            matcher.constant(const_id)?,
            matcher.monomial(square_term, variable)?,
        ))
    })?;
    (square.degree == 2 && scale != 0).then(|| (scale.clone(), square.coefficient / scale))
}
