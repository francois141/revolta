//! Piecewise activation rewrites from select chains into canonical `min`/`max` expressions:
//! Hardtanh (and Hardsigmoid/Hardswish clamps), LeakyReLU, Softshrink, and the ELU/CELU/SELU
//! family.

use std::borrow::Cow;

use revolta_common::commutative::either;
use rug::Rational;

use super::patterns::{Matcher, constant_node, scaled_node};
use crate::{ExprArena, ExprId, ExprNode};

/// Collapse a clamp select `y < high ? y : high` around `y = max(x, low)` (either a `Max` node or
/// a select `x > low ? x : low`) into `min(max(x, low), high)`.
pub(super) fn hardtanh(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let upper_split = matcher.split(expr_id)?;
    let high_bound = matcher.constant(upper_split.above)?;
    if !(matcher.same(upper_split.below, upper_split.operand)
        && high_bound == upper_split.threshold)
    {
        return None;
    }
    let (input, low_bound) = match_lower_bound(matcher, upper_split.operand)?;

    let target = arena.to_mut();
    let low_id = constant_node(target, &low_bound);
    let high_id = constant_node(target, &high_bound);
    let floored = target.max(input, low_id);
    Some(target.min(floored, high_id))
}

/// Collapse `x > 0 ? x : slope * x` or `x * (x > 0 ? 1 : slope)` into
/// `max(x, 0) + slope * min(x, 0)`.
pub(super) fn leaky_relu(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let (input, negative_slope) = match_leaky_select(matcher, expr_id)
        .or_else(|| match_leaky_multiplier(matcher, expr_id))?;

    let target = arena.to_mut();
    let zero = target.int(0);
    let positive_part = target.max(input, zero);
    let negative_clamped = target.min(input, zero);
    let negative_part = scaled_node(target, &negative_slope, negative_clamped);
    Some(target.add(positive_part, negative_part))
}

/// Collapse Softshrink's two-threshold select chain (`x - lambda` above `lambda`, `x + lambda`
/// below `-lambda`, `0` between) into `max(x - lambda, 0) + min(x + lambda, 0)`.
pub(super) fn softshrink(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let outer_split = matcher.split(expr_id)?;

    let (upper_split, lower_split, middle_branch) = match matcher.split(outer_split.below) {
        Some(inner_split) => {
            let middle = inner_split.above;
            (outer_split, inner_split, middle)
        }
        None => {
            let inner_split = matcher.split(outer_split.above)?;
            let middle = inner_split.below;
            (inner_split, outer_split, middle)
        }
    };

    let input = upper_split.operand;
    let threshold = upper_split.threshold;
    let neg_threshold = Rational::from(-&threshold);

    if !(matcher.same(lower_split.operand, input)
        && threshold >= 0
        && lower_split.threshold == neg_threshold
        && matcher.offset(upper_split.above, input)? == neg_threshold
        && matcher.offset(lower_split.below, input)? == threshold
        && matcher.is(middle_branch, 0))
    {
        return None;
    }

    let target = arena.to_mut();
    let threshold_id = constant_node(target, &threshold);
    let zero = target.int(0);
    let shifted_down = target.sub(input, threshold_id);
    let upper_part = target.max(shifted_down, zero);
    let shifted_up = target.add(input, threshold_id);
    let lower_part = target.min(shifted_up, zero);
    Some(target.add(upper_part, lower_part))
}

/// Collapse ELU/CELU/SELU's `x > 0 ? scale * x : coeff * (exp(input_scale * x) - 1)` select into
/// `scale * max(x, 0) + coeff * (exp(input_scale * min(x, 0)) - 1)`.
pub(super) fn elu(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let split = matcher.split(expr_id)?;
    if split.threshold != 0 {
        return None;
    }

    let above_monomial = matcher.monomial(split.above, split.operand)?;
    let (negative_coeff, exp_arg) = match_scaled_expm1(matcher, split.below)?;
    let input_monomial = matcher.monomial(exp_arg, split.operand)?;
    if !(above_monomial.degree == 1 && input_monomial.degree == 1) {
        return None;
    }

    let target = arena.to_mut();
    let zero = target.int(0);
    let clamped_pos = target.max(split.operand, zero);
    let positive_part = scaled_node(target, &above_monomial.coefficient, clamped_pos);

    let clamped_neg = target.min(split.operand, zero);
    let scaled_neg_arg = scaled_node(target, &input_monomial.coefficient, clamped_neg);
    let exp_node = target.exp(scaled_neg_arg);
    let one = target.int(1);
    let expm1_node = target.sub(exp_node, one);
    let negative_part = scaled_node(target, &negative_coeff, expm1_node);

    Some(target.add(positive_part, negative_part))
}

/// Match `max(operand, bound)` or `operand > bound ? operand : bound`.
fn match_lower_bound(matcher: Matcher, expr_id: ExprId) -> Option<(ExprId, Rational)> {
    if let ExprNode::Max(left, right) = *matcher.node(expr_id) {
        return either(left, right, |operand, bound_id| {
            Some((operand, matcher.constant(bound_id)?))
        });
    }
    let split = matcher.split(expr_id)?;
    let below = matcher.constant(split.below)?;
    (matcher.same(split.above, split.operand) && below == split.threshold)
        .then_some((split.operand, below))
}

fn match_leaky_select(matcher: Matcher, expr_id: ExprId) -> Option<(ExprId, Rational)> {
    let split = matcher.split(expr_id)?;
    if split.threshold != 0 || !matcher.same(split.above, split.operand) {
        return None;
    }
    let below_monomial = matcher.monomial(split.below, split.operand)?;
    (below_monomial.degree == 1).then_some((split.operand, below_monomial.coefficient))
}

fn match_leaky_multiplier(matcher: Matcher, expr_id: ExprId) -> Option<(ExprId, Rational)> {
    matcher.match_mul(expr_id, |input, multiplier| {
        let split = matcher.split(multiplier)?;
        let slope = matcher.constant(split.below)?;
        (split.threshold == 0 && matcher.is(split.above, 1) && matcher.same(split.operand, input))
            .then_some((input, slope))
    })
}

/// Match `coeff * (exp(arg) - 1)` or the FMA-distributed `coeff * exp(arg) - coeff`.
fn match_scaled_expm1(matcher: Matcher, expr_id: ExprId) -> Option<(Rational, ExprId)> {
    let (coeff, inner_id) = matcher.scaled(expr_id);
    if let Some(argument) = matcher
        .minus_one(inner_id)
        .and_then(|exp_id| matcher.exp_arg(exp_id))
    {
        return Some((coeff, argument));
    }

    let scaled_exp = |term_id| {
        let (factor, base_id) = matcher.scaled(term_id);
        Some((factor, matcher.exp_arg(base_id)?))
    };
    if let Some(found) = matcher.match_add(expr_id, |term_id, offset_id| {
        let (factor, argument) = scaled_exp(term_id)?;
        matcher
            .is(offset_id, -factor.clone())
            .then_some((factor, argument))
    }) {
        return Some(found);
    }
    match *matcher.node(expr_id) {
        ExprNode::Sub(term_id, offset_id) => {
            let (factor, argument) = scaled_exp(term_id)?;
            matcher
                .is(offset_id, factor.clone())
                .then_some((factor, argument))
        }
        _ => None,
    }
}
