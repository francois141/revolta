//! Error-function (`erf`) rewrites: CUDA libdevice's `erff`, ROCm OCML's `erff`, and Abramowitz
//! and Stegun's rational-exponential approximation 7.1.26.

use std::borrow::Cow;

use rug::Rational;

use super::patterns::{Assume, Matcher, dyadic_float, dyadic_floats, within_relative_tolerance};
use crate::concrete_real_arithmetic::f32_recip_log2_e_rational;
use crate::{ExprArena, ExprId, ExprNode, Real};

/// Collapse libdevice's split-domain `erff` (`|z| < 1.003 ? r : copysign(1 - 2^r, z)`) to
/// `erf(z)`.
pub(super) fn libdevice_erf(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let ExprNode::Select(condition, poly_branch, signed_branch) = *matcher.node(expr_id) else {
        return None;
    };
    let ExprNode::Lt(magnitude, bound_id) = *matcher.node(condition) else {
        return None;
    };
    let input = matcher.abs(magnitude)?;
    if matcher.constant(bound_id)? != dyadic_float(LIBDEVICE_SPLIT) {
        return None;
    }

    let ExprNode::Sub(one, power_node) = *matcher.node(matcher.signed_by(signed_branch, input)?)
    else {
        return None;
    };
    let (scale, matched_poly) = matcher.scaled(matcher.exp_arg(power_node)?);
    if !(matcher.is(one, 1)
        && scale == f32_recip_log2_e_rational()
        && matcher.same(matched_poly, poly_branch))
    {
        return None;
    }

    let (horner_poly, outer_factor) = matcher.match_add(poly_branch, |product_id, factor_id| {
        matcher.match_mul(product_id, |poly_id, same_factor| {
            matcher
                .same(same_factor, factor_id)
                .then_some((poly_id, factor_id))
        })
    })?;
    let ExprNode::Select(is_above, upper_factor, lower_factor) = *matcher.node(outer_factor) else {
        return None;
    };
    let ExprNode::Ge(checked_mag, checked_bound) = *matcher.node(is_above) else {
        return None;
    };
    if !(matcher.same(checked_mag, magnitude)
        && matcher.constant(checked_bound)? == dyadic_float(LIBDEVICE_SPLIT))
    {
        return None;
    }
    let ExprNode::Select(_, upper_var, lower_var) = *matcher.node(matcher.negated(upper_factor)?)
    else {
        return None;
    };

    let matches_branch = |holds: bool, variable: ExprId, expected: &[(i64, u32)]| {
        let assumption = Some(Assume {
            condition: is_above,
            holds,
        });
        matcher.horner(horner_poly, variable, assumption) == Some(dyadic_floats(expected))
    };
    let matches_libdevice = matcher.same(upper_var, magnitude)
        && matcher.is_square_of(lower_var, input)
        && matcher.same(lower_factor, input)
        && matches_branch(true, upper_var, &LIBDEVICE_UPPER)
        && matches_branch(false, lower_var, &LIBDEVICE_LOWER);
    matches_libdevice.then(|| build_erf(arena.to_mut(), input))
}

/// Collapse OCML's split-domain `erff` (`copysign(|z| < 1 ? |z| + |z| * P(z^2) :
/// 1 - e^{-(|z| + |z| * Q(|z|))}, z)`) to `erf(z)`.
pub(super) fn ocml_erf(arena: &mut Cow<'_, ExprArena>, expr_id: ExprId) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let (input, magnitude_expr) = matcher.copysign(expr_id)?;
    let split = matcher.split(magnitude_expr)?;
    if !(split.threshold == 1 && matcher.is_abs_of(split.operand, input)) {
        return None;
    }

    let ExprNode::Sub(one, power_node) = *matcher.node(split.above) else {
        return None;
    };
    let exponent = matcher.exp_arg(power_node)?;
    let abs_input = split.operand;
    let lower_series = erf_odd_series(&OCML_LOWER, true);
    let upper_series: Vec<Rational> = erf_odd_series(&OCML_UPPER, false)
        .into_iter()
        .map(|coeff| -coeff)
        .collect();
    let matches_ocml = matcher.is(one, 1)
        && matcher.polynomial(exponent, abs_input, None) == Some(upper_series)
        && matcher.polynomial(split.below, abs_input, Some(input)) == Some(lower_series);
    matches_ocml.then(|| build_erf(arena.to_mut(), input))
}

/// Collapse Abramowitz and Stegun's 7.1.26 approximation (`z >= 0 ? m : -m` with
/// `m = 1 - e^{-|z|^2} * t * P(t)` and `t = 1 / (1 + p * |z|)`) to `erf(z)`.
pub(super) fn abramowitz_stegun_erf(
    arena: &mut Cow<'_, ExprArena>,
    expr_id: ExprId,
) -> Option<ExprId> {
    let matcher = Matcher::new(arena);
    let ExprNode::Select(condition, positive_branch, negative_branch) = *matcher.node(expr_id)
    else {
        return None;
    };
    let ExprNode::Ge(input, zero) = *matcher.node(condition) else {
        return None;
    };
    if !(matcher.is(zero, 0)
        && matcher
            .negated(negative_branch)
            .is_some_and(|negated_id| matcher.same(negated_id, positive_branch)))
    {
        return None;
    }

    let (gaussian_node, poly_node) =
        matcher.match_add(positive_branch, |product_id, unit_id| {
            matcher.is(unit_id, 1).then(|| {
                matcher.match_mul(product_id, |neg_exp, poly_id| {
                    Some((matcher.negated(neg_exp)?, poly_id))
                })
            })?
        })?;

    let exponent = matcher.exp_arg(gaussian_node)?;
    let abs_input = matcher.match_mul(exponent, |mag_id, neg_mag_id| {
        let unwrapped = matcher.negated(neg_mag_id)?;
        (matcher.same(unwrapped, mag_id) && matcher.is_abs_of(mag_id, input)).then_some(mag_id)
    })?;

    let coefficients = matcher.match_mul(poly_node, |reciprocal_arg, _| {
        matches_affine_reciprocal(matcher, reciprocal_arg, abs_input)
            .then(|| matcher.horner(poly_node, reciprocal_arg, None))
            .flatten()
    })?;

    let expected = AS_COEFFICIENTS.iter().copied().map(Some).chain([None]);
    let matches_coefficients = coefficients.len() == AS_COEFFICIENTS.len() + 1
        && coefficients
            .iter()
            .zip(expected)
            .all(|(actual, target)| match target {
                Some(target_f64) => {
                    within_relative_tolerance(actual, target_f64, F32_ROUNDING_TOLERANCE)
                }
                None => *actual == 0,
            });
    matches_coefficients.then(|| build_erf(arena.to_mut(), input))
}

const LIBDEVICE_UPPER: [(i64, u32); 7] = [
    (2257551, 37),
    (-16081081, 35),
    (11305995, 31),
    (-4604081, 27),
    (5143683, 25),
    (7686591, 23),
    (5270561, 23),
];
const LIBDEVICE_LOWER: [(i64, u32); 7] = [
    (5829813, 36),
    (-440937, 29),
    (5597941, 30),
    (-14425063, 29),
    (15145135, 27),
    (-3155179, 23),
    (8615379, 26),
];
const LIBDEVICE_SPLIT: (i64, u32) = (4206719, 22);

const OCML_LOWER: [(i64, u32); 6] = [
    (-9651681, 34),
    (2638085, 29),
    (-1792311, 26),
    (7569887, 26),
    (-788787, 21),
    (538461, 22),
];
const OCML_UPPER: [(i64, u32); 7] = [
    (9345195, 39),
    (-1626409, 32),
    (16569193, 32),
    (-6491225, 28),
    (3579193, 25),
    (10652413, 24),
    (1079525, 23),
];

const AS_DENOMINATOR_RATE: f64 = 0.327_591_1;
const AS_COEFFICIENTS: [f64; 5] = [
    1.061_405_429,
    -1.453_152_027,
    1.421_413_741,
    -0.284_496_736,
    0.254_829_592,
];
const F32_ROUNDING_TOLERANCE: f64 = 1e-7;

/// Build `erf(argument)`, normalizing an FP32-rounded `1 / sqrt(2)` multiplier (from exact GELU's
/// `erf(x / sqrt(2))`) to `f64::consts::FRAC_1_SQRT_2` so it matches spec constants.
fn build_erf(arena: &mut ExprArena, argument: ExprId) -> ExprId {
    let matcher = Matcher::new(arena);
    let unscaled_input = matcher.match_mul(argument, |base_id, const_id| {
        let factor = matcher.constant(const_id)?;
        within_relative_tolerance(
            &factor,
            std::f64::consts::FRAC_1_SQRT_2,
            F32_ROUNDING_TOLERANCE,
        )
        .then_some(base_id)
    });
    let normalized_arg = match unscaled_input {
        Some(base_id) => {
            let inv_sqrt2 = Real::from_f64(std::f64::consts::FRAC_1_SQRT_2).expect("finite f64");
            let scale_id = arena.real(inv_sqrt2);
            arena.mul(base_id, scale_id)
        }
        None => argument,
    };
    arena.erf(normalized_arg)
}

fn erf_odd_series(coefficients: &[(i64, u32)], squared_variable: bool) -> Vec<Rational> {
    let degree_step = if squared_variable { 2 } else { 1 };
    let mut series = vec![Rational::new(); 2 + degree_step * (coefficients.len() - 1)];
    series[1] += 1;
    for (index, coeff) in dyadic_floats(coefficients).into_iter().rev().enumerate() {
        series[1 + degree_step * index] += coeff;
    }
    series
}

fn matches_affine_reciprocal(matcher: Matcher, candidate: ExprId, abs_input: ExprId) -> bool {
    let ExprNode::Div(one, denominator) = *matcher.node(candidate) else {
        return false;
    };
    matcher.is(one, 1)
        && matcher
            .match_add(denominator, |product_id, unit_id| {
                let rate = matcher.match_mul(product_id, |matched_abs, const_id| {
                    matcher
                        .same(matched_abs, abs_input)
                        .then(|| matcher.constant(const_id))
                        .flatten()
                })?;
                let rate_matches =
                    within_relative_tolerance(&rate, AS_DENOMINATOR_RATE, F32_ROUNDING_TOLERANCE);
                (matcher.is(unit_id, 1) && rate_matches).then_some(())
            })
            .is_some()
}
