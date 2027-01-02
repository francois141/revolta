//! A float's binary exponent as an integer, and scaling by a power of two: `frexp` and `ldexp`
//! (AMD's instructions, libdevice's bit tricks), the exponent arithmetic between them, and
//! the two `expf` lowerings LLVM builds from them, its accurate `expf` and its denormal-safe
//! `exp2`. A symbolic exponent is an `Int(Signed, 32)` node, as `frexp_exponent` types it.

use revolta_common::commutative::either;

use crate::symbolic_full::{ExprArena, ExprId, ExprNode, Real, Signedness, Type, Width};

use super::{concrete_word, rational_constant};

const I32: Type = Type::Int(Signedness::Signed, Width(32));

/// The hardware's `(m, e)` with `value = m * 2^e` and `|m|` in [1/2, 1); 0, infinities and
/// NaN give `(value, 0)`. Every f32 is a normal f64, so the f64 exponent field gives `e`.
pub fn frexp(value: f64) -> (f64, i32) {
    if value == 0.0 || !value.is_finite() {
        return (value, 0);
    }
    let exponent = ((value.to_bits() >> 52) & 0x7ff) as i32 - 1022;
    (value / 2f64.powi(exponent), exponent)
}

/// frexp's exponent of a symbolic real `x` of type `ty`, `floor(log2 |x|) + 1`, typed i32. The
/// solver takes its truncation and select as uninterpreted.
pub fn frexp_exponent(arena: &mut ExprArena, ty: Type, x: ExprId) -> ExprId {
    let magnitude = arena.abs(ty, x);
    let log = arena.log2(ty, magnitude);
    let truncated = arena.trunc(ty, log);
    let below = arena.lt(Type::Pred, log, truncated);
    let (one, zero) = (arena.int(1), arena.int(0));
    let correction = arena.select(I32, below, one, zero);
    let floor = arena.sub(I32, truncated, correction);
    arena.add(I32, floor, one)
}

/// `a + b` of exponents, kept exact: see [`difference`].
pub fn sum(arena: &mut ExprArena, a: ExprId, b: ExprId) -> Option<ExprId> {
    let (a, b) = signed_operands(arena, a, b)?;
    Some(arena.add(I32, a, b))
}

/// `a - b` of a symbolic exponent and another, or a concrete word read as a signed integer,
/// kept exact: exponents are within a few hundred of zero, where 32-bit arithmetic does not
/// wrap. `None` unless an operand is a symbolic exponent and the other one is too or is concrete.
pub fn difference(arena: &mut ExprArena, a: ExprId, b: ExprId) -> Option<ExprId> {
    let (a, b) = signed_operands(arena, a, b)?;
    Some(arena.sub(I32, a, b))
}

/// Keep the `i32` exponent type when selecting between a symbolic exponent and a 32-bit constant.
pub fn select(
    arena: &mut ExprArena,
    condition: ExprId,
    then: ExprId,
    otherwise: ExprId,
) -> Option<ExprId> {
    let exponent_and_word =
        |e: ExprId, w: ExprId| is_symbolic_exponent(arena, e) && concrete_word(arena, w).is_some();
    (exponent_and_word(then, otherwise) || exponent_and_word(otherwise, then))
        .then(|| arena.select(I32, condition, then, otherwise))
}

pub fn scale_by_power_of_two(
    arena: &mut ExprArena,
    ty: Type,
    value: ExprId,
    exponent: ExprId,
) -> Option<ExprId> {
    if is_symbolic_exponent(arena, exponent) {
        return Some(
            accurate_exp(arena, ty, value, exponent)
                .unwrap_or_else(|| scale_by_symbolic_exponent(arena, ty, value, exponent)),
        );
    }

    scale_by_concrete_or_selected_exponent(arena, ty, value, exponent)
}

/// A symbolic exponent, as [`frexp_exponent`] types it.
fn is_symbolic_exponent(arena: &ExprArena, value: ExprId) -> bool {
    arena.ty(value) == Some(I32) && concrete_word(arena, value).is_none()
}

fn signed_operands(arena: &mut ExprArena, a: ExprId, b: ExprId) -> Option<(ExprId, ExprId)> {
    if !is_symbolic_exponent(arena, a) && !is_symbolic_exponent(arena, b) {
        return None;
    }
    let mut signed = |value: ExprId| -> Option<ExprId> {
        if is_symbolic_exponent(arena, value) {
            return Some(value);
        }
        let word = concrete_word(arena, value)?;
        Some(arena.int(i64::from(word as i32)))
    };
    Some((signed(a)?, signed(b)?))
}

fn scale_by_concrete_or_selected_exponent(
    arena: &mut ExprArena,
    ty: Type,
    value: ExprId,
    exponent: ExprId,
) -> Option<ExprId> {
    if let Some(word) = concrete_word(arena, exponent) {
        return Some(scale_by_integer_power_of_two(arena, ty, value, word as i32));
    }

    let ExprNode::Select(condition, true_arm, false_arm) = *arena.value_node(exponent) else {
        return None;
    };
    if let Some(exp2) = denormal_exp2_shift(arena, ty, value, condition, [true_arm, false_arm]) {
        return Some(exp2);
    }

    let scaled_true_arm = scale_by_concrete_or_selected_exponent(arena, ty, value, true_arm)?;
    let scaled_false_arm = scale_by_concrete_or_selected_exponent(arena, ty, value, false_arm)?;
    Some(arena.select(ty, condition, scaled_true_arm, scaled_false_arm))
}

/// Every power of two in f64's range is exact, and beyond it an f32 result is 0 or infinite.
fn scale_by_integer_power_of_two(
    arena: &mut ExprArena,
    ty: Type,
    value: ExprId,
    exponent: i32,
) -> ExprId {
    let power = Real::from_f64(2f64.powi(exponent)).expect("a power of two is not a NaN");
    let scale = arena.real(power);
    arena.mul(ty, value, scale)
}

/// Integer terms scale exactly, so only symbolic terms pass through `exp2` (which lowers via
/// f32's `ln 2`).
fn scale_by_symbolic_exponent(
    arena: &mut ExprArena,
    ty: Type,
    value: ExprId,
    exponent: ExprId,
) -> ExprId {
    let (symbolic, constant) = split_exponent(arena, exponent);
    let scaled = scale_by_integer_power_of_two(arena, ty, value, constant as i32);
    match symbolic {
        Some(symbolic) => {
            let scale = arena.exp2(ty, symbolic);
            arena.mul(ty, scaled, scale)
        }
        None => scaled,
    }
}

/// A symbolic exponent as its symbolic terms (`None` if there are none) plus an integer.
fn split_exponent(arena: &mut ExprArena, exponent: ExprId) -> (Option<ExprId>, i64) {
    if let Some(word) = concrete_word(arena, exponent) {
        return (None, i64::from(word as i32));
    }
    if arena.ty(exponent) != Some(I32) {
        return (Some(exponent), 0);
    }
    let combine = |arena: &mut ExprArena,
                   a: (Option<ExprId>, i64),
                   b: (Option<ExprId>, i64),
                   negate_b: bool| {
        let constant = if negate_b { a.1 - b.1 } else { a.1 + b.1 };
        let symbolic = match (a.0, b.0) {
            (a, None) => a,
            (None, Some(b)) if negate_b => Some(arena.neg(I32, b)),
            (None, Some(b)) => Some(b),
            (Some(a), Some(b)) if negate_b => Some(arena.sub(I32, a, b)),
            (Some(a), Some(b)) => Some(arena.add(I32, a, b)),
        };
        (symbolic, constant)
    };
    match *arena.node(exponent) {
        ExprNode::Add(a, b) => {
            let (a, b) = (split_exponent(arena, a), split_exponent(arena, b));
            combine(arena, a, b, false)
        }
        ExprNode::Sub(a, b) => {
            let (a, b) = (split_exponent(arena, a), split_exponent(arena, b));
            combine(arena, a, b, true)
        }
        ExprNode::Neg(a) => {
            let a = split_exponent(arena, a);
            combine(arena, (None, 0), a, true)
        }
        _ => (Some(exponent), 0),
    }
}

/// Collapse LLVM's range-reduced `expf(x)` (`value * 2^exponent`) into `exp2(x * (c_hi + c_lo))`.
fn accurate_exp(
    arena: &mut ExprArena,
    ty: Type,
    value: ExprId,
    exponent: ExprId,
) -> Option<ExprId> {
    let (high, low) = range_reduced_exp2_terms(arena, value, exponent)?;
    let (x, scale) = combine_high_low_product(arena, high, low)?;

    let factor = arena.real(Real::from_rational(scale));
    let argument = arena.mul(ty, x, factor);
    Some(arena.exp2(ty, argument))
}

/// Extract `(h, l)` from `value = exp2((h - r) + l)` and `exponent = r = rndne(h)`,
/// where `-r` and `2^r` cancel to `exp2(h + l)`.
fn range_reduced_exp2_terms(
    arena: &ExprArena,
    value: ExprId,
    exponent: ExprId,
) -> Option<(ExprId, ExprId)> {
    let ExprNode::RoundEven(high) = *arena.value_node(exponent) else {
        return None;
    };
    let ExprNode::Exp2(argument) = *arena.value_node(value) else {
        return None;
    };
    let ExprNode::Add(left, right) = *arena.value_node(argument) else {
        return None;
    };

    let low = either(left, right, |reduced, low| {
        let ExprNode::Sub(h, rounded) = *arena.value_node(reduced) else {
            return None;
        };
        let ExprNode::RoundEven(h_rounded) = *arena.value_node(rounded) else {
            return None;
        };
        (h == high && h_rounded == high).then_some(low)
    })?;

    Some((high, low))
}

/// Extract `(x, c_hi + c_lo)` from `h = x * c_hi` and `l = fma(x, c_lo, fma(x, c_hi, -h))`,
/// where the rounding residual `x * c_hi - h` vanishes over exact reals.
fn combine_high_low_product(
    arena: &ExprArena,
    high: ExprId,
    low: ExprId,
) -> Option<(ExprId, rug::Rational)> {
    let ExprNode::Mul(a, b) = *arena.value_node(high) else {
        return None;
    };
    let (x, c_hi) = either(a, b, |x, c| Some((x, rational_constant(arena, c)?)))?;

    let constant_factor = |lhs, rhs| {
        either(lhs, rhs, |term, factor| {
            (term == x)
                .then(|| rational_constant(arena, factor))
                .flatten()
        })
    };
    let ExprNode::Fma(a, b, inner) = *arena.value_node(low) else {
        return None;
    };
    let c_lo = constant_factor(a, b)?;

    let ExprNode::Fma(a, b, negated) = *arena.value_node(inner) else {
        return None;
    };
    let ExprNode::Neg(h) = *arena.value_node(negated) else {
        return None;
    };
    if h != high || constant_factor(a, b)? != c_hi {
        return None;
    }

    Some((x, rug::Rational::from(c_hi + c_lo)))
}

/// Collapse LLVM's denormal-safe `exp2(rest + (c ? s1 : s0)) * 2^(c ? k1 : k0)` into
/// `exp2(rest + s1 + k1)` when both branches use concrete shifts with `s1 + k1 = s0 + k0`.
fn denormal_exp2_shift(
    arena: &mut ExprArena,
    ty: Type,
    value: ExprId,
    condition: ExprId,
    [true_arm, false_arm]: [ExprId; 2],
) -> Option<ExprId> {
    if arena.has_undefined(condition) {
        return None;
    }
    let true_exponent = i64::from(concrete_word(arena, true_arm)? as i32);
    let false_exponent = i64::from(concrete_word(arena, false_arm)? as i32);

    let ExprNode::Exp2(argument) = *arena.value_node(value) else {
        return None;
    };
    let (rest, shift) = split_shift(arena, ty, argument, condition)?;
    let total = shift.true_arm.checked_add(true_exponent)?;
    if shift.false_arm.checked_add(false_exponent)? != total {
        return None;
    }

    let argument = if total == 0 {
        rest
    } else {
        let offset = arena.real(Real::from_i64(total));
        arena.add(ty, rest, offset)
    };
    Some(arena.exp2(ty, argument))
}

struct SelectedIntegers {
    true_arm: i64,
    false_arm: i64,
}

fn split_shift(
    arena: &mut ExprArena,
    ty: Type,
    argument: ExprId,
    condition: ExprId,
) -> Option<(ExprId, SelectedIntegers)> {
    match *arena.value_node(argument) {
        ExprNode::Add(a, b) => either(a, b, |shift_node, rest| {
            Some((rest, selected_integers(arena, shift_node, condition)?))
        }),
        ExprNode::Fma(a, b, addend) => {
            let shift = selected_integers(arena, addend, condition)?;
            Some((arena.mul(ty, a, b), shift))
        }
        _ => None,
    }
}

fn selected_integers(arena: &ExprArena, id: ExprId, condition: ExprId) -> Option<SelectedIntegers> {
    let ExprNode::Select(selected, true_arm, false_arm) = *arena.value_node(id) else {
        return None;
    };
    if selected != condition {
        return None;
    }
    Some(SelectedIntegers {
        true_arm: integer_constant(arena, true_arm)?,
        false_arm: integer_constant(arena, false_arm)?,
    })
}

fn integer_constant(arena: &ExprArena, id: ExprId) -> Option<i64> {
    let rational = rational_constant(arena, id)?;
    (*rational.denom() == 1)
        .then(|| rational.numer().to_i64())
        .flatten()
}
