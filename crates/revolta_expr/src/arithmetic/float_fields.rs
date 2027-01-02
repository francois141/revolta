//! Bit fields of BF16 and f32 values. Libdevice's `logf` splits an f32 into
//! `k = floor(log2(v / c))` and `v * 2^-k`. Its accurate `expf` builds `2^n`
//! by shifting a magic-number-rounded integer into the exponent field.

use crate::symbolic_full::{ExprArena, ExprId, ExprNode, Signedness, Type, Width};

use super::clamp::is_clamped_to_unit_interval;
use super::is_float_value;

const BITS16: Type = Type::Bits(Width(16));
const BF16_EXPONENT: u16 = 0x7f80;

const EXPONENT_MASK: u32 = 0xff80_0000;
const MANTISSA_UNIT: i64 = 1 << 23;
const MANTISSA_BITS: i64 = 23;
/// `1.5 * 2^23`, the f32 whose mantissa's low bits hold the integer added to it.
const MAGIC_INTEGER: f64 = 12_582_912.0;
const EXPONENT_BIAS: f64 = 127.0;
const MAX_NORMAL_EXPONENT: f64 = 254.0;
const F32: Type = Type::Float(Width(32));
const I32: Type = Type::Int(Signedness::Signed, Width(32));

pub fn bf16_field(arena: &mut ExprArena, half: ExprId, mask: u16) -> ExprId {
    let mask = arena.int(i64::from(mask));
    arena.bit_and(BITS16, half, mask)
}

fn bf16_field_mask(arena: &ExprArena, field: ExprId) -> Option<u16> {
    let ExprNode::BitAnd(_, mask) = *arena.node(field) else {
        return None;
    };
    if arena.ty(field) != Some(BITS16) {
        return None;
    }

    u16::try_from(arena.as_int_const(mask)?).ok()
}

/// The caller must know that a 16-bit AND here masks a finite BF16 value.
/// Only infinities and NaNs have an all-ones exponent.
pub fn compare_bf16_field(
    arena: &mut ExprArena,
    equal: bool,
    a: ExprId,
    b: ExprId,
) -> Option<ExprId> {
    let operands = |field, other| {
        let mask = bf16_field_mask(arena, field)?;
        let constant = arena.as_int_const(other)?;
        Some((field, mask, constant))
    };

    let (field, mask, constant) = operands(a, b).or_else(|| operands(b, a))?;

    if mask == BF16_EXPONENT && constant == i64::from(BF16_EXPONENT) && !arena.has_undefined(field)
    {
        return Some(arena.bool_val(!equal));
    }

    let constant = arena.int(constant);
    Some(if equal {
        arena.eq(BITS16, field, constant)
    } else {
        arena.ne(BITS16, field, constant)
    })
}

/// `(v - bits(c)) & 0xff800000` in a 32-bit `and` of type `ty`, for a float `v`: its exponent
/// field `k * 2^23` below `c`, typed i32.
pub fn exponent_field(arena: &mut ExprArena, ty: Type, a: ExprId, b: ExprId) -> Option<ExprId> {
    if ty.width() != Some(Width(32)) {
        return None;
    }
    let is_mask = |e: ExprId| {
        arena
            .as_int_const(e)
            .is_some_and(|m| m as u32 == EXPONENT_MASK)
    };
    let shifted = if is_mask(b) {
        a
    } else if is_mask(a) {
        b
    } else {
        return None;
    };

    let (v, c) = offset_float(arena, shifted)?;
    let k = exponent_below(arena, v, c);
    let unit = arena.int(MANTISSA_UNIT);
    Some(arena.mul(I32, unit, k))
}

/// `v - field` in a 32-bit integer `sub` of type `ty`, for the exponent field of the same float
/// `v`: its mantissa `v * 2^-k`.
pub fn mantissa(arena: &mut ExprArena, ty: Type, v: ExprId, field: ExprId) -> Option<ExprId> {
    if ty.width() != Some(Width(32)) {
        return None;
    }
    let ExprNode::Mul(p, q) = *arena.node(field) else {
        return None;
    };
    let k = if arena.as_int_const(p) == Some(MANTISSA_UNIT) {
        q
    } else if arena.as_int_const(q) == Some(MANTISSA_UNIT) {
        p
    } else {
        return None;
    };

    let ExprNode::Floor(log2) = *arena.node(k) else {
        return None;
    };
    let ExprNode::Div(log, _) = *arena.node(log2) else {
        return None;
    };
    let ExprNode::Log(ratio) = *arena.node(log) else {
        return None;
    };
    let ExprNode::Div(numerator, _) = *arena.node(ratio) else {
        return None;
    };
    if numerator != v {
        return None;
    }

    let ln2 = ln2(arena);
    let negated = arena.neg(F32, k);
    let exponent = arena.mul(F32, negated, ln2);
    let scale = arena.exp(F32, exponent);
    Some(arena.mul(F32, v, scale))
}

/// `bits(j) << 23` in a 32-bit shift of type `ty`, for `j = fma(t, c, 1.5 * 2^23 + b)` with `t`
/// saturated to `[0, 1]`: the low bits of `j`'s mantissa hold the integer `b + c * t`, so the
/// shift makes the f32 `2^(j - 12583039)`, normal and positive while `1 <= b` and `b + c <= 254`.
pub fn exponent_scale(
    arena: &mut ExprArena,
    ty: Type,
    j: ExprId,
    amount: ExprId,
) -> Option<ExprId> {
    if ty.width() != Some(Width(32)) || arena.as_int_const(amount) != Some(MANTISSA_BITS) {
        return None;
    }
    let ExprNode::Fma(p, q, addend) = *arena.node(j) else {
        return None;
    };
    let (clamped, factor) = if is_clamped_to_unit_interval(arena, p) {
        (p, q)
    } else {
        (q, p)
    };
    if !is_clamped_to_unit_interval(arena, clamped) {
        return None;
    }

    let integer = |x: f64| (x.fract() == 0.0).then_some(x);
    let factor = integer(arena.as_f64(factor)?)?;
    let offset = integer(arena.as_f64(addend)?)? - MAGIC_INTEGER;
    if offset < 1.0 || factor < 0.0 || offset + factor > MAX_NORMAL_EXPONENT {
        return None;
    }

    let bias = arena.float_from_f64(MAGIC_INTEGER + EXPONENT_BIAS).ok()?;
    let exponent = arena.sub(F32, j, bias);
    let ln2 = ln2(arena);
    let scaled = arena.mul(F32, exponent, ln2);
    Some(arena.exp(F32, scaled))
}

/// `(v, c)` of `v - bits(c)`, an `add` or `sub` of a float and a constant whose negation or
/// value is a positive normal f32's bits.
fn offset_float(arena: &ExprArena, id: ExprId) -> Option<(ExprId, f32)> {
    let (v, subtracted) = match *arena.node(id) {
        ExprNode::Add(p, q) => {
            if let Some(k) = arena.as_int_const(q) {
                (p, k.wrapping_neg())
            } else {
                (q, arena.as_int_const(p)?.wrapping_neg())
            }
        }
        ExprNode::Sub(p, q) => (p, arena.as_int_const(q)?),
        _ => return None,
    };

    let c = f32::from_bits(subtracted as u32);
    (is_float_value(arena, v) && c.is_normal() && c > 0.0).then_some((v, c))
}

/// `floor(log(v / c) / log 2)`.
fn exponent_below(arena: &mut ExprArena, v: ExprId, c: f32) -> ExprId {
    let c = arena
        .float_from_f64(c as f64)
        .expect("a normal f32 is not NaN");
    let ratio = arena.div(F32, v, c);
    let log = arena.log(F32, ratio);
    let ln2 = ln2(arena);
    let log2 = arena.div(F32, log, ln2);
    arena.floor(F32, log2)
}

/// The real `ln 2`, as `log(2)`: the accurate `expf` rewrite reads the exponent scale by it.
fn ln2(arena: &mut ExprArena) -> ExprId {
    let two = arena.int(2);
    arena.log(F32, two)
}
