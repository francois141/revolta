//! A real converted to an integer type, as every ISA's `cvt` does it: rounded to an integer,
//! then saturated to the type's range (PTX's `cvt.rzi.s32.f32`, AMD's `v_cvt_i32_f32`).

use crate::symbolic_full::{ExprArena, ExprId, ExprNode, IntegerRounding, Real, Signedness, Type};

/// The concrete `value`, a real or an integer-valued node, rounded to an integer by `mode`;
/// `None` for a symbolic value.
pub fn round(arena: &ExprArena, value: ExprId, mode: IntegerRounding) -> Option<Real> {
    let real = match arena.value_node(value) {
        ExprNode::RealConst(real) => real.clone(),
        ExprNode::IntConst(v) => Real::from_i64(*v),
        _ => return None,
    };
    Some(real.round_to_integer(mode))
}

/// `value` of type `ty` rounded to an integer by `mode`: exact on a concrete value, a rounding
/// node on a symbolic one.
pub fn round_value(
    arena: &mut ExprArena,
    ty: Type,
    value: ExprId,
    mode: IntegerRounding,
) -> ExprId {
    if let Some(rounded) = round(arena, value, mode) {
        return arena.real(rounded);
    }

    match mode {
        IntegerRounding::NearestEven => arena.round_even(ty, value),
        IntegerRounding::TowardZero => arena.trunc(ty, value),
        IntegerRounding::Down => arena.floor(ty, value),
        IntegerRounding::Up => {
            let negated = arena.neg(ty, value);
            let floor = arena.floor(ty, negated);
            arena.neg(ty, floor)
        }
    }
}

/// The integer-valued symbolic `value` saturated to the range of the integer type `ty`; `None`
/// for a type without a range.
pub fn saturate_integer(arena: &mut ExprArena, ty: Type, value: ExprId) -> Option<ExprId> {
    let (lo, hi) = integer_bounds(ty)?;
    let [lo, hi] = [lo, hi].map(|bound| match i64::try_from(bound) {
        Ok(bound) => arena.int(bound),
        Err(_) => arena.real(Real::from_rational(rug::Rational::from(bound))),
    });
    let raised = arena.max(ty, value, lo);
    Some(arena.min(ty, raised, hi))
}

/// The least and greatest value of the integer type `ty`.
pub fn integer_bounds(ty: Type) -> Option<(i128, i128)> {
    let (signed, bits) = match ty {
        Type::Int(Signedness::Signed, width) => (true, i32::from(width.0)),
        Type::Int(Signedness::Unsigned, width) | Type::Bits(width) => (false, i32::from(width.0)),
        Type::Float(_) | Type::Pred | Type::Real => return None,
    };
    let bits = bits.min(64);

    Some(if signed {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    } else {
        (0, (1i128 << bits) - 1)
    })
}

/// `value` converted to the integer type `ty`: rounded by `mode`, then saturated to `ty`'s range,
/// an infinity to its nearest bound. `None` for a symbolic value or a type without a range.
pub fn to_integer(
    arena: &ExprArena,
    value: ExprId,
    mode: IntegerRounding,
    ty: Type,
) -> Option<i128> {
    let (lo, hi) = integer_bounds(ty)?;
    let rounded = round(arena, value, mode)?;
    Some(
        rounded
            .clamp_integer(lo, hi)
            .expect("an integer rounding is an integer or an infinity"),
    )
}
