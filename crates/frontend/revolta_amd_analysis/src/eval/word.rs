//! The value of a 32-bit word as registers and memory hold it.

use revolta_expr::arithmetic::encoding::{self, F8Format, FloatFormat, HalfFormat};
use revolta_expr::symbolic_full::{ExprArena, ExprId, ExprNode, Real};
use revolta_graph::StoredValue;

use crate::ir::WordHalf;

/// FP16 and BF16 pairs share two exact reals. Only a concrete word needs the
/// instruction's format to decode the bits of each half.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Word {
    Value(ExprId),
    Fp8 {
        format: F8Format,
        values: [ExprId; 4],
    },
    Bf16 {
        low: ExprId,
        high: ExprId,
    },
}

impl Word {
    pub(super) fn pack_f16(arena: &mut ExprArena, low: ExprId, high: ExprId) -> Self {
        if is_zero_half(arena, low) && is_zero_half(arena, high) {
            return Word::Value(arena.int(0));
        }
        Word::Bf16 { low, high }
    }

    /// The word's two bf16 halves, low first: a pair's reals, or the values a concrete word's
    /// halves encode; `None` for a symbolic value, whose bits are unknown, or a NaN half.
    pub fn bf16_halves(self, arena: &mut ExprArena) -> Option<[ExprId; 2]> {
        self.float_halves(arena, HalfFormat::Bf16)
    }

    pub(super) fn float_halves(
        self,
        arena: &mut ExprArena,
        format: HalfFormat,
    ) -> Option<[ExprId; 2]> {
        let low = self.float_half(arena, format, WordHalf::Low)?;
        let high = self.float_half(arena, format, WordHalf::High)?;
        Some([low, high])
    }

    pub(super) fn float_half(
        self,
        arena: &mut ExprArena,
        format: HalfFormat,
        half: WordHalf,
    ) -> Option<ExprId> {
        match self {
            Word::Fp8 { .. } => None,
            Word::Bf16 { low, high } => Some(half.select([low, high])),
            Word::Value(value) => {
                let bits = u32::try_from(arena.as_int_const(value)?).ok()?;
                let selected = half.select([bits as u16, (bits >> 16) as u16]);
                encoding::constant(arena, format.into(), u64::from(selected))
            }
        }
    }

    /// The single value the word holds: its value, or the f32 a pair with a zero low half
    /// encodes, its high half widened (`v_lshlrev_b32 16` of a bf16). Revolta's reals have no
    /// signed zero, so a zero half is +0's bits.
    pub fn value(self, arena: &ExprArena) -> Option<ExprId> {
        match self {
            Word::Value(value) => Some(value),
            Word::Bf16 { low, high } if is_zero_half(arena, low) => Some(high),
            Word::Fp8 { .. } | Word::Bf16 { .. } => None,
        }
    }

    /// The event graph's record of the word as a store writes it.
    pub fn stored(self) -> StoredValue {
        match self {
            Word::Value(value) => StoredValue::Scalar(value),
            Word::Fp8 { values, .. } => StoredValue::Quad(values),
            Word::Bf16 { low, high } => StoredValue::Pair(low, high),
        }
    }
}

/// Whether a bf16 half is the real 0.
pub(crate) fn is_zero_half(arena: &ExprArena, half: ExprId) -> bool {
    matches!(arena.value_node(half), ExprNode::RealConst(real) if *real == Real::zero())
}

/// The real a bf16 bit pattern encodes; `None` for a NaN.
pub(crate) fn bf16_from_bits(arena: &mut ExprArena, bits: u16) -> Option<ExprId> {
    encoding::constant(arena, FloatFormat::Bf16, u64::from(bits))
}
