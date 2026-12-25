//! The value of a 32-bit word as registers and memory hold it.

use revolta_expr::arithmetic::encoding::{self, FloatFormat, HalfFormat};
use revolta_expr::symbolic_full::{ExprArena, ExprId, ExprNode, Real, Type, Width};
use revolta_graph::StoredValue;

use crate::ir::WordHalf;

/// FP16 and BF16 pairs share two exact reals. Only a concrete word needs the
/// instruction's format to decode the bits of each half.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Word {
    Value(ExprId),
    E4m3([ExprId; 4]),
    I8([ExprId; 4]),
    Signs(super::signs::SignWord),
    I32Dot { value: ExprId, terms: u32 },
    Bf16 { low: ExprId, high: ExprId },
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
            Word::I8(_) | Word::I32Dot { .. } | Word::Signs(_) | Word::E4m3(_) => None,
            Word::Bf16 { low, high } => Some(half.select([low, high])),
            Word::Value(value) => {
                let bits = u32::try_from(arena.as_int_const(value)?).ok()?;
                let selected = half.select([bits as u16, (bits >> 16) as u16]);
                encoding::constant(arena, format.into(), u64::from(selected))
            }
        }
    }

    /// The word's four E4M3 values, lowest byte first: a quad's reals, or the values a concrete
    /// word's bytes encode; `None` for a symbolic value, a pair, or a NaN byte.
    pub fn e4m3_bytes(self, arena: &mut ExprArena) -> Option<[ExprId; 4]> {
        match self {
            Word::E4m3(bytes) => Some(bytes),
            Word::Bf16 { .. } | Word::I8(_) | Word::I32Dot { .. } | Word::Signs(_) => None,
            Word::Value(value) => {
                let bits = u32::try_from(arena.as_int_const(value)?).ok()?;
                e4m3_reals(arena, bits)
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
            Word::I8(_)
            | Word::I32Dot { .. }
            | Word::Signs(_)
            | Word::E4m3(_)
            | Word::Bf16 { .. } => None,
        }
    }

    /// The event graph's record of the word as a store writes it.
    pub fn stored(self) -> StoredValue {
        match self {
            Word::Value(value) => StoredValue::Scalar(value),
            Word::E4m3(bytes) | Word::I8(bytes) => StoredValue::Quad(bytes),
            Word::I32Dot { .. } | Word::Signs(_) => StoredValue::Opaque,
            Word::Bf16 { low, high } => StoredValue::Pair(low, high),
        }
    }
}

/// The reals a concrete word's four E4M3 bytes encode, lowest byte first; `None` for a NaN byte.
pub(crate) fn e4m3_reals(arena: &mut ExprArena, bits: u32) -> Option<[ExprId; 4]> {
    let mut bytes = [None; 4];
    for (i, byte) in bytes.iter_mut().enumerate() {
        let code = u64::from((bits >> (8 * i)) & 0xff);
        *byte = Some(encoding::constant(arena, FloatFormat::E4m3, code)?);
    }
    Some(bytes.map(|byte| byte.expect("every byte was decoded")))
}

/// Whether a bf16 half is the real 0.
pub(crate) fn is_zero_half(arena: &ExprArena, half: ExprId) -> bool {
    matches!(arena.value_node(half), ExprNode::RealConst(real) if *real == Real::zero())
}

/// The real a bf16 bit pattern encodes; `None` for a NaN.
pub(crate) fn bf16_from_bits(arena: &mut ExprArena, bits: u16) -> Option<ExprId> {
    encoding::constant(arena, FloatFormat::Bf16, u64::from(bits))
}

/// A bf16's exponent field, all ones only for an infinity or a NaN.
const BF16_EXPONENT: u16 = 0x7f80;

const BITS16: Type = Type::Bits(Width(16));

/// `field == constant`, or `!=` when `equal` is false, of a `bf16_field` and a concrete word;
/// `None` when neither side is such a field. Revolta's values are finite reals, so a bf16's
/// exponent is never all ones; any other test of a field is an opaque predicate.
pub(crate) fn compare_bf16_field(
    arena: &mut ExprArena,
    equal: bool,
    a: ExprId,
    b: ExprId,
) -> Option<ExprId> {
    let (field, constant) = [(a, b), (b, a)].into_iter().find_map(|(field, constant)| {
        let mask = bf16_field_mask(arena, field)?;
        Some(((field, mask), arena.as_int_const(constant)?))
    })?;
    let (field, mask) = field;
    if mask == BF16_EXPONENT && constant == i64::from(BF16_EXPONENT) {
        return Some(arena.bool_val(!equal));
    }
    let constant = arena.int(constant);
    Some(if equal {
        arena.eq(BITS16, field, constant)
    } else {
        arena.ne(BITS16, field, constant)
    })
}

/// The bits `mask` keeps of a bf16 half, the field `compare_bf16_field` tests.
pub(crate) fn bf16_field(arena: &mut ExprArena, half: ExprId, mask: u16) -> ExprId {
    let mask = arena.int(i64::from(mask));
    arena.bit_and(BITS16, half, mask)
}

/// The mask of a `bf16_field`, `None` for any other value.
fn bf16_field_mask(arena: &ExprArena, value: ExprId) -> Option<u16> {
    let ExprNode::BitAnd(_, mask) = *arena.node(value) else {
        return None;
    };
    if arena.ty(value) != Some(BITS16) {
        return None;
    }
    u16::try_from(arena.as_int_const(mask)?).ok()
}
