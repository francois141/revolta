//! Normalize packed single-bit extractions (`x & 2^s` tracing to one input bit) into
//! `2^s * ((word >> bit_index) & 1)` (or `1 - bit` when complemented) so specs match directly.

use super::extract_bitfield;
use super::word_bits::{Bit, BitReader, InputBit};
use crate::symbolic_full as full;
use crate::symbolic_simplified as simplified;

pub(super) fn lower_packed_sign_bit(
    arena: &full::ExprArena,
    node_id: full::ExprId,
    target: &mut simplified::ExprArena,
    lower_child: impl Fn(full::ExprId) -> simplified::ExprId,
) -> Option<simplified::ExprId> {
    let full::ExprNode::BitAnd(left, right) = *arena.node(node_id) else {
        return None;
    };

    // Exclude bit 31 because its numeric value depends on signed vs. unsigned interpretation.
    let single_bit_mask = |operand| {
        let mask = u32::try_from(arena.as_int_const(operand)?).ok()?;
        (mask.is_power_of_two() && mask < (1 << 31)).then_some(mask)
    };
    let mask_value = single_bit_mask(left).or_else(|| single_bit_mask(right))?;

    let Bit { constant, inputs } =
        BitReader::new(arena).bit(node_id, mask_value.trailing_zeros())?;
    let mut input_bits = inputs.into_iter();
    let (Some(InputBit { word, index }), None) = (input_bits.next(), input_bits.next()) else {
        return None;
    };

    let extracted_bit = extract_bitfield(target, lower_child(word), index, 1);
    let bit_value = if constant {
        let one = target.int(1);
        target.sub(one, extracted_bit)
    } else {
        extracted_bit
    };

    let scale = target.int(i64::from(mask_value));
    Some(target.mul(scale, bit_value))
}
