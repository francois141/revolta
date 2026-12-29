//! Trace individual bits of 32-bit words through shifts, masks, XORs, and byte permutes, and
//! normalize packed single-bit extractions (`word & 2^s` tracing to one input bit) into
//! `2^s * ((input_word >> bit_index) & 1)` (or `1 - bit` when complemented).

use std::collections::{BTreeSet, HashMap};

use super::{extract_bitfield, is_word32};
use crate::symbolic_full::{self as full, ByteTake};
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

    let mut memo = HashMap::new();
    let BitFormula { constant, inputs } =
        trace_bit(arena, node_id, mask_value.trailing_zeros(), &mut memo)?;
    let mut input_bits = inputs.into_iter();
    let (Some((input_word, bit_index)), None) = (input_bits.next(), input_bits.next()) else {
        return None;
    };

    let extracted_bit = extract_bitfield(target, lower_child(input_word), bit_index, 1);
    let bit_value = if constant {
        let one = target.int(1);
        target.sub(one, extracted_bit)
    } else {
        extracted_bit
    };

    let scale = target.int(i64::from(mask_value));
    Some(target.mul(scale, bit_value))
}

const WORD_BITS: u32 = 32;
type InputBit = (full::ExprId, u32);
type BitMemo = HashMap<(full::ExprId, u32), Option<BitFormula>>;

/// `constant` XOR every `(input_word, bit_index)` in `inputs` (duplicate bits cancel under XOR).
#[derive(Clone)]
struct BitFormula {
    constant: bool,
    inputs: BTreeSet<InputBit>,
}

impl BitFormula {
    fn constant(constant: bool) -> Self {
        Self {
            constant,
            inputs: BTreeSet::new(),
        }
    }

    fn xor(self, other: Self) -> Self {
        Self {
            constant: self.constant ^ other.constant,
            inputs: &self.inputs ^ &other.inputs,
        }
    }
}

fn trace_bit(
    arena: &full::ExprArena,
    word_id: full::ExprId,
    index: u32,
    memo: &mut BitMemo,
) -> Option<BitFormula> {
    let key = (arena.value(word_id), index);
    if let Some(cached) = memo.get(&key) {
        return cached.clone();
    }
    let evaluated = stacker::maybe_grow(64 * 1024, 8 * 1024 * 1024, || {
        compute_bit(arena, key.0, index, memo)
    });
    memo.insert(key, evaluated.clone());
    evaluated
}

fn compute_bit(
    arena: &full::ExprArena,
    word_id: full::ExprId,
    index: u32,
    memo: &mut BitMemo,
) -> Option<BitFormula> {
    use full::ExprNode::*;
    let shift_amount = |id| u32::try_from(arena.as_int_const(id)?).ok();
    match *arena.node(word_id) {
        IntConst(word) => Some(BitFormula::constant((word >> index) & 1 == 1)),
        InputElement { .. } => Some(BitFormula {
            constant: false,
            inputs: BTreeSet::from([(word_id, index)]),
        }),
        _ if !arena.ty(word_id).is_some_and(is_word32) => None,

        BitXor(left, right) => {
            Some(trace_bit(arena, left, index, memo)?.xor(trace_bit(arena, right, index, memo)?))
        }
        BitAnd(left, right) => trace_masked_bit(arena, left, right, index, memo),
        Shl(word, amount) => {
            trace_shifted_bit(arena, word, index.checked_sub(shift_amount(amount)?), memo)
        }
        LShr(word, amount) => {
            trace_shifted_bit(arena, word, index.checked_add(shift_amount(amount)?), memo)
        }
        Prmt { a, b, selector } => {
            let source = selector.bytes()[(index / 8) as usize];
            let byte_bit = match source.take {
                ByteTake::Value => index % 8,
                ByteTake::Sign => 7,
            };
            trace_bit(
                arena,
                source.operand.of(a, b),
                8 * source.byte + byte_bit,
                memo,
            )
        }
        _ => None,
    }
}

// Evaluate `right` first because constant masks typically sit on the right-hand side, letting a
// cleared mask bit short-circuit without traversing `left`.
fn trace_masked_bit(
    arena: &full::ExprArena,
    left: full::ExprId,
    right: full::ExprId,
    index: u32,
    memo: &mut BitMemo,
) -> Option<BitFormula> {
    let right_bit = trace_bit(arena, right, index, memo)?;
    let (mask_bit, value_word) = if right_bit.inputs.is_empty() {
        (right_bit, left)
    } else {
        (trace_bit(arena, left, index, memo)?, right)
    };
    match (mask_bit.inputs.is_empty(), mask_bit.constant) {
        (true, true) => trace_bit(arena, value_word, index, memo),
        (true, false) => Some(BitFormula::constant(false)),
        (false, _) => None,
    }
}

fn trace_shifted_bit(
    arena: &full::ExprArena,
    word_id: full::ExprId,
    index: Option<u32>,
    memo: &mut BitMemo,
) -> Option<BitFormula> {
    match index.filter(|&bit_index| bit_index < WORD_BITS) {
        Some(bit_index) => trace_bit(arena, word_id, bit_index, memo),
        None => Some(BitFormula::constant(false)),
    }
}
