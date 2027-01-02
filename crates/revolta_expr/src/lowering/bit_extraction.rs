//! Lift 32-bit single-bit masks to scaled single-bit extractions.

use std::collections::{BTreeSet, HashMap};

use revolta_common::commutative::either;

use super::{extract_bitfield, is_word32};
use crate::symbolic_full::{self as full, ByteTake, ExprNode};
use crate::symbolic_simplified as simplified;

pub(super) fn lower_packed_sign_bit(
    arena: &full::ExprArena,
    node_id: full::ExprId,
    target: &mut simplified::ExprArena,
    lower_child: impl Fn(full::ExprId) -> simplified::ExprId,
) -> Option<simplified::ExprId> {
    if !arena.ty(node_id).is_some_and(is_word32) {
        return None;
    }
    let ExprNode::BitAnd(left, right) = *arena.node(node_id) else {
        return None;
    };

    // Exclude bit 31 because its numeric value depends on signedness.
    let (value_word, mask) = either(left, right, |word, mask_operand| {
        let mask = u32::try_from(arena.as_int_const(mask_operand)?).ok()?;
        (mask.is_power_of_two() && mask < (1 << 31)).then_some((word, mask))
    })?;

    let mut memo = HashMap::new();
    let formula = trace_bit(arena, value_word, mask.trailing_zeros(), &mut memo)?;
    if formula.inputs.len() != 1 {
        return None;
    }
    let &(input_word, bit_index) = formula.inputs.first()?;

    let extracted_bit = extract_bitfield(target, lower_child(input_word), bit_index, 1);
    let bit_value = if formula.constant {
        let one = target.int(1);
        target.sub(one, extracted_bit)
    } else {
        extracted_bit
    };

    let scale = target.int(i64::from(mask));
    Some(target.mul(scale, bit_value))
}

const WORD_BITS: u32 = 32;

type InputBit = (full::ExprId, u32);
type BitMemo = HashMap<InputBit, Option<BitFormula>>;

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
}

fn trace_bit(
    arena: &full::ExprArena,
    word_id: full::ExprId,
    bit_index: u32,
    memo: &mut BitMemo,
) -> Option<BitFormula> {
    let canonical_word = arena.value(word_id);
    if let Some(cached) = memo.get(&(canonical_word, bit_index)) {
        return cached.clone();
    }

    let evaluated = stacker::maybe_grow(64 * 1024, 8 * 1024 * 1024, || {
        compute_bit(arena, canonical_word, bit_index, memo)
    });
    memo.insert((canonical_word, bit_index), evaluated.clone());
    evaluated
}

fn compute_bit(
    arena: &full::ExprArena,
    word_id: full::ExprId,
    bit_index: u32,
    memo: &mut BitMemo,
) -> Option<BitFormula> {
    let shift = |amount| u32::try_from(arena.as_int_const(amount)?).ok();

    match *arena.node(word_id) {
        ExprNode::IntConst(word) => Some(BitFormula::constant((word >> bit_index) & 1 == 1)),
        ExprNode::InputElement { .. } => Some(BitFormula {
            constant: false,
            inputs: BTreeSet::from([(word_id, bit_index)]),
        }),
        _ if !arena.ty(word_id).is_some_and(is_word32) => None,

        ExprNode::BitXor(left, right) => {
            let left_bit = trace_bit(arena, left, bit_index, memo)?;
            let right_bit = trace_bit(arena, right, bit_index, memo)?;
            Some(BitFormula {
                constant: left_bit.constant ^ right_bit.constant,
                inputs: &left_bit.inputs ^ &right_bit.inputs,
            })
        }
        ExprNode::BitAnd(left, right) => trace_masked_bit(arena, left, right, bit_index, memo),
        ExprNode::Shl(word, amount) => match bit_index.checked_sub(shift(amount)?) {
            Some(source_bit) => trace_bit(arena, word, source_bit, memo),
            None => Some(BitFormula::constant(false)),
        },
        ExprNode::LShr(word, amount) => {
            match bit_index
                .checked_add(shift(amount)?)
                .filter(|&bit| bit < WORD_BITS)
            {
                Some(source_bit) => trace_bit(arena, word, source_bit, memo),
                None => Some(BitFormula::constant(false)),
            }
        }
        ExprNode::Prmt {
            a: first,
            b: second,
            selector,
        } => {
            let source = selector.bytes()[(bit_index / 8) as usize];
            let byte_bit = match source.take {
                ByteTake::Value => bit_index % 8,
                ByteTake::Sign => 7,
            };
            let source_word = source.operand.of(first, second);
            trace_bit(arena, source_word, 8 * source.byte + byte_bit, memo)
        }
        _ => None,
    }
}

fn trace_masked_bit(
    arena: &full::ExprArena,
    left: full::ExprId,
    right: full::ExprId,
    bit_index: u32,
    memo: &mut BitMemo,
) -> Option<BitFormula> {
    // Check `right` first so a cleared bit in a right-hand constant mask short-circuits.
    let right_bit = trace_bit(arena, right, bit_index, memo)?;
    let (mask_bit, value_word) = if right_bit.inputs.is_empty() {
        (right_bit, left)
    } else {
        (trace_bit(arena, left, bit_index, memo)?, right)
    };

    match (mask_bit.inputs.is_empty(), mask_bit.constant) {
        (true, true) => trace_bit(arena, value_word, bit_index, memo),
        (true, false) => Some(BitFormula::constant(false)),
        (false, _) => None,
    }
}
