//! Three-input bit tables over 32-bit words (PTX's `lop3`, AMD's `v_bitop3`): result bit `i` is
//! entry `4 a_i + 2 b_i + c_i` of the table. Concrete words fold; a symbolic word is expanded
//! bit-exactly, except for the one table that injects sign bits into packed f16 constants.

use crate::symbolic_full::{ExprArena, ExprId, Type, Width};

/// The table of `(a & b) ^ c`.
const AND_XOR: u8 = 0x6a;
/// The sign bits of the two f16 halves of a word: their mask, and each one's position.
const F16X2_SIGNS: u32 = 0x8000_8000;
const F16X2_SIGN_BITS: [u32; 2] = [15, 31];
/// The packed f16 pair `(-1.0, -1.0)`.
const F16X2_MINUS_ONES: u32 = 0xbc00_bc00;

const WORD: Type = Type::Bits(Width(32));

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LutValue {
    Word(ExprId),
    F16Pair([ExprId; 2]),
}

/// `table` applied to three concrete words.
pub fn truth_table(table: u8, [a, b, c]: [u32; 3]) -> u32 {
    (0..32).fold(0, |result, i| {
        let index = (((a >> i) & 1) << 2) | (((b >> i) & 1) << 1) | ((c >> i) & 1);
        result | ((u32::from(table >> index) & 1) << i)
    })
}

pub fn evaluate(arena: &mut ExprArena, table: u8, sources: [ExprId; 3]) -> LutValue {
    let operands = sources.map(|source| match arena.as_int_const(source) {
        Some(word) => Operand::Concrete(word as u32),
        None => Operand::Symbolic(source),
    });

    match signed_ones(arena, table, operands) {
        Some(pair) => LutValue::F16Pair(pair),
        None => LutValue::Word(expand(arena, table, operands)),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Operand {
    Concrete(u32),
    Symbolic(ExprId),
}

/// Shannon-expand each symbolic operand `x` as `low ^ (x & (low ^ high))` until all three
/// operands are concrete and fold through `truth_table`.
fn expand(arena: &mut ExprArena, table: u8, operands: [Operand; 3]) -> ExprId {
    const ALL_ONES: i64 = u32::MAX as i64;

    let (position, symbolic_word) = match operands {
        [
            Operand::Concrete(a),
            Operand::Concrete(b),
            Operand::Concrete(c),
        ] => {
            return arena.int(i64::from(truth_table(table, [a, b, c])));
        }
        [Operand::Symbolic(word), _, _] => (0, word),
        [_, Operand::Symbolic(word), _] => (1, word),
        [_, _, Operand::Symbolic(word)] => (2, word),
    };

    let mut expand_with = |fill: u32| {
        let mut branch = operands;
        branch[position] = Operand::Concrete(fill);
        expand(arena, table, branch)
    };
    let low = expand_with(0);
    let high = expand_with(u32::MAX);

    let difference = xor(arena, low, high);
    let masked = match arena.as_int_const(difference) {
        Some(0) => return low,
        Some(ALL_ONES) => symbolic_word,
        _ => arena.bit_and(WORD, symbolic_word, difference),
    };
    xor(arena, low, masked)
}

/// Lift `(q & 0x8000_8000) ^ 0xbc00_bc00` to the two `f16` halves `2 * bit - 1`, where
/// bits 15 and 31 of symbolic `q` flip the signs of the packed `(-1.0, -1.0)` constant.
fn signed_ones(arena: &mut ExprArena, table: u8, operands: [Operand; 3]) -> Option<[ExprId; 2]> {
    let (
        AND_XOR,
        [
            Operand::Symbolic(packed_bits),
            Operand::Concrete(F16X2_SIGNS),
            Operand::Concrete(F16X2_MINUS_ONES),
        ],
    ) = (table, operands)
    else {
        return None;
    };

    let half = Type::Float(Width(16));
    let one = arena.int(1);
    let two = arena.int(2);

    Some(F16X2_SIGN_BITS.map(|bit_index| {
        let shift = arena.int(i64::from(bit_index));
        let shifted = arena.lshr(WORD, packed_bits, shift);
        let bit = arena.bit_and(WORD, shifted, one);
        let doubled = arena.mul(half, two, bit);
        arena.sub(half, doubled, one)
    }))
}

/// `a ^ b` over 32-bit words, with `x ^ 0 = x` applied here since the arena folds no widths.
fn xor(arena: &mut ExprArena, a: ExprId, b: ExprId) -> ExprId {
    match (arena.as_int_const(a), arena.as_int_const(b)) {
        (Some(x), Some(y)) => arena.int(x ^ y),
        (Some(0), _) => b,
        (_, Some(0)) => a,
        _ => arena.bit_xor(WORD, a, b),
    }
}
