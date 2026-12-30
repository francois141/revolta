//! Instructions on words holding two bf16 halves: moves, selects, moving whole halves between
//! words, packing halves by OR, masking a half's bit field, negating both halves, taking one half
//! out as an f32, and SDWA's half-word sources. Each half stays the real it encodes; an
//! instruction these do not cover is left to the ordinary evaluation.

use revolta_expr::arithmetic::{float_fields, packed, permute, select};
use revolta_expr::symbolic_full::{ExprArena, ExprId, Real, Type, Width};

use crate::F8Format;
use crate::ir::{
    BinOp, HalfExtension, LaneMask, LoweredInstr, ModifiedSrc, SdwaOp, Src0, TernaryOp, UnaryOp,
    Vgpr, Vop3Src, WordHalf,
};

use super::EvalError;
use super::interp::high_half;
use super::wave::{WaveRegisters, concrete_word, same_value};
use super::word::{Word, bf16_from_bits, is_zero_half};

const BF16: Type = Type::Float(Width(16));
const PACK_TRUNCATED_BF16: [u8; 4] = [2, 3, 6, 7];

/// One lane of an instruction that moves or selects a word holding two bf16 halves, or takes one
/// half out as an f32. `None` leaves the instruction to the ordinary evaluation.
pub(super) fn execute_bf16_pair_lane(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    lane: usize,
    instruction: &LoweredInstr,
) -> Option<Result<(), EvalError>> {
    match *instruction {
        // `v_mov_b32 dst, vN` copies the word in either form.
        LoweredInstr::UnaryOp {
            op: UnaryOp::Mov32,
            dst,
            src,
        } => {
            let word = registers.read_vgpr_word(lane, plain_vgpr(src)?);
            Some(word.and_then(|word| registers.write_vgpr_word(lane, dst, word)))
        }
        // `v_and_b32 dst, mask, vN`, in either operand order, keeps a whole half or, for a mask
        // within the low half such as a bf16's exponent `0x7f80`, a field of the low half.
        LoweredInstr::BinOp {
            op: BinOp::And32,
            dst,
            src0,
            src1,
        } => {
            let (mask, value) = match concrete_src(arena, registers, lane, src0) {
                Some(mask) => (mask, src1),
                None => (concrete_src(arena, registers, lane, src1)?, src0),
            };
            let pair = bf16_pair(registers, lane, value)?;
            let word = match mask {
                0xffff_0000 | 0xffff => {
                    let masks = [mask & 0xffff, mask >> 16].map(i64::from);
                    let [low, high] = packed::mask_lanes(pair, masks, 0xffff, zero_half(arena))?;
                    Word::Bf16 { low, high }
                }
                1..0xffff => Word::Value(float_fields::bf16_field(arena, pair[0], mask as u16)),
                _ => return None,
            };
            Some(registers.write_vgpr_word(lane, dst, word))
        }
        LoweredInstr::TernaryOp {
            op: TernaryOp::Perm32,
            dst,
            srcs: [high_src, low_src, selector],
        } => {
            let indices = concrete_src(arena, registers, lane, selector)?.to_le_bytes();
            let word = match source_word(arena, registers, lane, low_src)? {
                Word::Fp8 {
                    format,
                    values: low,
                } => {
                    let high = fp8_values(registers, lane, high_src, format)?;
                    let words = [low.map(Some), high.map(Some)];
                    let values = permute::bytes(words, indices).ok()?;
                    Word::Fp8 { format, values }
                }
                Word::Bf16 { .. } | Word::Value(_) => {
                    let sources = [low_src, high_src];
                    let words = match halves_of(arena, registers, lane, sources) {
                        Some(pairs) => pairs.map(|pair| pair.map(Some)),
                        None if indices == PACK_TRUNCATED_BF16 => {
                            sources.map(|src| [None, truncated_bf16(arena, registers, lane, src)])
                        }
                        None => return None,
                    };

                    let [low, high] = permute::halves(words, indices)?;
                    Word::Bf16 { low, high }
                }
            };
            Some(registers.write_vgpr_word(lane, dst, word))
        }
        // `v_bfe_{u,i}32 dst, vN, 0 or 16, 16` takes one bf16 half to the low half; above it go
        // zeros, or for the signed form the half's sign bit, unknown for a real, so undefined.
        LoweredInstr::TernaryOp {
            op: op @ (TernaryOp::Bfe32 | TernaryOp::BfeI32),
            dst,
            srcs: [value, offset, width],
        } => {
            if concrete_src(arena, registers, lane, width)? & 31 != 16 {
                return None;
            }
            let [low, high] = bf16_pair(registers, lane, value)?;
            let field = match concrete_src(arena, registers, lane, offset)? & 31 {
                0 => low,
                16 => high,
                _ => return None,
            };
            let above = match op {
                TernaryOp::Bfe32 => zero_half(arena),
                _ => arena.undefined(),
            };
            let word = Word::Bf16 {
                low: field,
                high: above,
            };
            Some(registers.write_vgpr_word(lane, dst, word))
        }
        LoweredInstr::TernaryOp {
            op: TernaryOp::AlignBit32,
            dst,
            srcs: [high_src, low_src, amount],
        } => {
            if concrete_src(arena, registers, lane, amount)? & 31 != 16 {
                return None;
            }
            let words = halves_of(arena, registers, lane, [low_src, high_src])?;
            let [low, high] = permute::funnel_shift_16(words);
            let word = Word::Bf16 { low, high };
            Some(registers.write_vgpr_word(lane, dst, word))
        }
        // `v_bfi_b32 dst, mask, a, b` with a half-word mask takes that half from `a` and the
        // other from `b`.
        LoweredInstr::TernaryOp {
            op: TernaryOp::Bfi32,
            dst,
            srcs: [mask, inserted, kept],
        } => {
            let mask = concrete_src(arena, registers, lane, mask)?;
            let [inserted, kept] = halves_of(arena, registers, lane, [inserted, kept])?;
            let word = match mask {
                0x0000_ffff => Word::Bf16 {
                    low: inserted[0],
                    high: kept[1],
                },
                0xffff_0000 => Word::Bf16 {
                    low: kept[0],
                    high: inserted[1],
                },
                _ => return None,
            };
            Some(registers.write_vgpr_word(lane, dst, word))
        }
        // `v_xor_b32 dst, 0x80008000, vN` flips both halves' sign bits: it negates each real.
        LoweredInstr::BinOp {
            op: BinOp::Xor32,
            dst,
            src0,
            src1,
        } => {
            let (mask_src, pair) = if let Some(pair) = bf16_pair(registers, lane, src1) {
                (src0, pair)
            } else if let Some(pair) = bf16_pair(registers, lane, src0) {
                (src1, pair)
            } else {
                return None;
            };

            let mask = concrete_src(arena, registers, lane, mask_src)?;
            let [low, high] = pair;

            let word = match mask {
                0 => Word::Bf16 { low, high },
                0x8000_8000 => Word::Bf16 {
                    low: arena.neg(BF16, low),
                    high: arena.neg(BF16, high),
                },
                _ => return None,
            };

            Some(registers.write_vgpr_word(lane, dst, word))
        }
        // `v_lshlrev_b32 dst, 16, vN` moves the low half up, zeroing the low half: the low
        // half widened to an f32.
        LoweredInstr::BinOp {
            op: BinOp::LShlRev32,
            dst,
            src0,
            src1,
        } if is_inline(src0, 16) => {
            let pair = bf16_pair(registers, lane, src1)?;
            let [low, high] = permute::shift_left(pair, 1, zero_half(arena));
            let word = Word::Bf16 { low, high };
            Some(registers.write_vgpr_word(lane, dst, word))
        }
        LoweredInstr::BinOp {
            op: BinOp::Or32,
            dst,
            src0,
            src1,
        } => {
            let word = or_halves(arena, registers, lane, &[src0, src1])?;
            Some(registers.write_vgpr_word(lane, dst, word))
        }
        LoweredInstr::TernaryOp {
            op: TernaryOp::Or3_32,
            dst,
            srcs,
        } => {
            let word = or_halves(arena, registers, lane, &srcs)?;
            Some(registers.write_vgpr_word(lane, dst, word))
        }
        LoweredInstr::TernaryOp {
            op: TernaryOp::LShlOr32,
            dst,
            srcs: [shifted, shift, base],
        } => {
            let word = match registers.read_vgpr_word(lane, plain_vgpr(base)?).ok()? {
                Word::Fp8 {
                    format,
                    values: base,
                } => {
                    let insert = fp8_values(registers, lane, shifted, format)?;
                    let shift = concrete_src(arena, registers, lane, shift)?;
                    let values = shift_or_bytes(arena, base, insert, shift)?;
                    Word::Fp8 { format, values }
                }
                Word::Bf16 { low, high } if is_inline(shift, 16) && is_zero_half(arena, high) => {
                    let [shifted_low, _] = bf16_pair(registers, lane, shifted)?;
                    Word::Bf16 {
                        low,
                        high: shifted_low,
                    }
                }
                Word::Bf16 { .. } | Word::Value(_) => return None,
            };
            Some(registers.write_vgpr_word(lane, dst, word))
        }
        // `v_lshrrev_b32 dst, 16, vN` moves the high half down, zeroing the high half.
        LoweredInstr::BinOp {
            op: BinOp::LShrRev32,
            dst,
            src0,
            src1,
        } if is_inline(src0, 16) => {
            let word = match registers.read_vgpr_word(lane, plain_vgpr(src1)?).ok()? {
                Word::Fp8 { format, values } => Word::Fp8 {
                    format,
                    values: permute::shift_right(values, 2, arena.real(Real::zero())),
                },
                Word::Bf16 {
                    low: src_low,
                    high: src_high,
                } => {
                    let [low, high] =
                        permute::shift_right([src_low, src_high], 1, zero_half(arena));
                    Word::Bf16 { low, high }
                }
                Word::Value(_) => return None,
            };
            Some(registers.write_vgpr_word(lane, dst, word))
        }
        LoweredInstr::CndMask32 {
            dst,
            src0: Src0::Vgpr(src0),
            src1,
        } => select_bf16_pair(arena, registers, lane, dst, [src0, src1], LaneMask::Vcc),
        LoweredInstr::CndMask32E64 {
            dst,
            src0,
            src1,
            mask,
        } => {
            let srcs = [plain_vgpr(src0)?, plain_vgpr(src1)?];
            select_bf16_pair(arena, registers, lane, dst, srcs, mask)
        }
        _ => None,
    }
}

/// One lane of a VOP2 SDWA instruction: `src0`'s selected half, zero- or sign-extended, with
/// all of `src1`. A concrete half is its bits; a bf16 half is its real, the low half of a word whose
/// high half is zero, so masking it within 16 bits gives a field of it.
pub(super) fn execute_sdwa_lane(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    lane: usize,
    instruction: &LoweredInstr,
) -> Result<(), EvalError> {
    let LoweredInstr::SdwaWord {
        op,
        dst,
        src0,
        half,
        extension,
        src1,
    } = *instruction
    else {
        return Err(EvalError::UnsupportedInstruction);
    };
    let src0 = match registers.read_vgpr_word(lane, src0)? {
        Word::Fp8 { .. } => return Err(EvalError::UnsupportedInstruction),
        Word::Bf16 { low, high } => Word::Bf16 {
            low: match half {
                WordHalf::Low => low,
                WordHalf::High => high,
            },
            high: zero_half(arena),
        },
        Word::Value(value) => {
            let bits = concrete_word(arena, value).ok_or(EvalError::SymbolicWord { lane })?;
            let bits = match half {
                WordHalf::Low => bits & 0xffff,
                WordHalf::High => bits >> 16,
            };
            let bits = match extension {
                HalfExtension::Zero => bits,
                HalfExtension::Sign => bits as u16 as i16 as i32 as u32,
            };
            Word::Value(arena.int(i64::from(bits)))
        }
    };
    if extension == HalfExtension::Sign && matches!(src0, Word::Bf16 { .. }) {
        return Err(EvalError::SymbolicWord { lane });
    }
    match op {
        SdwaOp::And32 => {
            let mask = registers.read_src(arena, lane, src1)?;
            let mask = concrete_word(arena, mask).ok_or(EvalError::SymbolicWord { lane })?;
            let result = match src0 {
                Word::Fp8 { .. } => return Err(EvalError::UnsupportedInstruction),
                Word::Value(bits) => {
                    let bits =
                        concrete_word(arena, bits).ok_or(EvalError::SymbolicWord { lane })?;
                    Word::Value(arena.int(i64::from(bits & mask)))
                }
                Word::Bf16 { low, .. } => {
                    let mask = mask as u16;
                    let zero = Word::Value(arena.int(0));
                    packed::mask_lane(src0, i64::from(mask), 0xffff, zero)
                        .unwrap_or_else(|| Word::Value(float_fields::bf16_field(arena, low, mask)))
                }
            };
            registers.write_vgpr_word(lane, dst, result)
        }
        SdwaOp::Or32 => {
            let src1 = match src1 {
                Vop3Src::Vgpr(reg) => registers.read_vgpr_word(lane, reg)?,
                other => Word::Value(registers.read_src(arena, lane, other)?),
            };
            let word = match [src0, src1] {
                [Word::Value(a), Word::Value(b)] => {
                    let bits = |arena: &ExprArena, value| {
                        concrete_word(arena, value).ok_or(EvalError::SymbolicWord { lane })
                    };
                    let bits = bits(arena, a)? | bits(arena, b)?;
                    Word::Value(arena.int(i64::from(bits)))
                }
                words => or_words(arena, words).ok_or(EvalError::SymbolicWord { lane })?,
            };
            registers.write_vgpr_word(lane, dst, word)
        }
        // A bf16 half moved to the top of the word is the f32 of the same value.
        SdwaOp::LShl32 => {
            let shift = registers.read_src(arena, lane, src1)?;
            let shift = concrete_word(arena, shift).ok_or(EvalError::SymbolicWord { lane })? & 31;
            let result = match src0 {
                Word::Fp8 { .. } => return Err(EvalError::UnsupportedInstruction),
                Word::Value(bits) => {
                    let bits =
                        concrete_word(arena, bits).ok_or(EvalError::SymbolicWord { lane })?;
                    arena.int(i64::from(bits << shift))
                }
                Word::Bf16 { low, .. } if shift == 16 => low,
                Word::Bf16 { .. } => return Err(EvalError::SymbolicWord { lane }),
            };
            registers.write_vgpr(lane, dst, result)
        }
        SdwaOp::CndMask32 | SdwaOp::CndMask32Swapped => {
            let src1 = match src1 {
                Vop3Src::Vgpr(reg) => registers.read_vgpr_word(lane, reg)?,
                other => Word::Value(registers.read_src(arena, lane, other)?),
            };
            let condition = registers.read_vcc(lane)?;
            let sources = match op {
                SdwaOp::CndMask32 => [src0, src1],
                _ => [src1, src0],
            };
            let word = select_word(arena, lane, condition, sources)?;
            registers.write_vgpr_word(lane, dst, word)
        }
        // Integer bits only: a bf16 pair has no known bits to flip.
        SdwaOp::Xor32 => {
            let other = registers.read_src(arena, lane, src1)?;
            let other = concrete_word(arena, other).ok_or(EvalError::SymbolicWord { lane })?;
            let Word::Value(bits) = src0 else {
                return Err(EvalError::SymbolicWord { lane });
            };
            let bits = concrete_word(arena, bits).ok_or(EvalError::SymbolicWord { lane })?;
            registers.write_vgpr(lane, dst, arena.int(i64::from(bits ^ other)))
        }
    }
}

fn fp8_values(
    registers: &WaveRegisters,
    lane: usize,
    src: ModifiedSrc,
    expected: F8Format,
) -> Option<[ExprId; 4]> {
    match registers.read_vgpr_word(lane, plain_vgpr(src)?).ok()? {
        Word::Fp8 { format, values } if format == expected => Some(values),
        _ => None,
    }
}

fn shift_or_bytes(
    arena: &mut ExprArena,
    base: [ExprId; 4],
    insert: [ExprId; 4],
    shift: u32,
) -> Option<[ExprId; 4]> {
    let bits = shift & 31;
    if !bits.is_multiple_of(8) {
        return None;
    }

    let shifted = permute::shift_left(insert, (bits / 8) as usize, arena.real(Real::zero()));
    packed::merge_disjoint(base, shifted, |byte| is_zero_half(arena, byte))
}

fn truncated_bf16(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    lane: usize,
    src: ModifiedSrc,
) -> Option<ExprId> {
    match registers.read_vgpr_word(lane, plain_vgpr(src)?).ok()? {
        Word::Value(value) if concrete_word(arena, value).is_some() => None,
        word => high_half(arena, word),
    }
}

/// The OR of words each of whose halves is zero in all but at most one of them, as packing
/// two bf16s does: `(b << 16) | (a & 0xffff)`. A source that is a symbolic value, an f32 of
/// unknown bits, leaves the instruction to the ordinary evaluation.
fn or_halves(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    lane: usize,
    srcs: &[ModifiedSrc],
) -> Option<Word> {
    let mut words = Vec::with_capacity(srcs.len());
    for &src in srcs {
        words.push(source_word(arena, registers, lane, src)?);
    }
    if !words.iter().any(|word| matches!(word, Word::Bf16 { .. })) {
        return None;
    }
    or_words(arena, words)
}

/// The OR of words whose halves are each zero in all but at most one of them.
fn or_words(arena: &mut ExprArena, words: impl IntoIterator<Item = Word>) -> Option<Word> {
    let mut halves = [None, None];
    for word in words {
        let word_halves = match word {
            Word::Fp8 { .. } => return None,
            Word::Bf16 { low, high } => {
                [low, high].map(|half| (!is_zero_half(arena, half)).then_some(half))
            }
            Word::Value(value) => {
                let bits = concrete_word(arena, value)?;
                // BF16 -0 decodes to real zero, but its sign bit still occupies the half.
                let mut half = |bits: u32| match bits & 0xffff {
                    0 => Some(None),
                    bits => bf16_from_bits(arena, bits as u16).map(Some),
                };
                [half(bits)?, half(bits >> 16)?]
            }
        };
        halves = packed::merge_disjoint(halves, word_halves, |half| half.is_none())?;
    }
    let [low, high] = halves.map(|half| half.unwrap_or_else(|| zero_half(arena)));
    Some(Word::Bf16 { low, high })
}

/// The bf16 half whose bits are all zero, the real 0.
fn zero_half(arena: &mut ExprArena) -> ExprId {
    bf16_from_bits(arena, 0).expect("bf16 zero is no NaN")
}

/// Each source's bf16 halves, low first, when one holds a bf16 pair and every other is a
/// concrete word whose halves encode reals.
fn halves_of<const N: usize>(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    lane: usize,
    srcs: [ModifiedSrc; N],
) -> Option<[[ExprId; 2]; N]> {
    let words = srcs.map(|src| source_word(arena, registers, lane, src));
    if !words
        .iter()
        .any(|word| matches!(word, Some(Word::Bf16 { .. })))
    {
        return None;
    }
    let halves = words.map(|word| word.and_then(|word| word.bf16_halves(arena)));
    halves
        .iter()
        .all(Option::is_some)
        .then(|| halves.map(Option::unwrap))
}

/// An unmodified source as a word in either form.
fn source_word(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    lane: usize,
    src: ModifiedSrc,
) -> Option<Word> {
    if src.is_modified() {
        return None;
    }
    match src.src {
        Vop3Src::Vgpr(reg) => registers.read_vgpr_word(lane, reg).ok(),
        other => registers.read_src(arena, lane, other).ok().map(Word::Value),
    }
}

/// An unmodified source's concrete word.
fn concrete_src(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    lane: usize,
    src: ModifiedSrc,
) -> Option<u32> {
    match source_word(arena, registers, lane, src)? {
        Word::Value(value) => concrete_word(arena, value),
        Word::Fp8 { .. } | Word::Bf16 { .. } => None,
    }
}

/// The VGPR a source names, when it has no modifiers.
fn plain_vgpr(src: ModifiedSrc) -> Option<Vgpr> {
    match src {
        ModifiedSrc {
            src: Vop3Src::Vgpr(reg),
            abs: false,
            neg: false,
        } => Some(reg),
        _ => None,
    }
}

/// Whether a source is the inline constant `bits`, with no modifiers.
fn is_inline(src: ModifiedSrc, bits: u32) -> bool {
    src == ModifiedSrc {
        src: Vop3Src::Inline(bits),
        abs: false,
        neg: false,
    }
}

/// The halves of a source, low first, when it is a plain VGPR holding a bf16 pair.
fn bf16_pair(registers: &WaveRegisters, lane: usize, src: ModifiedSrc) -> Option<[ExprId; 2]> {
    match registers.read_vgpr_word(lane, plain_vgpr(src)?) {
        Ok(Word::Bf16 { low, high }) => Some([low, high]),
        _ => None,
    }
}

/// `mask ? srcs[1] : srcs[0]` when either source holds a bf16 pair that is no single value: the
/// chosen word under a concrete mask bit, else a select of each half.
fn select_bf16_pair(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    lane: usize,
    dst: Vgpr,
    srcs: [Vgpr; 2],
    mask: LaneMask,
) -> Option<Result<(), EvalError>> {
    let words = srcs.map(|reg| registers.read_vgpr_word(lane, reg));
    let holds_pair = words
        .iter()
        .any(|word| matches!(word, Ok(word) if word.value(arena).is_none()));
    holds_pair.then(|| {
        let condition = registers.read_lane_condition(arena, lane, mask)?;
        let [word0, word1] = words;
        let word = match arena.as_bool(condition) {
            Some(true) => word1?,
            Some(false) => word0?,
            None => select_word(arena, lane, condition, [word0?, word1?])?,
        };
        registers.write_vgpr_word(lane, dst, word)
    })
}

/// `condition ? words[1] : words[0]`: the chosen word under a concrete condition, else a
/// select of each half, which needs both words' halves to be bf16 reals.
fn select_word(
    arena: &mut ExprArena,
    lane: usize,
    condition: ExprId,
    words: [Word; 2],
) -> Result<Word, EvalError> {
    if let Some(take_src1) = arena.as_bool(condition) {
        return Ok(words[usize::from(take_src1)]);
    }
    if let [Word::Value(a), Word::Value(b)] = words
        && same_value(arena, a, b)
    {
        return Ok(words[0]);
    }
    let [Some(a), Some(b)] = words.map(|word| word.bf16_halves(arena)) else {
        return Err(EvalError::AmbiguousSelect { lane });
    };
    Ok(Word::Bf16 {
        low: select_half(arena, condition, a[0], b[0]),
        high: select_half(arena, condition, a[1], b[1]),
    })
}

/// `condition ? b : a` over two bf16 reals: one of them when they are equal, and the `max` or
/// `min` it is when `condition` orders the two, as a compiled `__hmax` does.
fn select_half(arena: &mut ExprArena, condition: ExprId, a: ExprId, b: ExprId) -> ExprId {
    if same_value(arena, a, b) {
        return a;
    }
    select::ordered_arms(arena, BF16, condition, b, a)
        .unwrap_or_else(|| arena.select(BF16, condition, b, a))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_or_checks_raw_bits_before_decoding_zero() {
        let mut arena = ExprArena::new();
        let low = arena.symbol();
        let high = arena.symbol();
        let zero = zero_half(&mut arena);

        let lower = Word::Bf16 { low, high: zero };
        let upper = Word::Bf16 { low: zero, high };

        let empty = Word::Value(arena.int(0));
        let sign = Word::Value(arena.int(0x8000));
        assert_eq!(
            or_words(&mut arena, [lower, empty, upper]),
            Some(Word::Bf16 { low, high })
        );
        assert_eq!(or_words(&mut arena, [sign, upper, lower]), None);
        assert_eq!(or_words(&mut arena, [lower, upper, sign]), None);
    }

    #[test]
    fn fp8_shift_or_only_packs_non_overlapping_whole_bytes() {
        let mut arena = ExprArena::new();
        let [a, b, c, d] = std::array::from_fn(|_| arena.symbol());
        let zero = arena.real(Real::zero());
        let base = [a, b, zero, zero];
        let insert = [c, d, zero, zero];

        assert_eq!(
            shift_or_bytes(&mut arena, base, insert, 16),
            Some([a, b, c, d])
        );
        assert_eq!(
            shift_or_bytes(&mut arena, base, insert, 24),
            Some([a, b, zero, c])
        );

        // An 8-bit shift puts `c` over `b`, and neither byte is known to be zero.
        assert_eq!(shift_or_bytes(&mut arena, base, insert, 8), None);
        assert_eq!(shift_or_bytes(&mut arena, base, insert, 15), None);
    }
}
