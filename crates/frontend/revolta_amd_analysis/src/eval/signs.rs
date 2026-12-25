//! Track which input bits reach the sign positions of a packed pair of f16 units.

use revolta_expr::symbolic_full::{ExprArena, StringId};

use super::EvalError;
use super::bf16::{concrete_src, plain_vgpr};
use super::wave::{WaveRegisters, concrete_word};
use super::word::Word;
use crate::ir::{BinOp, LoweredInstr, TernaryOp, UnaryOp, Vop3BinOp, Vop3Src};

#[derive(Debug, Clone, Copy, PartialEq)]
enum Layout {
    Raw(u8),
    Inverted(u8),
    ShiftedLeft15(u8),
    Interleaved(u8),
    TwoBits(u8),
    SignBits(u8),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SignWord {
    array: StringId,
    base: u64,
    columns: u32,
    layout: Layout,
}

impl SignWord {
    pub(super) fn new(array: StringId, index: u64, columns: u32) -> Self {
        let n = u64::from(columns);
        let base = (index / n) * 32 * n + index % n;
        Self {
            array,
            base,
            columns,
            layout: Layout::Raw(0),
        }
    }

    fn with(self, layout: Layout) -> Word {
        Word::Signs(Self { layout, ..self })
    }

    fn units(self, arena: &mut ExprArena, bit: u8) -> Word {
        let stride = u64::from(self.columns);
        let index = self.base + u64::from(bit) * stride;
        Word::Bf16 {
            low: arena.input_element(self.array, index),
            high: arena.input_element(self.array, index + stride),
        }
    }
}

pub(super) fn execute(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    lane: usize,
    instruction: &LoweredInstr,
) -> Option<Result<(), EvalError>> {
    let signs = |src| match registers.read_vgpr_word(lane, plain_vgpr(src)?).ok()? {
        Word::Signs(word) => Some(word),
        _ => None,
    };
    let mut bits = |src| concrete_src(arena, registers, lane, src);
    let (dst, result) = match *instruction {
        LoweredInstr::UnaryOp {
            op: UnaryOp::Not32,
            dst,
            src,
        } => {
            let word = signs(src)?;
            let Layout::Raw(start) = word.layout else {
                return None;
            };
            (dst, word.with(Layout::Inverted(start)))
        }
        LoweredInstr::BinOp {
            op: op @ (BinOp::LShrRev32 | BinOp::LShlRev32),
            dst,
            src0,
            src1,
        } => {
            let word = signs(src1)?;
            let shift = (bits(src0)? & 31) as u8;
            let layout = match (op, word.layout) {
                (BinOp::LShrRev32, Layout::Raw(0)) => Layout::Raw(shift),
                (BinOp::LShlRev32, Layout::Inverted(start)) if shift == 15 => {
                    Layout::ShiftedLeft15(start)
                }
                _ => return None,
            };
            (dst, word.with(layout))
        }
        LoweredInstr::TernaryOp {
            op: TernaryOp::Bfe32,
            dst,
            srcs: [src, offset, width],
        } => {
            let word = signs(src)?;
            let Layout::Inverted(start) = word.layout else {
                return None;
            };
            let bit = start + (bits(offset)? & 31) as u8;
            if bits(width)? & 31 != 2 || bit > 30 {
                return None;
            }
            (dst, word.with(Layout::TwoBits(bit)))
        }
        LoweredInstr::TernaryOp {
            op: TernaryOp::Bfi32,
            dst,
            srcs: [mask, upper, lower],
        } => {
            let word = signs(lower)?;
            let Layout::Inverted(start) = word.layout else {
                return None;
            };
            let shifted = SignWord {
                layout: Layout::ShiftedLeft15(start),
                ..word
            };
            if bits(mask)? != 0xffff_0000 || signs(upper)? != shifted {
                return None;
            }
            (dst, word.with(Layout::Interleaved(start)))
        }
        LoweredInstr::Vop3BinOp {
            op: op @ (Vop3BinOp::MulLoU32 | Vop3BinOp::PkLshlRevB16),
            dst,
            src0,
            src1: Vop3Src::Vgpr(src),
        } => {
            let Word::Signs(word) = registers.read_vgpr_word(lane, src).ok()? else {
                return None;
            };
            let value = registers.read_src(arena, lane, src0).ok()?;
            let value = concrete_word(arena, value)?;
            let bit = match (op, word.layout) {
                // Multiplying two bits by 2^30 + 2^15 puts them at bits 15 and 31.
                (Vop3BinOp::MulLoU32, Layout::TwoBits(bit)) if value == 0x4000_8000 => bit,
                (Vop3BinOp::PkLshlRevB16, Layout::Interleaved(start)) => {
                    start + 15 - (value & 15) as u8
                }
                _ => return None,
            };
            if bit > 30 {
                return None;
            }
            (dst, word.with(Layout::SignBits(bit)))
        }
        LoweredInstr::TernaryOp {
            op: TernaryOp::AndOr32,
            dst,
            srcs: [src, mask, units],
        } => {
            let word = signs(src)?;
            let Layout::SignBits(bit) = word.layout else {
                return None;
            };
            if bits(mask)? != 0x8000_8000 || bits(units)? != 0x3c00_3c00 {
                return None;
            }
            (dst, word.units(arena, bit))
        }
        _ => return None,
    };
    Some(registers.write_vgpr_word(lane, dst, result))
}
