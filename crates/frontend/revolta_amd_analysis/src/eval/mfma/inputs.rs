use revolta_expr::symbolic_full::{ExprArena, ExprId, Real, Type, Width};

use super::{
    EvalError, LaneRegs, MfmaSrcC, Vgpr, WaveRegisters, Word, concrete_word, read_accumulator32,
    read_fp8_wave, require_unit_scales,
};
use crate::eval::word::is_zero_half;

const N: usize = 32;

pub(in crate::eval) fn execute_mfma_32x32_f16<const R: usize, const E: usize>(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<16>,
    src_a: [Vgpr; R],
    src_b: [Vgpr; R],
    src_c: MfmaSrcC<16>,
) -> Result<(), EvalError> {
    let a = read_f16_wave::<R, E>(arena, registers, src_a)?;
    let b = read_f16_wave::<R, E>(arena, registers, src_b)?;
    accumulate(arena, registers, dst, &a, &b, src_c)
}

pub(in crate::eval) fn execute_mfma_16x16x32_f16(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<4>,
    src_a: [Vgpr; 4],
    src_b: [Vgpr; 4],
    src_c: MfmaSrcC,
) -> Result<(), EvalError> {
    let a = read_f16_wave::<4, 8>(arena, registers, src_a)?;
    let b = read_f16_wave::<4, 8>(arena, registers, src_b)?;
    super::mfma_16x16(arena, registers, dst, &a, &b, src_c)
}

fn read_f16_wave<const R: usize, const E: usize>(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    regs: [Vgpr; R],
) -> Result<Vec<[ExprId; E]>, EvalError> {
    const { assert!(E == 2 * R) };
    let zero = arena.real(Real::zero());
    (0..64)
        .map(|lane| {
            let mut values = [zero; E];
            for (pair, reg) in values.as_chunks_mut::<2>().0.iter_mut().zip(regs) {
                match registers.read_vgpr_word(lane, reg)? {
                    Word::Bf16 { low, high } => *pair = [low, high],
                    Word::Value(id) if concrete_word(arena, id) == Some(0) => (),
                    _ => return Err(EvalError::UnsupportedInstruction),
                }
            }
            Ok(values)
        })
        .collect::<Result<Vec<_>, _>>()
}

pub(in crate::eval) fn execute_mfma_i8(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<16>,
    src_a: [Vgpr; 4],
    src_b: [Vgpr; 4],
    src_c: MfmaSrcC<16>,
) -> Result<(), EvalError> {
    let zero = arena.real(Real::zero());
    let read = |regs: [Vgpr; 4]| {
        (0..64)
            .map(|lane| {
                let mut row = [zero; 16];
                for (quad, reg) in row.as_chunks_mut::<4>().0.iter_mut().zip(regs) {
                    let Word::I8(bytes) = registers.read_vgpr_word(lane, reg)? else {
                        return Err(EvalError::UnsupportedInstruction);
                    };
                    *quad = bytes;
                }
                Ok(row)
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let a = read(src_a)?;
    let b = read(src_b)?;
    let mut c = vec![vec![zero; 64]; 16];
    let mut terms = 0;
    match src_c {
        MfmaSrcC::Inline(0) => {}
        MfmaSrcC::Regs(regs) => {
            for (column, reg) in c.iter_mut().zip(regs.regs()) {
                for (lane, id) in column.iter_mut().enumerate() {
                    match registers.read_lane_word(lane, reg)? {
                        Word::I32Dot { value, terms: n } => {
                            *id = value;
                            terms = terms.max(n);
                        }
                        Word::Value(v) if concrete_word(arena, v) == Some(0) => {}
                        _ => return Err(EvalError::UnsupportedInstruction),
                    }
                }
            }
        }
        _ => return Err(EvalError::UnsupportedInstruction),
    }
    // An exact dot is valid only while no signed i32 accumulation can wrap.
    let terms = terms + 32;
    if terms > i32::MAX as u32 / (128 * 128) {
        return Err(EvalError::UnsupportedInstruction);
    }
    let sums = fma_sums(arena, &a, &b, &c);
    let dst = dst.regs();
    for (ij, value) in sums.into_iter().enumerate() {
        let (lane, reg) = accumulator_location(ij / N, ij % N);
        registers.write_lane_word(lane, dst[reg], Word::I32Dot { value, terms })?;
    }
    Ok(())
}

pub(in crate::eval) fn execute_mfma_32x32x64_fp8(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<16>,
    src_a: [Vgpr; 8],
    src_b: [Vgpr; 8],
    src_c: MfmaSrcC<16>,
) -> Result<(), EvalError> {
    let a: Vec<[ExprId; 32]> = read_fp8_wave(arena, registers, src_a)?;
    let b: Vec<[ExprId; 32]> = read_fp8_wave(arena, registers, src_b)?;
    accumulate(arena, registers, dst, &a, &b, src_c)
}

pub(in crate::eval) fn execute_mfma_scale_32x32x64_fp8(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<16>,
    src_a: [Vgpr; 8],
    src_b: [Vgpr; 8],
    src_c: MfmaSrcC<16>,
    scales: [Vgpr; 2],
) -> Result<(), EvalError> {
    require_unit_scales(arena, registers, scales)?;
    execute_mfma_32x32x64_fp8(arena, registers, dst, src_a, src_b, src_c)
}

/// The lane and accumulator register holding `C[i][j]` or `D[i][j]`.
fn accumulator_location(i: usize, j: usize) -> (usize, usize) {
    (j + N * ((i / 4) % 2), 4 * (i / 8) + i % 4)
}

/// `D = C + A * B` in row-major order. Lane `x` holds the first `L` K elements of row or column
/// `x` and lane `x + 32` the rest.
fn accumulate<const L: usize>(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<16>,
    a: &[[ExprId; L]],
    b: &[[ExprId; L]],
    src_c: MfmaSrcC<16>,
) -> Result<(), EvalError> {
    let c = read_accumulator32(arena, registers, src_c)?;
    let zero_product = [a, b]
        .iter()
        .any(|matrix| matrix.iter().flatten().all(|&id| is_zero_half(arena, id)));
    let sums = if zero_product {
        (0..N * N)
            .map(|ij| {
                let (lane, reg) = accumulator_location(ij / N, ij % N);
                c[reg][lane]
            })
            .collect()
    } else {
        fma_sums(arena, a, b, &c)
    };

    let dst = dst.regs();
    for (ij, sum) in sums.into_iter().enumerate() {
        let (lane, reg) = accumulator_location(ij / N, ij % N);
        registers.write_lane_reg(lane, dst[reg], sum)?;
    }
    Ok(())
}

fn fma_sums<const L: usize>(
    arena: &mut ExprArena,
    a: &[[ExprId; L]],
    b: &[[ExprId; L]],
    c: &[Vec<ExprId>],
) -> Vec<ExprId> {
    let mut sums = Vec::with_capacity(N * N);
    for i in 0..N {
        for j in 0..N {
            let (lane, reg) = accumulator_location(i, j);
            let products = a[i]
                .iter()
                .chain(&a[i + N])
                .zip(b[j].iter().chain(&b[j + N]));
            let sum = products.fold(c[reg][lane], |sum, (&x, &y)| {
                arena.fma(Type::Float(Width(32)), x, y, sum)
            });
            sums.push(sum);
        }
    }
    sums
}
