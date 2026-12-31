//! Matrix core instructions, which read their operands from every lane of a wave and write
//! their result to every lane.

use revolta_expr::arithmetic::encoding::HalfFormat;
use revolta_expr::symbolic_full::{ExprArena, ExprId, Real, Type, Width};

use crate::F8Format;
use crate::ir::{LaneReg, LaneRegs, MfmaSrcC, Vgpr};

use super::EvalError;
use super::wave::{WaveRegisters, as_f32, concrete_word, f32_from_bits};
use super::word::Word;

/// `v_mfma_f32_16x16x4_f32`:
/// D[i][j] = C[i][j] + sum_k A[i][k] * B[k][j].
///
/// Every source is read before `dst` is written, as `dst` may
/// also be the accumulator.
pub(super) fn execute_mfma_16x16x4_f32(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<4>,
    src_a: LaneReg,
    src_b: LaneReg,
    src_c: MfmaSrcC,
) -> Result<(), EvalError> {
    const N: usize = 16;
    const K: usize = 4;
    const LANES: usize = 64;

    // Lane holding A[x][k] or B[k][x].
    let operand_lane = |x: usize, k: usize| x + N * k;

    // Lane and accumulator register holding C[i][j] or D[i][j].
    let accumulator_location = |i: usize, j: usize| {
        let lane = (i / K) * N + j;
        let reg = i % K;
        (lane, reg)
    };

    // Read all source operands before writing any destination.
    let a = read_wave(arena, registers, src_a, LANES)?;
    let b = read_wave(arena, registers, src_b, LANES)?;

    let c = match src_c {
        MfmaSrcC::Regs(regs) => regs
            .regs()
            .into_iter()
            .map(|reg| read_wave(arena, registers, reg, LANES))
            .collect::<Result<Vec<_>, _>>()?,

        MfmaSrcC::Inline(bits) => {
            let value = f32_from_bits(arena, bits).ok_or(EvalError::InvalidFloatConstant(bits))?;
            vec![vec![value; LANES]; K]
        }
    };

    // Compute D as a logical 16x16 matrix.
    let mut d = [[c[0][0]; N]; N];

    for i in 0..N {
        for j in 0..N {
            let (lane, reg) = accumulator_location(i, j);
            let mut sum = c[reg][lane];

            for k in 0..K {
                sum = arena.fma(
                    Type::Float(Width(32)),
                    a[operand_lane(i, k)],
                    b[operand_lane(j, k)],
                    sum,
                );
            }

            d[i][j] = sum;
        }
    }

    // Write results back using the MFMA accumulator layout.
    let dst_regs = dst.regs();

    for (i, row) in d.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            let (lane, reg) = accumulator_location(i, j);
            registers.write_lane_reg(lane, dst_regs[reg], value)?;
        }
    }

    Ok(())
}

/// Read `reg` as an f32 operand across the first `lanes` lanes.
/// AGPRs are interpreted as f32, just like VGPRs.
fn read_wave(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    reg: LaneReg,
    lanes: usize,
) -> Result<Vec<ExprId>, EvalError> {
    let mut values = Vec::with_capacity(lanes);

    for lane in 0..lanes {
        let value = match reg {
            LaneReg::Vgpr(reg) => registers.read_f32(arena, lane, reg)?,
            LaneReg::Agpr(reg) => {
                let value = registers.read_agpr(lane, reg)?;
                as_f32(arena, value).ok_or(EvalError::InvalidFloatAgpr { lane, reg })?
            }
        };

        values.push(value);
    }

    Ok(values)
}

/// Every source is read before `dst` is written, as `dst` may also be the accumulator.
pub(super) fn execute_mfma_32x32x16(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    format: HalfFormat,
    dst: LaneRegs<16>,
    src_a: LaneRegs<4>,
    src_b: LaneRegs<4>,
    src_c: MfmaSrcC<16>,
) -> Result<(), EvalError> {
    let a = read_half_wave(arena, registers, src_a, format)?;
    let b = read_half_wave(arena, registers, src_b, format)?;

    mfma_32x32(arena, registers, dst, &a, &b, src_c)
}

pub(super) fn execute_mfma_32x32x64_fp8(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<16>,
    src_a: [Vgpr; 8],
    src_b: [Vgpr; 8],
    src_c: MfmaSrcC<16>,
) -> Result<(), EvalError> {
    let a = read_fp8_wave(arena, registers, src_a)?;
    let b = read_fp8_wave(arena, registers, src_b)?;

    mfma_32x32(arena, registers, dst, &a, &b, src_c)
}

fn mfma_32x32<const K_PER_LANE: usize>(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<16>,
    a: &[[ExprId; K_PER_LANE]],
    b: &[[ExprId; K_PER_LANE]],
    src_c: MfmaSrcC<16>,
) -> Result<(), EvalError> {
    const N: usize = 32;
    const LANES: usize = 64;

    // Both operands use the same K permutation, so we can pair them in register order.
    let operand_location = |x: usize, k: usize| (x + N * (k / K_PER_LANE), k % K_PER_LANE);

    // Lane and accumulator register holding C[i][j] or D[i][j].
    let accumulator_location = |i: usize, j: usize| {
        let lane = j + N * ((i / 4) % 2);
        let reg = 4 * (i / 8) + i % 4;
        (lane, reg)
    };

    let c = match src_c {
        MfmaSrcC::Regs(regs) => regs
            .regs()
            .into_iter()
            .map(|reg| read_wave(arena, registers, reg, LANES))
            .collect::<Result<Vec<_>, _>>()?,
        MfmaSrcC::Inline(bits) => {
            let value = f32_from_bits(arena, bits).ok_or(EvalError::InvalidFloatConstant(bits))?;
            vec![vec![value; LANES]; 16]
        }
    };

    let mut results = Vec::with_capacity(N * N);
    for i in 0..N {
        for j in 0..N {
            let (lane, reg) = accumulator_location(i, j);
            let mut sum = c[reg][lane];
            for k in 0..(2 * K_PER_LANE) {
                let (a_lane, a_element) = operand_location(i, k);
                let (b_lane, b_element) = operand_location(j, k);
                sum = arena.fma(
                    Type::Float(Width(32)),
                    a[a_lane][a_element],
                    b[b_lane][b_element],
                    sum,
                );
            }
            results.push((lane, reg, sum));
        }
    }

    let dst_regs = dst.regs();
    for (lane, reg, value) in results {
        registers.write_lane_reg(lane, dst_regs[reg], value)?;
    }
    Ok(())
}

/// `v_mfma_f32_16x16x32_bf16`: D[i][j] = C[i][j] + sum_k A[i][k] * B[k][j], laid out as
/// `v_mfma_f32_32x32x16_bf16` lays out its operands (eight consecutive K elements per lane) and
/// as `v_mfma_f32_16x16x4_f32` its accumulator.
pub(super) fn execute_mfma_16x16x32_bf16(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<4>,
    src_a: LaneRegs<4>,
    src_b: LaneRegs<4>,
    src_c: MfmaSrcC,
) -> Result<(), EvalError> {
    let a = read_half_wave(arena, registers, src_a, HalfFormat::Bf16)?;
    let b = read_half_wave(arena, registers, src_b, HalfFormat::Bf16)?;

    mfma_16x16(arena, registers, dst, &a, &b, src_c)
}

pub(super) fn execute_mfma_scale_16x16x128_fp8(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<4>,
    src_a: [Vgpr; 8],
    src_b: [Vgpr; 8],
    src_c: MfmaSrcC,
    scales: [Vgpr; 2],
) -> Result<(), EvalError> {
    ensure_scale_1(arena, registers, scales)?;
    execute_mfma_16x16x128_fp8(arena, registers, dst, src_a, src_b, src_c)
}

pub(super) fn execute_mfma_16x16x128_fp8(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<4>,
    src_a: [Vgpr; 8],
    src_b: [Vgpr; 8],
    src_c: MfmaSrcC,
) -> Result<(), EvalError> {
    let a = read_fp8_wave(arena, registers, src_a)?;
    let b = read_fp8_wave(arena, registers, src_b)?;

    mfma_16x16(arena, registers, dst, &a, &b, src_c)
}

fn ensure_scale_1(
    arena: &ExprArena,
    registers: &WaveRegisters,
    scales: [Vgpr; 2],
) -> Result<(), EvalError> {
    const E8M0_ONE: u32 = 127;

    for lane in 0..64 {
        for reg in scales {
            let scale = registers.read_vgpr(arena, lane, reg)?;
            let scale_byte = concrete_word(arena, scale).map(|bits| bits & 0xff);

            if scale_byte != Some(E8M0_ONE) {
                todo!("Implement support for other scales");
            }
        }
    }

    Ok(())
}

fn read_fp8_wave(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    regs: [Vgpr; 8],
) -> Result<Vec<[ExprId; 32]>, EvalError> {
    let zero = arena.real(Real::zero());
    (0..64)
        .map(|lane| read_fp8_lane(arena, registers, lane, regs, zero))
        .collect()
}

fn read_fp8_lane(
    arena: &ExprArena,
    registers: &WaveRegisters,
    lane: usize,
    regs: [Vgpr; 8],
    zero: ExprId,
) -> Result<[ExprId; 32], EvalError> {
    let mut lane_values = Vec::with_capacity(32);

    for reg in regs {
        match registers.read_vgpr_word(lane, reg)? {
            Word::Fp8 {
                format: F8Format::E4m3,
                values,
            } => lane_values.extend(values),
            Word::Value(bits) if concrete_word(arena, bits) == Some(0) => {
                lane_values.extend([zero; 4]);
            }
            Word::Fp8 { .. } | Word::Bf16 { .. } | Word::Value(_) => {
                return Err(EvalError::UnsupportedInstruction);
            }
        }
    }

    Ok(lane_values.try_into().expect("8 registers of 4 FP8 values"))
}

fn mfma_16x16<const PER_LANE: usize>(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<4>,
    a: &[[ExprId; PER_LANE]],
    b: &[[ExprId; PER_LANE]],
    src_c: MfmaSrcC,
) -> Result<(), EvalError> {
    const N: usize = 16;
    const LANES: usize = 64;

    let accumulator_location = |i: usize, j: usize| (N * (i / 4) + j, i % 4);

    let c = match src_c {
        MfmaSrcC::Regs(regs) => regs
            .regs()
            .into_iter()
            .map(|reg| read_wave(arena, registers, reg, LANES))
            .collect::<Result<Vec<_>, _>>()?,
        MfmaSrcC::Inline(bits) => {
            let value = f32_from_bits(arena, bits).ok_or(EvalError::InvalidFloatConstant(bits))?;
            vec![vec![value; LANES]; 4]
        }
    };

    let dst_regs = dst.regs();
    for i in 0..N {
        for j in 0..N {
            let (lane, reg) = accumulator_location(i, j);
            let mut sum = c[reg][lane];

            // Both matrices use the same K permutation within a wave.
            for base in (0..LANES).step_by(N) {
                for (&x, &y) in a[base + i].iter().zip(&b[base + j]) {
                    sum = arena.fma(Type::Float(Width(32)), x, y, sum);
                }
            }

            registers.write_lane_reg(lane, dst_regs[reg], sum)?;
        }
    }
    Ok(())
}

/// Each lane's eight values in four registers, low half first.
fn read_half_wave(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    regs: LaneRegs<4>,
    format: HalfFormat,
) -> Result<Vec<[ExprId; 8]>, EvalError> {
    (0..64)
        .map(|lane| {
            let mut values = [None; 8];
            for (r, reg) in regs.regs().into_iter().enumerate() {
                let [low, high] = match format {
                    HalfFormat::F16 => registers.read_f16_halves(arena, lane, reg)?,
                    HalfFormat::Bf16 => registers.read_bf16_halves(arena, lane, reg)?,
                };
                values[2 * r] = Some(low);
                values[2 * r + 1] = Some(high);
            }
            Ok(values.map(|value| value.expect("every half was read")))
        })
        .collect()
}
