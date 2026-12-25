//! Matrix core instructions, which read their operands from every lane of a wave and write
//! their result to every lane.

use revolta_expr::symbolic_full::{ExprArena, ExprId, Real, Type, Width};

use crate::ir::{LaneReg, LaneRegs, MfmaSrcC, ScaleByte, Vgpr};

use super::EvalError;
use super::wave::{WaveRegisters, concrete_word, f32_from_bits};
use super::word::Word;

mod inputs;
pub(super) use inputs::{
    execute_mfma_16x16x32_f16, execute_mfma_32x32_f16, execute_mfma_32x32x64_fp8, execute_mfma_i8,
    execute_mfma_scale_32x32x64_fp8,
};

const F32: Type = Type::Float(Width(32));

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
        values.push(registers.read_lane_f32(arena, lane, reg)?);
    }

    Ok(values)
}

fn read_accumulator32(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    src_c: MfmaSrcC<16>,
) -> Result<Vec<Vec<ExprId>>, EvalError> {
    const LANES: usize = 64;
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
    Ok(c)
}

/// `v_mfma_f32_32x32x16_bf16`: D[i][j] = C[i][j] + sum_k A[i][k] * B[k][j], with bf16 `A` and
/// `B`, whose halves are exact reals, and f32 `C` and `D`.
///
/// Every source is read before `dst` is written, as `dst` may also be the accumulator.
pub(super) fn execute_mfma_32x32x16_bf16(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<16>,
    src_a: LaneRegs<4>,
    src_b: LaneRegs<4>,
    src_c: MfmaSrcC<16>,
) -> Result<(), EvalError> {
    const N: usize = 32;
    const K: usize = 16;
    const LANES: usize = 64;
    // Each lane holds eight consecutive K elements, two per register.
    const K_PER_LANE: usize = 8;

    // Lane and element index holding A[x][k] or B[k][x].
    let operand_location = |x: usize, k: usize| (x + N * (k / K_PER_LANE), k % K_PER_LANE);

    // Lane and accumulator register holding C[i][j] or D[i][j].
    let accumulator_location = |i: usize, j: usize| {
        let lane = j + N * ((i / 4) % 2);
        let reg = 4 * (i / 8) + i % 4;
        (lane, reg)
    };

    let a: Vec<[ExprId; 8]> = read_bf16_wave(arena, registers, src_a, LANES)?;
    let b: Vec<[ExprId; 8]> = read_bf16_wave(arena, registers, src_b, LANES)?;
    let c = read_accumulator32(arena, registers, src_c)?;

    let mut results = Vec::with_capacity(N * N);
    for i in 0..N {
        for j in 0..N {
            let (lane, reg) = accumulator_location(i, j);
            let mut sum = c[reg][lane];
            for k in 0..K {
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
    let a: Vec<[ExprId; 8]> = read_bf16_wave(arena, registers, src_a, 64)?;
    let b: Vec<[ExprId; 8]> = read_bf16_wave(arena, registers, src_b, 64)?;
    mfma_16x16(arena, registers, dst, &a, &b, src_c)
}

/// `v_mfma_f32_16x16x16_bf16`: D[i][j] = C[i][j] + sum_k A[i][k] * B[k][j], with four
/// consecutive K elements per lane and `v_mfma_f32_16x16x4_f32`'s accumulator layout.
pub(super) fn execute_mfma_16x16x16_bf16(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<4>,
    src_a: LaneRegs<2>,
    src_b: LaneRegs<2>,
    src_c: MfmaSrcC,
) -> Result<(), EvalError> {
    let a: Vec<[ExprId; 4]> = read_bf16_wave(arena, registers, src_a, 64)?;
    let b: Vec<[ExprId; 4]> = read_bf16_wave(arena, registers, src_b, 64)?;
    mfma_16x16(arena, registers, dst, &a, &b, src_c)
}

/// `v_mfma_f32_16x16x32_fp8_fp8`: D[i][j] = C[i][j] + sum_k A[i][k] * B[k][j] over E4M3 `A` and
/// `B`, with eight consecutive K elements per lane and `v_mfma_f32_16x16x4_f32`'s accumulator
/// layout.
pub(super) fn execute_mfma_16x16x32_fp8(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<4>,
    src_a: [Vgpr; 2],
    src_b: [Vgpr; 2],
    src_c: MfmaSrcC,
) -> Result<(), EvalError> {
    let a: Vec<[ExprId; 8]> = read_fp8_wave(arena, registers, src_a)?;
    let b: Vec<[ExprId; 8]> = read_fp8_wave(arena, registers, src_b)?;
    mfma_16x16(arena, registers, dst, &a, &b, src_c)
}

/// `v_mfma_scale_f32_16x16x128_f8f6f4` on E4M3 sources: D[i][j] = C[i][j] plus, for each of the
/// four 32-element K blocks, A[i][block] . B[block][j] times the E8M0 scales lanes
/// `i + 16 * block` and `j + 16 * block` hold in their selected scale bytes. An 8-bit operand's
/// lane `l` holds K from `16 * (l / 16)` in its first four registers and from
/// `64 + 16 * (l / 16)` in its last four, sixteen each.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_mfma_scale_16x16x128_fp8(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<4>,
    src_a: [Vgpr; 8],
    src_b: [Vgpr; 8],
    src_c: MfmaSrcC,
    scales: [Vgpr; 2],
    scale_bytes: [ScaleByte; 2],
) -> Result<(), EvalError> {
    let scale_a = read_e8m0_scales(arena, registers, scales[0], scale_bytes[0])?;
    let scale_b = read_e8m0_scales(arena, registers, scales[1], scale_bytes[1])?;
    let a = read_fp8_wave::<8, 32>(arena, registers, src_a)?;
    let b = read_fp8_wave::<8, 32>(arena, registers, src_b)?;

    const N: usize = 16;
    const HALF: usize = 16;
    let accumulator_location = |i: usize, j: usize| (N * (i / 4) + j, i % 4);
    let c = read_accumulator(arena, registers, src_c)?;
    let one = arena.real(Real::one());

    let dst_regs = dst.regs();
    for i in 0..N {
        for j in 0..N {
            let (lane, reg) = accumulator_location(i, j);
            let mut sum = c[reg][lane];
            for block in 0..4 {
                let half = block / 2;
                let first_group = 2 * (block % 2);
                let terms = (first_group..first_group + 2).flat_map(|group| {
                    let elements = half * HALF..(half + 1) * HALF;
                    a[N * group + i][elements.clone()]
                        .iter()
                        .zip(&b[N * group + j][elements])
                });
                let scale = arena.mul(F32, scale_a[i + N * block], scale_b[j + N * block]);
                if [scale_a[i + N * block], scale_b[j + N * block]] == [one, one] {
                    for (&x, &y) in terms {
                        sum = arena.fma(F32, x, y, sum);
                    }
                } else {
                    let mut dot = arena.real(Real::zero());
                    for (&x, &y) in terms {
                        dot = arena.fma(F32, x, y, dot);
                    }
                    sum = arena.fma(F32, dot, scale, sum);
                }
            }
            registers.write_lane_reg(lane, dst_regs[reg], sum)?;
        }
    }
    Ok(())
}

/// `v_mfma_f32_16x16x128_f8f6f4` on E4M3 sources, which `v_mfma_scale_f32_16x16x128_f8f6f4`
/// computes with unit scales.
pub(super) fn execute_mfma_16x16x128_fp8(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    dst: LaneRegs<4>,
    src_a: [Vgpr; 8],
    src_b: [Vgpr; 8],
    src_c: MfmaSrcC,
) -> Result<(), EvalError> {
    let a: Vec<[ExprId; 32]> = read_fp8_wave(arena, registers, src_a)?;
    let b: Vec<[ExprId; 32]> = read_fp8_wave(arena, registers, src_b)?;
    mfma_16x16(arena, registers, dst, &a, &b, src_c)
}

/// Default OPSEL selects each scale register's low E8M0 byte. Only unit scales are modeled.
fn require_unit_scales(
    arena: &ExprArena,
    registers: &WaveRegisters,
    scales: [Vgpr; 2],
) -> Result<(), EvalError> {
    for lane in 0..64 {
        for reg in scales {
            let scale = registers.read_vgpr(arena, lane, reg)?;
            if concrete_word(arena, scale).map(|bits| bits & 0xff) != Some(127) {
                return Err(EvalError::UnsupportedInstruction);
            }
        }
    }
    Ok(())
}

/// Each lane's E8M0 scale in byte `byte` of `reg`: the power of two a concrete byte encodes,
/// `2^(e - 127)`. The NaN encoding `0xff` and symbolic bytes are outside the model.
fn read_e8m0_scales(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    reg: Vgpr,
    byte: ScaleByte,
) -> Result<Vec<ExprId>, EvalError> {
    let one = arena.real(Real::one());
    (0..64)
        .map(|lane| match registers.read_vgpr_word(lane, reg)? {
            Word::Value(value) => {
                let bits = concrete_word(arena, value).ok_or(EvalError::SymbolicWord { lane })?;
                match (bits >> (8 * byte.index())) & 0xff {
                    127 => Ok(one),
                    0xff => Err(EvalError::UnsupportedInstruction),
                    exponent => Ok(arena.real(
                        Real::from_f64(f64::powi(2.0, exponent as i32 - 127))
                            .expect("a power of two is not a NaN"),
                    )),
                }
            }
            Word::I8(_)
            | Word::I32Dot { .. }
            | Word::Signs(_)
            | Word::E4m3(_)
            | Word::Bf16 { .. } => Err(EvalError::UnsupportedInstruction),
        })
        .collect()
}

/// Each accumulator register of `src_c` over every lane, or its inline constant.
fn read_accumulator(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    src_c: MfmaSrcC,
) -> Result<Vec<Vec<ExprId>>, EvalError> {
    match src_c {
        MfmaSrcC::Regs(regs) => regs
            .regs()
            .into_iter()
            .map(|reg| read_wave(arena, registers, reg, 64))
            .collect(),
        MfmaSrcC::Inline(bits) => {
            let value = f32_from_bits(arena, bits).ok_or(EvalError::InvalidFloatConstant(bits))?;
            Ok(vec![vec![value; 64]; 4])
        }
    }
}

/// Each lane's `E` E4M3 values in `R` registers, lowest byte first: an E4M3 word's reals, or
/// the reals a concrete word's bytes encode.
fn read_fp8_wave<const R: usize, const E: usize>(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    regs: [Vgpr; R],
) -> Result<Vec<[ExprId; E]>, EvalError> {
    const { assert!(E == 4 * R) };
    (0..64)
        .map(|lane| {
            let mut values = [None; R];
            for (word, reg) in values.iter_mut().zip(regs) {
                let bytes = registers.read_vgpr_word(lane, reg)?.e4m3_bytes(arena);
                *word = Some(bytes.ok_or(EvalError::NotE4m3 { lane })?);
            }
            Ok(std::array::from_fn(|i| {
                values[i / 4].expect("every word was read")[i % 4]
            }))
        })
        .collect()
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
    let c = read_accumulator(arena, registers, src_c)?;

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

/// Each lane's `E` bf16 values in `R` registers, low half first.
fn read_bf16_wave<const R: usize, const E: usize>(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    regs: LaneRegs<R>,
    lanes: usize,
) -> Result<Vec<[ExprId; E]>, EvalError> {
    const { assert!(E == 2 * R) };
    (0..lanes)
        .map(|lane| {
            let mut values = [None; E];
            for (r, reg) in regs.regs().into_iter().enumerate() {
                let [low, high] = registers.read_bf16_halves(arena, lane, reg)?;
                values[2 * r] = Some(low);
                values[2 * r + 1] = Some(high);
            }
            Ok(values.map(|value| value.expect("every half was read")))
        })
        .collect()
}
