use std::collections::HashSet;

use crate::frontend::ast::{Operand as AstOperand, ScalarType};
use crate::frontend::instr::InstrKind;
use crate::frontend::lex::DottedIdent;

use crate::ir::mma::MmaShape;
use crate::ir::types::RegClass;
use crate::ir::{LoweredInstr, Operand, Predicate, WgmmaA};

use super::context::{LoweringContext, parse_scalar_type_modifier, unsupported};
use super::error::LowerResult;

const MMA: &str = "wgmma.mma_async";

pub(super) fn lower(
    ctx: &mut LoweringContext,
    kind: InstrKind,
    modifiers: &[DottedIdent],
    operands: &[AstOperand],
    predicate: Option<Predicate>,
) -> LowerResult<()> {
    let rest = match modifiers {
        [sync, aligned, rest @ ..]
            if sync.to_string() == "sync" && aligned.to_string() == "aligned" =>
        {
            rest
        }
        _ => return Err(unsupported(kind.to_string(), "expected .sync.aligned")),
    };

    let instruction = match (kind, rest, operands) {
        (InstrKind::WgmmaFence, [], []) => LoweredInstr::WgmmaFence,
        (InstrKind::WgmmaCommitGroup, [], []) => LoweredInstr::WgmmaCommitGroup,
        (InstrKind::WgmmaWaitGroup, [], [count]) => {
            let pending = match count {
                AstOperand::ImmInt(n @ 0..=7) => *n as u32,
                AstOperand::ImmUInt(n @ 0..=7) => *n as u32,
                _ => {
                    return Err(unsupported(
                        "wgmma.wait_group",
                        "expected a constant in 0..=7",
                    ));
                }
            };

            LoweredInstr::WgmmaWaitGroup { pending }
        }
        (InstrKind::WgmmaMmaAsync, _, _) => lower_mma(ctx, rest, operands)?,
        (InstrKind::WgmmaMmaAsyncSp, _, _) => {
            return Err(unsupported(kind.to_string(), "sparse WGMMA is not modeled"));
        }
        _ => {
            return Err(unsupported(
                kind.to_string(),
                "unexpected operands or modifiers",
            ));
        }
    };

    ctx.emit(instruction, predicate)
}

fn shape_and_type(modifiers: &[DottedIdent]) -> LowerResult<(u32, ScalarType)> {
    use ScalarType::{E4m3, F16, F32};

    let [shape, d, a, b] = modifiers else {
        return Err(unsupported(MMA, "expected .shape.dtype.atype.btype"));
    };

    let shape = MmaShape::parse(&shape.to_string())
        .ok_or_else(|| unsupported(MMA, format!("invalid shape .{shape}")))?;

    if shape.m != 64 || !(8..=256).contains(&shape.n) || !shape.n.is_multiple_of(8) {
        return Err(unsupported(
            MMA,
            format!("invalid dense floating-point shape .{shape}"),
        ));
    }

    let types = [d, a, b].map(parse_scalar_type_modifier);
    let ty = match (shape.k, types) {
        (16, [Some(F32), Some(F16), Some(F16)]) => F16,
        (32, [Some(F32), Some(E4m3), Some(E4m3)]) => E4m3,
        _ => return Err(unsupported(MMA, format!("unmodeled .{shape}.{d}.{a}.{b}"))),
    };

    Ok((shape.n, ty))
}

fn flag(op: &AstOperand) -> LowerResult<bool> {
    match op {
        AstOperand::ImmInt(0) | AstOperand::ImmUInt(0) => Ok(false),
        AstOperand::ImmInt(1) | AstOperand::ImmUInt(1) => Ok(true),
        _ => Err(unsupported(MMA, "expected an immediate 0 or 1")),
    }
}

fn lower_mma(
    ctx: &LoweringContext,
    modifiers: &[DottedIdent],
    operands: &[AstOperand],
) -> LowerResult<LoweredInstr> {
    const EXPECTED_OPERANDS: &str =
        "expected D, A, B, scale-d, scale-a, scale-b and transpose flags";

    let (n, ty) = shape_and_type(modifiers)?;

    let [AstOperand::Vector(d), a, b, controls @ ..] = operands else {
        return Err(unsupported(MMA, EXPECTED_OPERANDS));
    };

    let [scale_d, scale_a, scale_b, transpose @ ..] = controls else {
        return Err(unsupported(MMA, EXPECTED_OPERANDS));
    };

    if ![scale_a, scale_b]
        .iter()
        .all(|value| matches!(value, AstOperand::ImmInt(1) | AstOperand::ImmUInt(1)))
    {
        return Err(unsupported(MMA, "only unit input scales are modeled"));
    }

    if d.len() != n as usize / 2 {
        return Err(unsupported(
            MMA,
            format!("expected {} accumulator registers", n / 2),
        ));
    }

    let mut dst = Vec::with_capacity(d.len());
    let mut seen = HashSet::with_capacity(d.len());

    for op in d {
        let reg = ctx.resolve_dst_typed(op)?;

        if !matches!(reg.ty, ScalarType::F32 | ScalarType::B32) {
            return Err(unsupported(
                MMA,
                "expected .f32 or .b32 accumulator registers",
            ));
        }

        if !seen.insert(reg.reg) {
            return Err(unsupported(MMA, "repeated accumulator register"));
        }

        dst.push(reg.reg);
    }

    let descriptor = |op| {
        let reg = ctx.resolve_dst_typed(op)?;
        ctx.check_dst_type(&reg, ScalarType::U64, MMA)?;
        Ok(Operand::Reg(reg.reg))
    };

    let b_desc = descriptor(b)?;
    let a = match a {
        AstOperand::Vector(_) => {
            let regs = ctx.resolve_dst_vector(a)?;

            if regs
                .iter()
                .any(|r| r.class != RegClass::Bits32 || seen.contains(r))
            {
                return Err(unsupported(
                    MMA,
                    "A requires 32-bit registers disjoint from D",
                ));
            }

            WgmmaA::Regs(
                regs.try_into()
                    .map_err(|_| unsupported(MMA, "A requires four registers"))?,
            )
        }
        _ => WgmmaA::Desc(descriptor(a)?),
    };

    let (trans_a, trans_b) = match (ty, a, transpose) {
        (ScalarType::F16, WgmmaA::Desc(_), [x, y]) => (flag(x)?, flag(y)?),
        (ScalarType::F16, WgmmaA::Regs(_), [y]) => (false, flag(y)?),
        (ScalarType::E4m3, _, []) => (false, false),
        _ => {
            return Err(unsupported(
                MMA,
                "unexpected transpose flags for input type and layout",
            ));
        }
    };

    let enable_input_d = match scale_d {
        AstOperand::Ident(_) => {
            let reg = ctx.resolve_dst_typed(scale_d)?;
            ctx.check_dst_type(&reg, ScalarType::Pred, MMA)?;
            Operand::Reg(reg.reg)
        }
        _ => Operand::ImmI64(i64::from(flag(scale_d)?)),
    };

    Ok(LoweredInstr::WgmmaMmaAsync {
        n,
        ty,
        dst,
        a,
        b_desc,
        enable_input_d,
        trans_a,
        trans_b,
    })
}
