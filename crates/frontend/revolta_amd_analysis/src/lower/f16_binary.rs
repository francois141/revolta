use super::{Encoding, Operand, single_vgpr, vgpr};
use crate::ir::{F16BinOp, F16Mode, F16Source, LoweredInstr};

pub(super) fn decode(opcode: &str) -> Option<(F16BinOp, F16Mode, Encoding)> {
    let (name, encoding) = match opcode.rsplit_once('_')? {
        (name, "e32") => (name, Encoding::E32),
        (name, "e64") => (name, Encoding::E64),
        _ => return None,
    };

    let name = name.strip_prefix("v_")?.strip_suffix("_f16")?;
    let (mode, operation) = match name.strip_prefix("pk_") {
        Some(op) => (F16Mode::Packed, op),
        None => (F16Mode::Scalar, name),
    };

    let op = match operation {
        "add" => F16BinOp::Add,
        "mul" => F16BinOp::Mul,
        "min" => F16BinOp::Min,
        "max" => F16BinOp::Max,
        _ => return None,
    };

    Some((op, mode, encoding))
}

pub(super) fn lower(
    op: F16BinOp,
    mode: F16Mode,
    encoding: Encoding,
    operands: &[Operand],
) -> Result<LoweredInstr, &'static str> {
    let [dst, a, b] = operands else {
        return Err("expected a destination and two FP16 sources without modifiers");
    };

    let a = source(a)?;
    let b = source(b)?;

    if let Encoding::E32 = encoding {
        if mode == F16Mode::Packed {
            return Err("packed FP16 requires the 64-bit encoding");
        }
        if !matches!(b, F16Source::Vgpr(_)) {
            return Err("expected one VGPR");
        }
    }

    Ok(LoweredInstr::F16Binary {
        op,
        mode,
        dst: single_vgpr(dst)?,
        srcs: [a, b],
    })
}

fn source(operand: &Operand) -> Result<F16Source, &'static str> {
    match operand {
        Operand::Imm(0) => Ok(F16Source::Zero),
        _ => vgpr(operand)
            .map(F16Source::Vgpr)
            .ok_or("expected a VGPR or zero as an FP16 source"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::ast::{Instruction, RegFile};
    use crate::ir::Vgpr;
    use crate::lower::lower_instruction;

    fn reg(index: u32) -> Operand {
        Operand::Reg {
            file: RegFile::Vector,
            first: index,
            last: index,
        }
    }

    fn instruction(opcode: &str, operands: Vec<Operand>) -> Result<LoweredInstr, &'static str> {
        let instruction = Instruction {
            opcode: opcode.into(),
            operands,
        };
        lower_instruction(&instruction, &Default::default())
    }

    #[test]
    fn all_eight_mnemonics_keep_their_operation_and_mode() {
        for (name, op) in [
            ("add", F16BinOp::Add),
            ("mul", F16BinOp::Mul),
            ("min", F16BinOp::Min),
            ("max", F16BinOp::Max),
        ] {
            for (prefix, mode) in [("v_", F16Mode::Scalar), ("v_pk_", F16Mode::Packed)] {
                let opcode = format!("{prefix}{name}_f16");
                let lowered = instruction(&opcode, vec![reg(0), reg(1), reg(2)]).unwrap();
                assert_eq!(lowered.name(), opcode);
                assert_eq!(
                    lowered,
                    LoweredInstr::F16Binary {
                        op,
                        mode,
                        dst: Vgpr(0),
                        srcs: [F16Source::Vgpr(Vgpr(1)), F16Source::Vgpr(Vgpr(2))],
                    }
                );
            }
        }
    }

    #[test]
    fn e32_accepts_zero_as_first_source() {
        let operands = vec![reg(0), Operand::Imm(0), reg(1)];
        let lowered = instruction("v_max_f16_e32", operands).unwrap();
        assert!(matches!(
            lowered,
            LoweredInstr::F16Binary {
                srcs: [F16Source::Zero, F16Source::Vgpr(Vgpr(1))],
                ..
            }
        ));
    }

    #[test]
    fn zero_as_second_source_requires_e64() {
        let operands = vec![reg(0), reg(1), Operand::Imm(0)];
        let implicit = instruction("v_max_f16", operands.clone()).unwrap();
        let explicit = instruction("v_max_f16_e64", operands.clone()).unwrap();
        assert_eq!(implicit, explicit);
        assert!(matches!(
            implicit,
            LoweredInstr::F16Binary {
                srcs: [F16Source::Vgpr(Vgpr(1)), F16Source::Zero],
                ..
            }
        ));

        assert_eq!(
            instruction("v_max_f16_e32", operands),
            Err("expected one VGPR")
        );
    }

    #[test]
    fn packed_operations_reject_e32_modifiers_and_nonzero_literals() {
        let mut operands = vec![reg(0), reg(1), reg(2)];
        assert_eq!(
            instruction("v_pk_add_f16_e32", operands.clone()),
            Err("packed FP16 requires the 64-bit encoding")
        );

        operands.push(Operand::OpSel(vec![false, false]));
        assert_eq!(
            instruction("v_pk_add_f16", operands),
            Err("expected a destination and two FP16 sources without modifiers")
        );
        assert_eq!(
            instruction("v_pk_mul_f16", vec![reg(0), reg(1), Operand::Imm(1)]),
            Err("expected a VGPR or zero as an FP16 source")
        );
    }
}
