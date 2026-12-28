use revolta_expr::arithmetic::encoding::{FloatFormat, HalfFormat};
use revolta_expr::symbolic_full::Real;

use super::{
    Encoding, Operand, UNKNOWN_OPCODE, first_source, is_inline, single_vgpr, vop3_from_src0,
    vop3_src, word,
};
use crate::ir::{LoweredInstr, Vop3Src};

enum Form {
    Dot(HalfFormat),
    DotC(HalfFormat),
}

fn decode(name: &str) -> Result<Form, &'static str> {
    use Form::{Dot, DotC};
    use HalfFormat::{Bf16, F16};

    Ok(match name {
        "v_dot2_f32_f16" => Dot(F16),
        "v_dot2_f32_bf16" => Dot(Bf16),
        "v_dot2c_f32_f16" => DotC(F16),
        "v_dot2c_f32_bf16" => DotC(Bf16),
        _ => return Err(UNKNOWN_OPCODE),
    })
}

pub(super) fn lower_dot(opcode: &str, operands: &[Operand]) -> Result<LoweredInstr, &'static str> {
    let (form, encoding) = match opcode.rsplit_once('_') {
        Some((name, "e32")) => (decode(name)?, Encoding::E32),
        Some((name, "e64")) => (decode(name)?, Encoding::E64),
        _ => return Err(UNKNOWN_OPCODE),
    };

    let [dst, a, b, rest @ ..] = operands else {
        return Err("expected a destination and two packed sources");
    };

    let dst = single_vgpr(dst)?;

    let (format, acc) = match (form, encoding, rest) {
        (Form::Dot(_), Encoding::E32, _) => return Err("expected a 64-bit DOT encoding"),
        (Form::Dot(format), Encoding::E64, [acc]) => (format, accumulator_source(acc)?),
        (Form::DotC(format), _, []) => (format, Vop3Src::Vgpr(dst)),
        _ => return Err("unsupported operand count"),
    };

    let a = packed_source(format, a, encoding)?;
    let b = match encoding {
        Encoding::E32 => Vop3Src::Vgpr(single_vgpr(b)?),
        Encoding::E64 => packed_source(format, b, encoding)?,
    };

    let mut scalars = [a, b, acc].into_iter().filter_map(|src| match src {
        Vop3Src::Sgpr(reg) => Some(reg),
        _ => None,
    });

    if let Some(first) = scalars.next()
        && scalars.any(|reg| reg != first)
    {
        return Err("expected at most one distinct SGPR source");
    }

    Ok(LoweredInstr::Dot {
        format,
        dst,
        srcs: [a, b],
        acc,
    })
}

fn accumulator_source(src: &Operand) -> Result<Vop3Src, &'static str> {
    if let Some(bits) = word(src).filter(|&bits| is_inline(bits)) {
        return Ok(Vop3Src::Inline(bits));
    }

    vop3_src(src).ok_or("expected a VGPR, an SGPR or an inline constant")
}

fn packed_source(
    format: HalfFormat,
    src: &Operand,
    encoding: Encoding,
) -> Result<Vop3Src, &'static str> {
    if let Operand::InlineFloat(bits) = src {
        let value =
            Real::from_f64(f64::from(f32::from_bits(*bits))).map_err(|_| "invalid float")?;
        let bits = FloatFormat::from(format)
            .encode(&value)
            .ok_or("invalid inline float")?;
        return Ok(Vop3Src::Inline(bits as u32));
    }

    if matches!(encoding, Encoding::E32) {
        return first_source(src).map(vop3_from_src0);
    }

    if let Some(bits) = word(src).filter(|&bits| is_inline_half(bits, format.into())) {
        return Ok(Vop3Src::Inline(bits));
    }

    vop3_src(src).ok_or("expected a register or inline packed constant")
}

fn is_inline_half(bits: u32, format: FloatFormat) -> bool {
    bits <= u16::MAX as u32
        && format
            .decode(u64::from(bits))
            .is_some_and(|v| matches!(v.abs(), 0.5 | 1.0 | 2.0 | 4.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::ast::RegFile;

    fn reg(file: RegFile, index: u32) -> Operand {
        Operand::Reg {
            file,
            first: index,
            last: index,
        }
    }

    #[test]
    fn dotc_uses_the_old_destination_as_accumulator() {
        let [dst, a, b] = [0, 1, 2].map(|i| reg(RegFile::Vector, i));
        let explicit = [dst.clone(), a.clone(), b.clone(), dst.clone()];
        let implicit = [dst, a, b];

        for (dot, dotc) in [
            ("v_dot2_f32_f16", "v_dot2c_f32_f16"),
            ("v_dot2_f32_bf16", "v_dot2c_f32_bf16"),
        ] {
            let expected = lower_dot(&format!("{dot}_e64"), &explicit).unwrap();
            for encoding in ["e32", "e64"] {
                let opcode = format!("{dotc}_{encoding}");
                assert_eq!(lower_dot(&opcode, &implicit).unwrap(), expected, "{opcode}");
            }
        }
    }

    #[test]
    fn packed_inline_floats_use_the_source_format() {
        use HalfFormat::{Bf16, F16};

        for (format, bits) in [(F16, 0x3c00), (Bf16, 0x3f80)] {
            let one = Operand::InlineFloat(1.0_f32.to_bits());
            let raw = Operand::Imm(bits.into());

            for operand in [one, raw] {
                let src = packed_source(format, &operand, Encoding::E64).unwrap();
                assert_eq!(src, Vop3Src::Inline(bits));
            }
        }
    }

    #[test]
    fn dot_rejects_unavailable_encodings_and_sources() {
        let [dst, a, b] = [0, 1, 2].map(|i| reg(RegFile::Vector, i));
        let [s0, s1] = [0, 1].map(|i| reg(RegFile::Scalar, i));

        let args = [dst.clone(), a.clone(), b, Operand::Imm(0)];
        assert_eq!(
            lower_dot("v_dot2_f32_f16_e32", &args),
            Err("expected a 64-bit DOT encoding")
        );

        assert_eq!(
            lower_dot("v_dot2c_f32_bf16_e32", &[dst.clone(), a, s0.clone()]),
            Err("expected one VGPR")
        );
        assert_eq!(
            lower_dot("v_dot2c_f32_f16_e64", &[dst, s0, s1]),
            Err("expected at most one distinct SGPR source")
        );
    }
}
