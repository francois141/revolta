use super::{Operand, SdwaSel, first_source, single_vgpr, src0_from_vop3, vgprs, vop3_src};
use crate::F8Format;
use crate::ir::{LoweredInstr, Src0, WordByte, WordHalf};

pub(super) enum Form {
    Scalar(F8Format),
    Packed(F8Format),
}

pub(super) enum Encoding {
    Implicit,
    E32,
    E64,
    Sdwa,
}

pub(super) fn decode(opcode: &str) -> Option<(Form, Encoding)> {
    let opcode = opcode.strip_prefix("v_cvt_")?;

    let (name, encoding) = match opcode.rsplit_once('_') {
        Some((name, "e32")) => (name, Encoding::E32),
        Some((name, "e64")) => (name, Encoding::E64),
        Some((name, "sdwa")) => (name, Encoding::Sdwa),
        _ => (opcode, Encoding::Implicit),
    };

    let form = match name {
        "f32_fp8" => Form::Scalar(F8Format::E4m3),
        "f32_bf8" => Form::Scalar(F8Format::E5m2),
        "pk_f32_fp8" => Form::Packed(F8Format::E4m3),
        "pk_f32_bf8" => Form::Packed(F8Format::E5m2),
        _ => return None,
    };

    Some((form, encoding))
}

pub(super) fn lower(
    form: Form,
    encoding: Encoding,
    operands: &[Operand],
) -> Result<LoweredInstr, &'static str> {
    let [dst, src, modifiers @ ..] = operands else {
        return Err("expected a destination and an 8-bit float source");
    };

    let selector = match (&encoding, modifiers) {
        (Encoding::Implicit | Encoding::E32 | Encoding::E64, []) => None,
        (Encoding::Implicit | Encoding::Sdwa, [Operand::Src0Sel(sel)]) => Some(*sel),
        _ => return Err("expected a source selector only for SDWA"),
    };

    match form {
        Form::Scalar(format) => {
            let byte = match selector {
                None => WordByte::B0,
                Some(SdwaSel::Byte(byte)) => byte,
                _ => return Err("expected src0_sel:BYTE_0 through BYTE_3"),
            };

            let src = match (encoding, selector) {
                (_, Some(_)) => Src0::Vgpr(single_vgpr(src)?),
                (Encoding::E64, None) => vop3_src(src)
                    .map(src0_from_vop3)
                    .ok_or("expected a register or inline constant")?,
                _ => first_source(src)?,
            };

            Ok(LoweredInstr::CvtF32F8 {
                format,
                dst: single_vgpr(dst)?,
                src,
                byte,
            })
        }
        Form::Packed(format) => Ok(LoweredInstr::CvtPkF32F8 {
            format,
            dst: vgprs(dst).ok_or("expected a VGPR pair")?,
            src: single_vgpr(src)?,
            half: match selector {
                None | Some(SdwaSel::Word0) => WordHalf::Low,
                Some(SdwaSel::Word1) => WordHalf::High,
                _ => return Err("expected src0_sel:WORD_0 or WORD_1"),
            },
        }),
    }
}
