use super::{Operand, single_vgpr, validate_at_most_one_sgpr_source, vop3_src};
use crate::ir::{LoweredInstr, MixSource, WordHalf};

pub(super) fn lower_fma_mix(
    operands: &[Operand],
    output: Option<WordHalf>,
) -> Result<LoweredInstr, &'static str> {
    use Operand::{OpSel, OpSelHi};

    let [dst, _, _, _, selectors @ ..] = operands else {
        return Err("expected a destination and three mixed FMA sources");
    };

    let sources = &operands[1..4];
    validate_at_most_one_sgpr_source::<1>(sources)?;

    let default = [false; 3];
    let (high_half, is_f16) = match selectors {
        [] => (default, default),
        [OpSel(high)] => (bits(high)?, default),
        [OpSelHi(types)] => (default, bits(types)?),
        [OpSel(high), OpSelHi(types)] => (bits(high)?, bits(types)?),
        _ => return Err("expected optional op_sel followed by optional op_sel_hi"),
    };

    let source = |i: usize| {
        if !is_f16[i] {
            return vop3_src(&sources[i])
                .map(MixSource::F32)
                .ok_or("expected a register or inline f32 constant");
        }

        let half = if high_half[i] {
            WordHalf::High
        } else {
            WordHalf::Low
        };

        Ok(MixSource::F16(single_vgpr(&sources[i])?, half))
    };

    Ok(LoweredInstr::FmaMix {
        dst: single_vgpr(dst)?,
        srcs: [source(0)?, source(1)?, source(2)?],
        output,
    })
}

fn bits(selector: &[bool]) -> Result<[bool; 3], &'static str> {
    selector
        .try_into()
        .map_err(|_| "expected one selector bit per mixed FMA source")
}
