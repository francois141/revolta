use revolta_expr::arithmetic::encoding::HalfFormat;
use revolta_expr::symbolic_full::{ExprArena, ExprId, Type, Width};

use super::EvalError;
use super::wave::WaveRegisters;
use super::word::Word;
use crate::ir::Vop3Src;

const F32: Type = Type::Float(Width(32));

pub(super) fn evaluate_dot(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    lane: usize,
    format: HalfFormat,
    [a, b]: [Vop3Src; 2],
    acc: Vop3Src,
) -> Result<ExprId, EvalError> {
    let a = read_pair(arena, registers, lane, a, format)?;
    let b = read_pair(arena, registers, lane, b, format)?;

    let acc = registers.read_f32_src(arena, lane, acc)?;

    let low = arena.fma(F32, a[0], b[0], acc);
    Ok(arena.fma(F32, a[1], b[1], low))
}

fn read_pair(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    lane: usize,
    src: Vop3Src,
    format: HalfFormat,
) -> Result<[ExprId; 2], EvalError> {
    let word = match src {
        Vop3Src::Vgpr(reg) => registers.read_vgpr_word(lane, reg)?,
        Vop3Src::Sgpr(_) | Vop3Src::Inline(_) => Word::Value(registers.read_src(arena, lane, src)?),
        Vop3Src::VccHalf(_) => return Err(EvalError::UnsupportedInstruction),
    };

    word.float_halves(arena, format)
        .ok_or(EvalError::UnsupportedInstruction)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Vgpr;
    use revolta_expr::symbolic_full::ExprNode;

    #[test]
    fn both_products_accumulate_in_f32_in_the_full_ir() {
        let mut arena = ExprArena::new();
        let mut registers = WaveRegisters::default();
        let [x, y, acc] = std::array::from_fn(|_| arena.symbol());
        let pair = Word::pack_f16(&mut arena, x, y);
        registers.write_vgpr_word(0, Vgpr(1), pair).unwrap();
        registers.write_vgpr(0, Vgpr(2), acc).unwrap();

        let result = evaluate_dot(
            &mut arena,
            &registers,
            0,
            HalfFormat::F16,
            [Vop3Src::Vgpr(Vgpr(1)); 2],
            Vop3Src::Vgpr(Vgpr(2)),
        )
        .unwrap();

        let ExprNode::Fma(_, _, low) = *arena.node(result) else {
            panic!("expected an FMA for the high halves");
        };

        assert_eq!(arena.node(low), &ExprNode::Fma(x, x, acc));
        assert_eq!(arena.node(result), &ExprNode::Fma(y, y, low));
        assert_eq!(arena.ty(low), Some(Type::Float(Width(32))));
        assert_eq!(arena.ty(result), Some(Type::Float(Width(32))));
    }
}
