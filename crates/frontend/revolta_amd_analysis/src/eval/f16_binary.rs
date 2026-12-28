use revolta_expr::arithmetic::encoding::HalfFormat;
use revolta_expr::symbolic_full::{ExprArena, ExprId, Real, Type, Width};

use super::EvalError;
use super::wave::WaveRegisters;
use super::word::Word;
use crate::ir::{F16BinOp, F16Mode, F16Source, WordHalf};

const F16: Type = Type::Float(Width(16));

pub(super) fn evaluate_f16_binary(
    arena: &mut ExprArena,
    registers: &WaveRegisters,
    lane: usize,
    op: F16BinOp,
    mode: F16Mode,
    [a, b]: [F16Source; 2],
) -> Result<Word, EvalError> {
    let mut read = |source| match source {
        F16Source::Vgpr(reg) => registers.read_vgpr_word(lane, reg),
        F16Source::Zero => Ok(Word::Value(arena.int(0))),
    };

    let (a, b) = (read(a)?, read(b)?);

    let low = evaluate_half(arena, op, a, b, WordHalf::Low)?;
    let high = match mode {
        F16Mode::Scalar => arena.real(Real::zero()),
        F16Mode::Packed => evaluate_half(arena, op, a, b, WordHalf::High)?,
    };

    Ok(Word::pack_f16(arena, low, high))
}

fn evaluate_half(
    arena: &mut ExprArena,
    op: F16BinOp,
    a: Word,
    b: Word,
    half: WordHalf,
) -> Result<ExprId, EvalError> {
    let mut read = |word: Word| {
        word.float_half(arena, HalfFormat::F16, half)
            .ok_or(EvalError::UnsupportedInstruction)
    };

    let (a, b) = (read(a)?, read(b)?);

    Ok(match op {
        F16BinOp::Add => arena.add(F16, a, b),
        F16BinOp::Mul => arena.mul(F16, a, b),
        F16BinOp::Min => arena.min(F16, a, b),
        F16BinOp::Max => arena.max(F16, a, b),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Vgpr;
    use revolta_expr::symbolic_full::ExprNode;

    #[test]
    fn scalar_and_packed_operations_build_independent_fp16_expressions() {
        let mut arena = ExprArena::new();
        let mut registers = WaveRegisters::default();
        let [a, b, c, d] = std::array::from_fn(|_| arena.symbol());

        let lhs = Word::pack_f16(&mut arena, a, b);
        let rhs = Word::pack_f16(&mut arena, c, d);

        registers.write_vgpr_word(0, Vgpr(1), lhs).unwrap();
        registers.write_vgpr_word(0, Vgpr(2), rhs).unwrap();

        let srcs = [F16Source::Vgpr(Vgpr(1)), F16Source::Vgpr(Vgpr(2))];

        for (op, expected_low, expected_high) in [
            (F16BinOp::Add, ExprNode::Add(a, c), ExprNode::Add(b, d)),
            (F16BinOp::Mul, ExprNode::Mul(a, c), ExprNode::Mul(b, d)),
            (F16BinOp::Min, ExprNode::Min(a, c), ExprNode::Min(b, d)),
            (F16BinOp::Max, ExprNode::Max(a, c), ExprNode::Max(b, d)),
        ] {
            for mode in [F16Mode::Scalar, F16Mode::Packed] {
                let word = evaluate_f16_binary(&mut arena, &registers, 0, op, mode, srcs).unwrap();
                let [low, high] = word.float_halves(&mut arena, HalfFormat::F16).unwrap();
                assert_eq!(arena.node(low), &expected_low);
                assert_eq!(arena.ty(low), Some(F16));

                match mode {
                    F16Mode::Scalar => assert_eq!(arena.as_f64(high), Some(0.0)),
                    F16Mode::Packed => {
                        assert_eq!(arena.node(high), &expected_high);
                        assert_eq!(arena.ty(high), Some(F16));
                    }
                }
            }
        }
    }

    #[test]
    fn only_packed_operations_read_the_high_half() {
        let mut arena = ExprArena::new();
        let mut registers = WaveRegisters::default();
        let nan_and_two = arena.int(0x7e00_4000);
        registers.write_vgpr(0, Vgpr(1), nan_and_two).unwrap();

        let srcs = [F16Source::Vgpr(Vgpr(1)), F16Source::Zero];
        let op = F16BinOp::Max;
        let word =
            evaluate_f16_binary(&mut arena, &registers, 0, op, F16Mode::Scalar, srcs).unwrap();
        let [low, high] = word.float_halves(&mut arena, HalfFormat::F16).unwrap();

        let ExprNode::Max(a, b) = *arena.node(low) else {
            panic!("expected max(2, 0)");
        };
        assert_eq!(arena.as_f64(a), Some(2.0));
        assert_eq!(arena.as_f64(b), Some(0.0));
        assert_eq!(arena.as_f64(high), Some(0.0));

        assert_eq!(
            evaluate_f16_binary(&mut arena, &registers, 0, op, F16Mode::Packed, srcs),
            Err(EvalError::UnsupportedInstruction)
        );
    }
}
