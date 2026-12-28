use revolta_expr::arithmetic::encoding::HalfFormat;
use revolta_expr::symbolic_full::{ExprArena, ExprId, Type, Width};

use super::EvalError;
use super::wave::WaveRegisters;
use super::word::Word;
use crate::ir::{MixSource, Vgpr, WordHalf};

pub(super) fn execute_fma_mix(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    lane: usize,
    dst: Vgpr,
    [a, b, c]: [MixSource; 3],
    output: Option<WordHalf>,
) -> Result<(), EvalError> {
    let mut read = |source| match source {
        MixSource::F32(src) => registers.read_f32_src(arena, lane, src),
        MixSource::F16(reg, half) => registers
            .read_vgpr_word(lane, reg)?
            .float_half(arena, HalfFormat::F16, half)
            .ok_or(EvalError::UnsupportedInstruction),
    };

    let (a, b, c) = (read(a)?, read(b)?, read(c)?);
    let value = arena.fma(Type::Float(Width(32)), a, b, c);

    match output {
        None => registers.write_vgpr(lane, dst, value),
        Some(half) => write_f16_half(arena, registers, lane, dst, half, value),
    }
}

fn write_f16_half(
    arena: &mut ExprArena,
    registers: &mut WaveRegisters,
    lane: usize,
    dst: Vgpr,
    half: WordHalf,
    value: ExprId,
) -> Result<(), EvalError> {
    let previous = match registers.read_vgpr_word(lane, dst) {
        Ok(word) => Some(word),
        Err(EvalError::UninitializedVgpr { .. }) => None,
        Err(error) => return Err(error),
    };

    let mut keep = |other| {
        previous
            .and_then(|word| word.float_half(arena, HalfFormat::F16, other))
            .unwrap_or_else(|| arena.undefined())
    };

    let (low, high) = match half {
        WordHalf::Low => (value, keep(WordHalf::High)),
        WordHalf::High => (keep(WordHalf::Low), value),
    };

    registers.write_vgpr_word(lane, dst, Word::pack_f16(arena, low, high))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Vop3Src;
    use revolta_expr::symbolic_full::ExprNode;

    #[test]
    fn a_partial_write_can_feed_the_next_fma_in_the_same_register() {
        let mut arena = ExprArena::new();
        let mut registers = WaveRegisters::default();

        let (src, dst) = (Vgpr(1), Vgpr(2));

        let x = arena.symbol();
        registers.write_vgpr(0, src, x).unwrap();

        let a = MixSource::F32(Vop3Src::Vgpr(src));
        let first = [a; 3];

        execute_fma_mix(
            &mut arena,
            &mut registers,
            0,
            dst,
            first,
            Some(WordHalf::High),
        )
        .unwrap();

        let [low, high] = registers.f16_pair(&mut arena, 0, dst).unwrap();
        assert!(arena.is_undefined(low));
        assert_eq!(arena.node(high), &ExprNode::Fma(x, x, x));

        let second = [a, a, MixSource::F16(dst, WordHalf::High)];
        execute_fma_mix(
            &mut arena,
            &mut registers,
            0,
            dst,
            second,
            Some(WordHalf::Low),
        )
        .unwrap();

        let [result, preserved] = registers.f16_pair(&mut arena, 0, dst).unwrap();

        assert_eq!(preserved, high);
        assert_eq!(arena.node(result), &ExprNode::Fma(x, x, high));
        assert_eq!(arena.ty(result), Some(Type::Float(Width(32))));
    }
}
