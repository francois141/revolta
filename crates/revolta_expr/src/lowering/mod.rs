//! Type-aware operation lowering from [`crate::symbolic_full`] to [`crate::symbolic_simplified`].

mod base2;
mod bit_delta_pattern;
mod functions;
mod prmt;
mod sign_mask;
mod word_bits;

use id_collections::IdVec;

use crate::lower::{LowerError, Lowering};
use crate::symbolic_full as full;
use crate::symbolic_simplified as simplified;

/// Lower a typed operation node in `source`, recognizing multi-node packed sign-bit extractions
/// and enforcing 32-bit widths on operations that stay uninterpreted bitwise.
pub(crate) fn lower_typed_operation(
    target: &mut simplified::ExprArena,
    source: &full::ExprArena,
    node_id: full::ExprId,
    op_type: full::Type,
    lower_child: impl Fn(full::ExprId) -> simplified::ExprId + Copy,
    lowering: Lowering,
) -> Result<simplified::ExprId, LowerError> {
    let lowered =
        match bit_delta_pattern::lower_packed_sign_bit(source, node_id, target, lower_child) {
            Some(packed_bit) => packed_bit,
            None => lower_operation(
                target,
                source.node(node_id),
                op_type,
                lower_child,
                &source.strings,
                lowering,
            )
            .expect("typed full-IR node must be an operation"),
        };

    if let Some(operation) = opaque_bitwise_op_name(target.node(lowered))
        && !is_word32(op_type)
    {
        return Err(LowerError::BitwiseWidth {
            operation,
            ty: op_type,
        });
    }

    Ok(lowered)
}

/// Lower a single operation node over pre-lowered operand children, returning `None` for atoms.
pub(crate) fn lower_operation(
    target: &mut simplified::ExprArena,
    node: &full::ExprNode,
    op_type: full::Type,
    lower_child: impl Fn(full::ExprId) -> simplified::ExprId,
    strings: &IdVec<full::StringId, String>,
    lowering: Lowering,
) -> Option<simplified::ExprId> {
    use full::ExprNode::*;
    let product = |target: &mut simplified::ExprArena, a, b| match lowering {
        Lowering::Folded => base2::lower_mul(target, lower_child(a), lower_child(b)),
        Lowering::Exact => target.mul(lower_child(a), lower_child(b)),
    };
    Some(match *node {
        IntConst(_)
        | RealConst(_)
        | BoolConst(_)
        | Symbol(_)
        | ParamSymbol(_)
        | InputElement { .. }
        | Discarded
        | Undefined => return None,

        Add(left, right) => target.add(lower_child(left), lower_child(right)),
        Sub(left, right) => target.sub(lower_child(left), lower_child(right)),
        Mul(left, right) => product(target, left, right),
        Div(left, right) => target.div(lower_child(left), lower_child(right)),
        Rem(left, right) => target.rem(lower_child(left), lower_child(right)),
        Neg(operand) => target.neg(lower_child(operand)),
        Exp(operand) => target.exp(lower_child(operand)),
        Exp2(operand) => match lowering {
            Lowering::Folded => base2::lower_exp2(target, lower_child(operand)),
            Lowering::Exact => base2::lower_exp2_exact(target, lower_child(operand)),
        },
        Log(operand) => target.log(lower_child(operand)),
        Log2(operand) => match lowering {
            Lowering::Folded => base2::lower_log2(target, lower_child(operand)),
            Lowering::Exact => base2::lower_log2_exact(target, lower_child(operand)),
        },
        Sqrt(operand) => target.sqrt(lower_child(operand)),
        Rcp(operand) => functions::lower_rcp(target, lower_child(operand)),
        Erf(operand) => target.erf(lower_child(operand)),
        Gelu(operand) => target.gelu(lower_child(operand)),
        Tanh(operand) => functions::lower_tanh(target, lower_child(operand)),
        Rsqrt(operand) => {
            let root = target.sqrt(lower_child(operand));
            functions::lower_rcp(target, root)
        }
        Sigmoid(operand) => functions::lower_sigmoid(target, lower_child(operand)),
        Median3(first, second, third) => functions::lower_median3(
            target,
            lower_child(first),
            lower_child(second),
            lower_child(third),
        ),
        Copysign(magnitude, sign) => {
            functions::lower_copysign(target, lower_child(magnitude), lower_child(sign))
        }
        Max(left, right) => target.max(lower_child(left), lower_child(right)),
        Min(left, right) => target.min(lower_child(left), lower_child(right)),
        Abs(operand) => target.abs(lower_child(operand)),
        Sign(operand) => target.sign(lower_child(operand)),
        RoundEven(operand) => target.round_even(lower_child(operand)),
        Trunc(operand) => target.trunc(lower_child(operand)),
        Floor(operand) => target.floor(lower_child(operand)),
        BitAnd(left, right) => {
            let (lowered_left, lowered_right) = (lower_child(left), lower_child(right));
            match sign_mask::masked_float_operand(
                target,
                op_type,
                lowered_left,
                lowered_right,
                full::FloatSignMask::Magnitude,
            ) {
                Some(float_operand) => target.abs(float_operand),
                None => target.bit_and(lowered_left, lowered_right),
            }
        }
        BitOr(left, right) => target.bit_or(lower_child(left), lower_child(right)),
        BitXor(left, right) => {
            let (lowered_left, lowered_right) = (lower_child(left), lower_child(right));
            match sign_mask::masked_float_operand(
                target,
                op_type,
                lowered_left,
                lowered_right,
                full::FloatSignMask::SignBit,
            ) {
                Some(float_operand) => target.neg(float_operand),
                None => target.bit_xor(lowered_left, lowered_right),
            }
        }
        BitNot(operand) => target.bit_not(lower_child(operand)),
        Popc(operand) => target.popc(lower_child(operand)),
        Shl(left, right) => target.shl(lower_child(left), lower_child(right)),
        Shr(left, right) => target.shr(lower_child(left), lower_child(right)),
        LShr(left, right) => target.lshr(lower_child(left), lower_child(right)),
        Prmt { a, b, selector } => {
            prmt::lower_prmt(target, lower_child(a), lower_child(b), selector)
        }
        Eq(left, right) => target.eq(lower_child(left), lower_child(right)),
        Ne(left, right) => target.ne(lower_child(left), lower_child(right)),
        Lt(left, right) => target.lt(lower_child(left), lower_child(right)),
        Le(left, right) => target.le(lower_child(left), lower_child(right)),
        Gt(left, right) => target.gt(lower_child(left), lower_child(right)),
        Ge(left, right) => target.ge(lower_child(left), lower_child(right)),
        And(left, right) => target.and(lower_child(left), lower_child(right)),
        Or(left, right) => target.or(lower_child(left), lower_child(right)),
        Not(operand) => target.not(lower_child(operand)),
        Select(condition, true_branch, false_branch) => target.select(
            lower_child(condition),
            lower_child(true_branch),
            lower_child(false_branch),
        ),
        ToFloat(operand) => target.to_float(lower_child(operand)),
        Fma(first, second, third) => {
            let value = product(target, first, second);
            target.add(value, lower_child(third))
        }
        SymbolicRead { array, index } => target.symbolic_read(&strings[array], lower_child(index)),
    })
}

fn opaque_bitwise_op_name(node: &simplified::ExprNode) -> Option<&'static str> {
    use simplified::ExprNode::*;
    Some(match node {
        BitAnd(..) => "and",
        BitOr(..) => "or",
        BitXor(..) => "xor",
        BitNot(_) => "not",
        Shl(..) => "shl",
        Shr(..) => "shr",
        LShr(..) => "lshr",
        Popc(_) => "popc",
        _ => return None,
    })
}

fn is_word32(op_type: full::Type) -> bool {
    matches!(
        op_type,
        full::Type::Bits(full::Width(32)) | full::Type::Int(_, full::Width(32))
    )
}

fn extract_bitfield(
    target: &mut simplified::ExprArena,
    word: simplified::ExprId,
    offset: u32,
    width: u32,
) -> simplified::ExprId {
    let shift_amount = target.int(i64::from(offset));
    let shifted_word = target.lshr(word, shift_amount);
    let bit_mask = target.int((1 << width) - 1);
    target.bit_and(shifted_word, bit_mask)
}
