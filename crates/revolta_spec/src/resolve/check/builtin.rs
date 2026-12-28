//! The functions the language itself defines, and the names it reserves.

use crate::core::{BinaryOp, ReduceOp, UnaryOp};
use crate::error::{ErrorKind, SpecError};
use crate::syntax::ast::Ident;

/// A builtin, by what it does with its arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Builtin {
    /// `exp(x)`: one operation on each element.
    Unary(UnaryOp),
    /// `sum(x[k] for k)` or `sum(x, dim=1)`; `max` and `min` also take two tensors.
    Reduce(Reducer),
    Matmul,
    Where,
    Softmax,
    Gather,
    Cat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Reducer {
    Sum,
    Mean,
    Max,
    Min,
}

impl Reducer {
    /// How the terms combine; a `mean` is their sum, then divided by their count.
    pub(super) fn op(self) -> ReduceOp {
        match self {
            Self::Sum | Self::Mean => ReduceOp::Sum,
            Self::Max => ReduceOp::Max,
            Self::Min => ReduceOp::Min,
        }
    }

    /// The operation `max(a, b)` or `min(a, b)` applies to two tensors.
    pub(super) fn pairwise(self) -> Option<BinaryOp> {
        match self {
            Self::Sum | Self::Mean => None,
            Self::Max => Some(BinaryOp::Max),
            Self::Min => Some(BinaryOp::Min),
        }
    }
}

const BUILTINS: [(&str, Builtin); 16] = [
    ("exp", Builtin::Unary(UnaryOp::Exp)),
    ("log", Builtin::Unary(UnaryOp::Log)),
    ("sqrt", Builtin::Unary(UnaryOp::Sqrt)),
    ("abs", Builtin::Unary(UnaryOp::Abs)),
    ("sign", Builtin::Unary(UnaryOp::Sign)),
    ("erf", Builtin::Unary(UnaryOp::Erf)),
    ("popc", Builtin::Unary(UnaryOp::Popc)),
    ("sum", Builtin::Reduce(Reducer::Sum)),
    ("mean", Builtin::Reduce(Reducer::Mean)),
    ("max", Builtin::Reduce(Reducer::Max)),
    ("min", Builtin::Reduce(Reducer::Min)),
    ("matmul", Builtin::Matmul),
    ("where", Builtin::Where),
    ("softmax", Builtin::Softmax),
    ("gather", Builtin::Gather),
    ("cat", Builtin::Cat),
];

impl Builtin {
    pub(super) fn named(name: &str) -> Option<Self> {
        BUILTINS
            .into_iter()
            .find_map(|(builtin, meaning)| (builtin == name).then_some(meaning))
    }
}

/// Whether `name` means something to the language itself.
pub(super) fn reserved(name: &str) -> bool {
    Builtin::named(name).is_some() || matches!(name, "range" | "unwritten")
}

/// Checks that `name` is not reserved, so a spec can bind it.
pub(in crate::resolve) fn bindable(name: &Ident) -> Result<(), SpecError> {
    if reserved(&name.name) {
        let kind = ErrorKind::ReservedName(name.name.clone());
        return Err(SpecError::at(name.span, kind));
    }
    Ok(())
}
