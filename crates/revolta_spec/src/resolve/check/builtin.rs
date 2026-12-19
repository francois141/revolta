//! The functions the language itself defines, and the names it reserves.

use crate::core::{ReduceOp, UnaryOp};

/// A builtin, by what it does with its arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Builtin {
    /// `exp(x)`: one operation on each element.
    Unary(UnaryOp),
    /// `sum(x[k] for k)` or `sum(x, dim=1)`; `max` and `min` also take two tensors.
    Reduce(ReduceOp, Mean),
    Matmul,
    Where,
    Softmax,
    Gather,
    Cat,
}

/// Whether a reduction divides its total by its count, as `mean` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mean {
    Total,
    Average,
}

const BUILTINS: [(&str, Builtin); 16] = [
    ("exp", Builtin::Unary(UnaryOp::Exp)),
    ("log", Builtin::Unary(UnaryOp::Log)),
    ("sqrt", Builtin::Unary(UnaryOp::Sqrt)),
    ("abs", Builtin::Unary(UnaryOp::Abs)),
    ("sign", Builtin::Unary(UnaryOp::Sign)),
    ("erf", Builtin::Unary(UnaryOp::Erf)),
    ("popc", Builtin::Unary(UnaryOp::Popc)),
    ("sum", Builtin::Reduce(ReduceOp::Sum, Mean::Total)),
    ("mean", Builtin::Reduce(ReduceOp::Sum, Mean::Average)),
    ("max", Builtin::Reduce(ReduceOp::Max, Mean::Total)),
    ("min", Builtin::Reduce(ReduceOp::Min, Mean::Total)),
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

/// Whether `name` means something to the language itself, so a spec cannot bind it.
pub(in crate::resolve) fn reserved(name: &str) -> bool {
    Builtin::named(name).is_some() || matches!(name, "range" | "unwritten")
}
