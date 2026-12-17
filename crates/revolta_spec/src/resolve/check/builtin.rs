//! The functions the language itself defines, and the names it reserves.

use crate::core::{ReduceOp, UnaryOp};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Builtin {
    Exp,
    Log,
    Sqrt,
    Abs,
    Sign,
    Erf,
    Popc,
    Sum,
    Mean,
    Max,
    Min,
    Matmul,
    Where,
    Softmax,
    Gather,
    Cat,
}

const BUILTINS: [Builtin; 16] = [
    Builtin::Exp,
    Builtin::Log,
    Builtin::Sqrt,
    Builtin::Abs,
    Builtin::Sign,
    Builtin::Erf,
    Builtin::Popc,
    Builtin::Sum,
    Builtin::Mean,
    Builtin::Max,
    Builtin::Min,
    Builtin::Matmul,
    Builtin::Where,
    Builtin::Softmax,
    Builtin::Gather,
    Builtin::Cat,
];

/// Whether a reduction divides its total by its count, as `mean` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mean {
    Total,
    Average,
}

impl Builtin {
    pub(super) fn named(name: &str) -> Option<Self> {
        BUILTINS.into_iter().find(|builtin| builtin.name() == name)
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sqrt => "sqrt",
            Self::Abs => "abs",
            Self::Sign => "sign",
            Self::Erf => "erf",
            Self::Popc => "popc",
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Max => "max",
            Self::Min => "min",
            Self::Matmul => "matmul",
            Self::Where => "where",
            Self::Softmax => "softmax",
            Self::Gather => "gather",
            Self::Cat => "cat",
        }
    }

    /// The reduction this builtin performs over a `for` clause or `dim=`, if any.
    pub(super) fn reduction(self) -> Option<(ReduceOp, Mean)> {
        match self {
            Self::Sum => Some((ReduceOp::Sum, Mean::Total)),
            Self::Mean => Some((ReduceOp::Sum, Mean::Average)),
            Self::Max => Some((ReduceOp::Max, Mean::Total)),
            Self::Min => Some((ReduceOp::Min, Mean::Total)),
            Self::Exp
            | Self::Log
            | Self::Sqrt
            | Self::Abs
            | Self::Sign
            | Self::Erf
            | Self::Popc
            | Self::Matmul
            | Self::Where
            | Self::Softmax
            | Self::Gather
            | Self::Cat => None,
        }
    }

    /// The elementwise operation a one-argument builtin applies.
    pub(super) fn unary(self) -> Option<UnaryOp> {
        match self {
            Self::Exp => Some(UnaryOp::Exp),
            Self::Log => Some(UnaryOp::Log),
            Self::Sqrt => Some(UnaryOp::Sqrt),
            Self::Abs => Some(UnaryOp::Abs),
            Self::Sign => Some(UnaryOp::Sign),
            Self::Erf => Some(UnaryOp::Erf),
            Self::Popc => Some(UnaryOp::Popc),
            Self::Sum
            | Self::Mean
            | Self::Max
            | Self::Min
            | Self::Matmul
            | Self::Where
            | Self::Softmax
            | Self::Gather
            | Self::Cat => None,
        }
    }
}

/// Whether `name` means something to the language itself, so a spec cannot bind it.
pub(in crate::resolve) fn reserved(name: &str) -> bool {
    Builtin::named(name).is_some() || matches!(name, "range" | "unwritten")
}
