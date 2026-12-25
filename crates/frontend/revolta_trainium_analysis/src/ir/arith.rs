//! The binary arithmetic operations of `nki.language`: elementwise in `Arith` and
//! `TensorScalar` (`lhs op rhs`, so `subtract` is `lhs - rhs`), folded in reductions.

use super::Comparison;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArithOp {
    Add,
    Subtract,
    Multiply,
    Maximum,
    Minimum,
}

impl ArithOp {
    pub const ALL: [Self; 5] = [
        Self::Add,
        Self::Subtract,
        Self::Multiply,
        Self::Maximum,
        Self::Minimum,
    ];

    /// Its `nki.language` member: `nl.add` is `add`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "subtract",
            Self::Multiply => "multiply",
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
        }
    }
}

/// An op of an elementwise instruction. Only an `ArithOp` can also fold a reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementOp {
    Arith(ArithOp),
    /// 1 where the comparison holds, else 0.
    Compare(Comparison),
}

impl ElementOp {
    /// Its `nki.language` member.
    pub fn name(self) -> &'static str {
        match self {
            Self::Arith(op) => op.name(),
            Self::Compare(comparison) => comparison.name(),
        }
    }
}

impl From<ArithOp> for ElementOp {
    fn from(op: ArithOp) -> Self {
        Self::Arith(op)
    }
}
