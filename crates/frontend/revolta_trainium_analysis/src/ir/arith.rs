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

/// The bitwise operations of `nki.language` on two's-complement integers; `right_shift`
/// is arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegerOp {
    BitwiseAnd,
    BitwiseOr,
    LeftShift,
    RightShift,
}

impl IntegerOp {
    pub const ALL: [Self; 4] = [
        Self::BitwiseAnd,
        Self::BitwiseOr,
        Self::LeftShift,
        Self::RightShift,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::BitwiseAnd => "bitwise_and",
            Self::BitwiseOr => "bitwise_or",
            Self::LeftShift => "left_shift",
            Self::RightShift => "right_shift",
        }
    }

    /// Its value on two integers, if it has one.
    pub fn apply(self, a: i64, b: i64) -> Option<i64> {
        match self {
            Self::BitwiseAnd => Some(a & b),
            Self::BitwiseOr => Some(a | b),
            Self::LeftShift => u32::try_from(b).ok().and_then(|b| a.checked_shl(b)),
            Self::RightShift => u32::try_from(b).ok().and_then(|b| a.checked_shr(b)),
        }
    }
}

/// The logical operations of `nki.language`: each operand true where nonzero, the result 1
/// or 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicalOp {
    And,
    Or,
    Xor,
}

impl LogicalOp {
    pub const ALL: [Self; 3] = [Self::And, Self::Or, Self::Xor];

    pub fn name(self) -> &'static str {
        match self {
            Self::And => "logical_and",
            Self::Or => "logical_or",
            Self::Xor => "logical_xor",
        }
    }

    pub fn holds(self, a: bool, b: bool) -> bool {
        match self {
            Self::And => a && b,
            Self::Or => a || b,
            Self::Xor => a != b,
        }
    }
}

/// An op of an elementwise instruction. Only an `ArithOp` can also fold a reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementOp {
    Arith(ArithOp),
    /// 1 where the comparison holds, else 0.
    Compare(Comparison),
    Integer(IntegerOp),
    /// 1 where the logical op holds of the operands' truth, else 0.
    Logical(LogicalOp),
}

impl ElementOp {
    /// Its `nki.language` member.
    pub fn name(self) -> &'static str {
        match self {
            Self::Arith(op) => op.name(),
            Self::Compare(comparison) => comparison.name(),
            Self::Integer(op) => op.name(),
            Self::Logical(op) => op.name(),
        }
    }
}

impl From<ArithOp> for ElementOp {
    fn from(op: ArithOp) -> Self {
        Self::Arith(op)
    }
}
