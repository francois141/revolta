//! The one error type of every stage, located in the source when the stage knows where.

use std::fmt;

use revolta_common::span::Span;
use revolta_expr::lower::LowerError;
use revolta_expr::symbolic_full::NanError;

use crate::core::{DimName, IndexVar, TensorName};

#[derive(Debug)]
pub struct SpecError {
    pub kind: ErrorKind,
    pub span: Option<Span>,
}

impl SpecError {
    pub fn at(span: Span, kind: ErrorKind) -> Self {
        Self {
            kind,
            span: Some(span),
        }
    }
}

impl From<ErrorKind> for SpecError {
    fn from(kind: ErrorKind) -> Self {
        Self { kind, span: None }
    }
}

impl From<NanError> for SpecError {
    fn from(error: NanError) -> Self {
        ErrorKind::Nan(error).into()
    }
}

impl From<LowerError> for SpecError {
    fn from(error: LowerError) -> Self {
        ErrorKind::Lower(error).into()
    }
}

#[derive(Debug)]
pub enum ErrorKind {
    // Syntax.
    UnexpectedChar(char),
    InvalidNumber(String),
    UnexpectedToken {
        expected: String,
        found: String,
    },

    // Names and shapes.
    UnknownName(String),
    DuplicateName(String),
    UnknownFunction(String),
    ArgumentCount {
        function: String,
        expected: String,
        found: usize,
    },
    UnknownKeyword {
        function: String,
        keyword: String,
    },
    MissingDefinition(TensorName),
    UsedBeforeDefinition(String),
    Unused(String),
    NotDefinable(String),
    DefinitionArity {
        tensor: TensorName,
        rank: usize,
        found: usize,
    },
    TooManySubscripts {
        rank: usize,
        found: usize,
    },
    ShapeMismatch {
        left: String,
        right: String,
    },
    InvalidAxis {
        axis: i64,
        rank: usize,
    },
    NotAnInteger(&'static str),
    UnknownRange(IndexVar),
    ConflictingRanges {
        var: IndexVar,
        first: String,
        second: String,
    },
    UnknownShape(String),
    TwoTensorSubscripts,
    InvalidPermutation(Vec<i64>),
    TransposeRank(usize),
    ComparisonOutsideWhere,
    ConditionNotComparison,
    MisplacedTuple,
    MisplacedGenerator,
    InvalidExponent,
    RecursiveFunction(String),

    // Instantiation.
    MissingDimValue(DimName),
    MissingIndices(TensorName),
    NotAnIndexTensor(String),
    IndicesLength {
        tensor: TensorName,
        expected: u64,
        found: usize,
    },
    NegativeExtent {
        tensor: TensorName,
        extent: i64,
    },
    SizeMismatch {
        left: i64,
        right: i64,
    },

    // Unfolding.
    UnwrittenInExpression {
        tensor: TensorName,
        index: u64,
    },
    IndexOutOfBounds {
        tensor: TensorName,
        index: Vec<i64>,
        shape: Vec<u64>,
    },
    NegativeRangeStart {
        var: IndexVar,
        start: i64,
    },
    DivisionByZero,
    Nan(NanError),
    Lower(LowerError),
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.kind)
    }
}

impl std::error::Error for SpecError {}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedChar(c) => write!(f, "unexpected character '{c}'"),
            Self::InvalidNumber(text) => write!(f, "invalid number '{text}'"),
            Self::UnexpectedToken { expected, found } => {
                write!(f, "expected {expected}, found {found}")
            }
            Self::UnknownName(name) => write!(f, "'{name}' is not declared or defined"),
            Self::DuplicateName(name) => write!(f, "'{name}' is declared or defined twice"),
            Self::UnknownFunction(name) => write!(f, "unknown function '{name}'"),
            Self::ArgumentCount {
                function,
                expected,
                found,
            } => write!(
                f,
                "'{function}' takes {expected} arguments, but {found} were given"
            ),
            Self::UnknownKeyword { function, keyword } => {
                write!(f, "'{function}' has no argument '{keyword}'")
            }
            Self::MissingDefinition(tensor) => {
                write!(f, "output '{tensor}' is declared but never defined")
            }
            Self::UsedBeforeDefinition(name) => {
                write!(f, "'{name}' is read before its definition")
            }
            Self::Unused(name) => write!(f, "'{name}' is never read"),
            Self::NotDefinable(name) => write!(
                f,
                "'{name}' is an input, index, dim or param, so the spec cannot define it"
            ),
            Self::DefinitionArity {
                tensor,
                rank,
                found,
            } => write!(
                f,
                "'{tensor}' has {rank} axes, but its definition names {found} variables"
            ),
            Self::TooManySubscripts { rank, found } => {
                write!(f, "{found} subscripts given for a tensor of {rank} axes")
            }
            Self::ShapeMismatch { left, right } => {
                write!(f, "shapes {left} and {right} do not match")
            }
            Self::InvalidAxis { axis, rank } => {
                write!(f, "axis {axis} does not exist in a tensor of {rank} axes")
            }
            Self::NotAnInteger(context) => write!(f, "{context} must be an integer expression"),
            Self::UnknownRange(var) => write!(
                f,
                "the range of '{var}' cannot be inferred: no subscript is '{var}' alone, so \
                 write 'for {var} in range(...)'"
            ),
            Self::ConflictingRanges { var, first, second } => write!(
                f,
                "'{var}' indexes axes of sizes {first} and {second}, so write its range \
                 with 'range(...)'"
            ),
            Self::UnknownShape(name) => write!(
                f,
                "the whole shape of '{name}' is unknown, so read it element by element"
            ),
            Self::TwoTensorSubscripts => {
                write!(
                    f,
                    "only one subscript of a tensor read can itself be a tensor"
                )
            }
            Self::InvalidPermutation(axes) => {
                write!(f, "{axes:?} is not a permutation of the tensor's axes")
            }
            Self::TransposeRank(rank) => {
                write!(f, "'.T' transposes a tensor of 2 axes, not {rank}")
            }
            Self::MisplacedTuple => write!(f, "a tuple can only list the axes of 'dim='"),
            Self::MisplacedGenerator => {
                write!(
                    f,
                    "only 'sum', 'mean', 'max' and 'min' take a 'for' generator"
                )
            }
            Self::ComparisonOutsideWhere => {
                write!(f, "a comparison can only be the condition of a 'where'")
            }
            Self::ConditionNotComparison => {
                write!(
                    f,
                    "the condition of a 'where' must be a comparison, such as 'x > 0'"
                )
            }
            Self::InvalidExponent => {
                write!(f, "an exponent must be a non-negative integer literal")
            }
            Self::RecursiveFunction(name) => write!(f, "function '{name}' calls itself"),
            Self::MissingDimValue(dim) => write!(f, "no value given for dim '{dim}'"),
            Self::MissingIndices(tensor) => {
                write!(f, "no integers given for index tensor '{tensor}'")
            }
            Self::NotAnIndexTensor(name) => {
                write!(
                    f,
                    "integers given for '{name}', which is not an index tensor"
                )
            }
            Self::IndicesLength {
                tensor,
                expected,
                found,
            } => write!(
                f,
                "{found} integers given for index tensor '{tensor}' of {expected} elements"
            ),
            Self::NegativeExtent { tensor, extent } => {
                write!(f, "'{tensor}' has an axis of negative size {extent}")
            }
            Self::SizeMismatch { left, right } => {
                write!(f, "a reshape from {left} elements to {right} elements")
            }
            Self::UnwrittenInExpression { tensor, index } => write!(
                f,
                "'unwritten' inside an expression of {tensor}[{index}] (it must be the \
                 element's whole value)"
            ),
            Self::IndexOutOfBounds {
                tensor,
                index,
                shape,
            } => write!(
                f,
                "'{tensor}': index {index:?} is outside its shape {shape:?}"
            ),
            Self::NegativeRangeStart { var, start } => {
                write!(f, "the range of '{var}' starts at {start}, below 0")
            }
            Self::DivisionByZero => write!(f, "an integer division by 0"),
            Self::Nan(_) => write!(f, "the spec contains a NaN literal"),
            Self::Lower(e) => write!(f, "{e}"),
        }
    }
}
