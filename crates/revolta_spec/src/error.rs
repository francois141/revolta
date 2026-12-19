//! The one error type of every stage, located in the source when the stage knows where.

use std::fmt;

use revolta_common::span::Span;
use revolta_expr::lower::LowerError;
use revolta_expr::symbolic_full::NanError;

use crate::core::{DimName, IndexVar, TensorName};
use crate::limits::{
    MAX_CHECKED_EXPRESSIONS, MAX_ELEMENT_DEPTH, MAX_EXPONENT, MAX_FOR_CLAUSES, MAX_FORMULA_NODES,
    MAX_INLINED_DEPTH,
};

#[derive(Debug)]
pub struct SpecError {
    pub kind: ErrorKind,
    pub span: Option<Span>,
    /// What was being evaluated, for an error raised once dims have values.
    pub context: Option<Box<Context>>,
}

#[derive(Debug, Clone)]
pub enum Context {
    Dim(DimName),
    Shape(TensorName),
    Element { tensor: TensorName, index: Vec<i64> },
}

impl SpecError {
    pub fn at(span: Span, kind: ErrorKind) -> Self {
        Self {
            kind,
            span: Some(span),
            context: None,
        }
    }

    /// The error, located at `context` unless it is located already.
    pub fn within(mut self, context: Context) -> Self {
        if self.span.is_none() {
            self.context.get_or_insert(Box::new(context));
        }
        self
    }
}

impl From<ErrorKind> for SpecError {
    fn from(kind: ErrorKind) -> Self {
        Self {
            kind,
            span: None,
            context: None,
        }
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

/// How many arguments a function takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arity {
    Exactly(usize),
    AtMost(usize),
    Between(usize, usize),
}

/// What a name that cannot be defined already is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameKind {
    Input,
    Index,
    Dim,
    Param,
    Function,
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

    // Limits on a spec's size.
    WrittenTooDeep,
    InlinedTooDeep,
    TooManyForClauses,
    DefinitionsTooDeep,
    TooLarge,
    TooMuchChecking,

    // Names and shapes.
    UnknownName(String),
    DuplicateName(String),
    ReservedName(String),
    UnknownFunction(String),
    UnknownMethod(String),
    FunctionAsValue(String),
    MisplacedRange,
    ArgumentCount {
        function: String,
        expected: Arity,
        found: usize,
    },
    UnknownKeyword {
        function: String,
        keyword: String,
    },
    RepeatedArgument {
        function: String,
        argument: String,
    },
    PositionalAfterKeyword,
    MissingArgument {
        function: String,
        parameter: String,
    },
    NoOutputs,
    MissingDefinition(TensorName),
    UsedBeforeDefinition(TensorName),
    Unused(String),
    NotDefinable {
        name: String,
        kind: NameKind,
    },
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
    RepeatedAxis(usize),
    NotAnInteger(&'static str),
    NotAnExtent(&'static str),
    UnknownRange(IndexVar),
    ConflictingRanges {
        var: IndexVar,
        first: String,
        second: String,
    },
    UnknownShape(TensorName),
    TwoTensorSubscripts,
    ReorderedGather,
    SubscriptedExpression,
    InvalidPermutation(Vec<i64>),
    TransposeRank(usize),
    ComparisonOutsideWhere,
    ConditionNotComparison,
    MisplacedTuple,
    MisplacedGenerator,
    GeneratorWithArguments,
    InvalidExponent,
    DependentMeanRange,
    MisplacedUnwritten,
    RecursiveFunction(String),
    CalledBeforeDefinition {
        caller: String,
        function: String,
    },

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
    NegativeSize(i64),
    SliceBeyondAxis {
        end: i64,
        extent: i64,
    },

    // Unfolding.
    UnwrittenInExpression {
        tensor: TensorName,
        index: u64,
    },
    /// `shape` has no extent for an intermediate's axis no subscript bounds.
    IndexOutOfBounds {
        tensor: TensorName,
        index: Vec<i64>,
        shape: Vec<Option<u64>>,
    },
    NegativeRangeStart {
        var: IndexVar,
        start: i64,
    },
    DivisionByZero,
    IntegerOverflow,
    Nan(NanError),
    Lower(LowerError),
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.context.as_deref() {
            None => write!(f, "{}", self.kind),
            Some(Context::Dim(dim)) => write!(f, "dim '{dim}': {}", self.kind),
            Some(Context::Shape(tensor)) => write!(f, "the shape of '{tensor}': {}", self.kind),
            Some(Context::Element { tensor, index }) => {
                let index: Vec<String> = index.iter().map(i64::to_string).collect();
                write!(f, "{tensor}[{}]: {}", index.join(", "), self.kind)
            }
        }
    }
}

impl std::error::Error for SpecError {}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedChar(c) => write!(f, "unexpected character '{c}'"),
            Self::InvalidNumber(text) => write!(f, "invalid number '{text}'"),
            Self::WrittenTooDeep => write!(f, "the expression nests too deeply"),
            Self::InlinedTooDeep => write!(
                f,
                "the expression nests more than {MAX_INLINED_DEPTH} levels once the functions it calls are inlined"
            ),
            Self::TooManyForClauses => write!(
                f,
                "a reduction takes at most {MAX_FOR_CLAUSES} 'for' clauses"
            ),
            Self::DefinitionsTooDeep => write!(
                f,
                "an element reads through more than {MAX_ELEMENT_DEPTH} levels of definitions"
            ),
            Self::TooLarge => write!(
                f,
                "an element's formula has more than {MAX_FORMULA_NODES} nodes"
            ),
            Self::TooMuchChecking => write!(
                f,
                "checking visits more than {MAX_CHECKED_EXPRESSIONS} expressions, counting a \
                 function's body once per call"
            ),
            Self::UnexpectedToken { expected, found } => {
                write!(f, "expected {expected}, found {found}")
            }
            Self::UnknownName(name) => write!(f, "'{name}' is not declared or defined"),
            Self::DuplicateName(name) => write!(f, "'{name}' is declared or defined twice"),
            Self::ReservedName(name) => {
                write!(
                    f,
                    "'{name}' is reserved by the language, so it cannot be bound"
                )
            }
            Self::UnknownFunction(name) => write!(f, "unknown function '{name}'"),
            Self::UnknownMethod(name) => write!(f, "a tensor has no method or attribute '.{name}'"),
            Self::FunctionAsValue(name) => {
                write!(f, "'{name}' is a function, so it must be called")
            }
            Self::MisplacedRange => {
                write!(f, "'range' can only follow 'in' in a 'for' clause")
            }
            Self::ArgumentCount {
                function,
                expected,
                found,
            } => {
                let given = match found {
                    1 => "1 was".to_string(),
                    n => format!("{n} were"),
                };
                write!(f, "'{function}' takes {expected}, but {given} given")
            }
            Self::UnknownKeyword { function, keyword } => {
                write!(f, "'{function}' has no argument '{keyword}'")
            }
            Self::RepeatedArgument { function, argument } => {
                write!(f, "argument '{argument}' of '{function}' is given twice")
            }
            Self::PositionalAfterKeyword => {
                write!(f, "a positional argument cannot follow a keyword argument")
            }
            Self::MissingArgument {
                function,
                parameter,
            } => write!(f, "'{function}' needs a value for '{parameter}'"),
            Self::NoOutputs => write!(f, "the spec declares no output"),
            Self::MissingDefinition(tensor) => {
                write!(f, "output '{tensor}' is declared but never defined")
            }
            Self::UsedBeforeDefinition(name) => {
                write!(f, "'{name}' is read before its definition")
            }
            Self::Unused(name) => write!(f, "'{name}' is never read"),
            Self::NotDefinable { name, kind } => {
                write!(f, "'{name}' is {kind}, so the spec cannot define it")
            }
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
            Self::RepeatedAxis(axis) => write!(f, "axis {axis} is listed twice"),
            Self::InvalidAxis { axis, rank } => {
                write!(f, "axis {axis} does not exist in a tensor of {rank} axes")
            }
            Self::NotAnInteger(context) => write!(f, "{context} must be an integer expression"),
            Self::NotAnExtent(context) => {
                write!(f, "{context} must be built from dims and integer literals")
            }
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
            Self::SubscriptedExpression => write!(
                f,
                "only a named tensor can be read element by element; name this expression \
                 first, as in 'r = x.reshape(...)' and then 'r[i]'"
            ),
            Self::ReorderedGather => write!(
                f,
                "a tensor subscript and an integer subscript separated by a slice would \
                 put the gathered axes first, as NumPy does; write the read element by element"
            ),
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
            Self::GeneratorWithArguments => {
                write!(f, "a call with a 'for' clause takes no other argument")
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
            Self::InvalidExponent => write!(
                f,
                "an exponent must be a constant integer from 1 to {MAX_EXPONENT}"
            ),
            Self::DependentMeanRange => write!(
                f,
                "a 'mean' range cannot depend on another of its variables; divide a 'sum' \
                 by the count instead"
            ),
            Self::MisplacedUnwritten => write!(
                f,
                "'unwritten' can only be an output element's whole value, or a branch of a \
                 'where' on integers that is"
            ),
            Self::RecursiveFunction(name) => write!(f, "function '{name}' calls itself"),
            Self::CalledBeforeDefinition { caller, function } => write!(
                f,
                "'{caller}' calls '{function}', which is defined after it; define '{function}' first"
            ),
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
            Self::SliceBeyondAxis { end, extent } => {
                write!(f, "a slice ends at {end}, past its axis of size {extent}")
            }
            Self::NegativeSize(size) => {
                write!(f, "a slice bound or reshaped extent is negative ({size})")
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
            } => {
                let extents: Vec<String> = shape
                    .iter()
                    .map(|extent| extent.map_or("?".to_string(), |e| e.to_string()))
                    .collect();
                write!(
                    f,
                    "'{tensor}': index {index:?} is outside its shape [{}]",
                    extents.join(", ")
                )
            }
            Self::NegativeRangeStart { var, start } => {
                write!(f, "the range of '{var}' starts at {start}, below 0")
            }
            Self::DivisionByZero => write!(f, "a division by 0"),
            Self::IntegerOverflow => write!(f, "an integer outside the 64-bit range"),
            Self::Nan(_) => write!(f, "the spec contains a NaN literal"),
            Self::Lower(e) => write!(f, "{e}"),
        }
    }
}

impl fmt::Display for Arity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exactly(1) => write!(f, "1 argument"),
            Self::Exactly(n) => write!(f, "{n} arguments"),
            Self::AtMost(1) => write!(f, "at most 1 argument"),
            Self::AtMost(n) => write!(f, "at most {n} arguments"),
            Self::Between(low, high) => write!(f, "{low} to {high} arguments"),
        }
    }
}

impl fmt::Display for NameKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Input => "an input",
            Self::Index => "an index tensor",
            Self::Dim => "a dim",
            Self::Param => "a param",
            Self::Function => "a function",
        })
    }
}
