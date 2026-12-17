//! The resolved spec: every name classified, every tensor-level expression rewritten as a
//! formula for one element. Instantiation and unfolding read only this form.

use std::collections::HashMap;
use std::fmt;

use revolta_common::span::Span;

use crate::error::ErrorKind;

macro_rules! name_type {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub String);

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

name_type!(
    /// A size declared with `dims`, given a value at instantiation.
    DimName
);
name_type!(
    /// An input, index, output or intermediate tensor.
    TensorName
);
/// A variable ranging over one axis: a definition's subscript or a reduction's `for`.
/// Each binding has its own `id`, so a name bound twice gives two variables; `name` is
/// the name the spec writes, or a hint for a variable lowering introduces.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct IndexVar {
    pub name: String,
    pub id: u32,
}

impl fmt::Display for IndexVar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name)
    }
}

/// A supply of index variables, each with an id no other has.
#[derive(Debug, Default)]
pub struct Fresh(u32);

impl Fresh {
    pub fn var(&mut self, name: &str) -> IndexVar {
        self.0 += 1;
        let name = name.to_string();
        IndexVar { name, id: self.0 }
    }
}

name_type!(
    /// A symbolic scalar declared with `param`, matched to a kernel parameter by name.
    ParamName
);

/// What reading an input outside its shape means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Padding {
    /// An out-of-shape read is an error.
    None,
    /// `input padded`: an out-of-shape read is 0.
    Zero,
}

/// What a declared tensor is to the kernel being checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Symbolic values the kernel reads.
    Input(Padding),
    /// Integers the caller gives, read only to compute subscripts.
    Index,
    /// Values the kernel must write, each defined by the spec.
    Output,
}

/// A tensor declared with `input`, `index` or `output`; its extents are integer
/// expressions over dims.
#[derive(Debug, Clone)]
pub struct TensorDecl {
    pub name: TensorName,
    pub role: Role,
    pub shape: Vec<IndexExpr>,
}

/// `tensor[vars] = body`: an output's or intermediate's value at every element of
/// `shape`. An intermediate's axis has no extent when no subscript bounds its variable.
#[derive(Debug, Clone)]
pub struct Definition {
    pub tensor: TensorName,
    pub vars: Vec<IndexVar>,
    pub shape: Vec<Option<IndexExpr>>,
    pub body: SpecExpr,
}

impl Definition {
    /// Each variable bound to its position in `index`, one per axis.
    pub fn bindings(&self, index: &[i64]) -> HashMap<IndexVar, i64> {
        self.vars
            .iter()
            .cloned()
            .zip(index.iter().copied())
            .collect()
    }
}

/// What must hold of some extents once dims have values.
#[derive(Debug, Clone)]
pub enum Requirement {
    /// Two element counts agree, as a `reshape` requires.
    SameSize(IndexExpr, IndexExpr),
    /// A slice bound or a reshaped extent is not negative.
    NonNegative(IndexExpr),
    /// A slice ends within the axis it slices: `end <= extent`.
    WithinAxis { end: IndexExpr, extent: IndexExpr },
}

#[derive(Debug, Clone)]
pub struct ExtentCheck {
    pub requirement: Requirement,
    pub span: Span,
}

/// A whole resolved spec, still over named dims.
#[derive(Debug, Clone, Default)]
pub struct Spec {
    pub dims: Vec<DimName>,
    pub params: Vec<ParamName>,
    pub tensors: Vec<TensorDecl>,
    pub definitions: Vec<Definition>,
    pub extent_checks: Vec<ExtentCheck>,
}

impl Spec {
    /// The output tensors, in declaration order.
    pub fn outputs(&self) -> impl Iterator<Item = &TensorName> {
        self.tensors
            .iter()
            .filter(|t| t.role == Role::Output)
            .map(|t| &t.name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum IndexOp {
    Add,
    Sub,
    Mul,
    /// Floor division, as Python's `//`.
    FloorDiv,
    /// The remainder of floor division, as Python's `%`.
    Mod,
    /// The larger operand; no spec writes it, but a `mean` counts its terms with it.
    Max,
}

/// An integer: a subscript, a range bound or an extent. Each takes one concrete value per
/// element, as a kernel's own addresses do.
#[derive(Debug, Clone, PartialEq)]
pub enum IndexExpr {
    Int(i64),
    Var(IndexVar),
    Dim(DimName),
    /// An element of an index tensor, or of an intermediate computed from index tensors.
    Read {
        tensor: TensorName,
        indices: Vec<IndexExpr>,
    },
    Binary(IndexOp, Box<IndexExpr>, Box<IndexExpr>),
}

impl IndexOp {
    /// `left op right`, as Python computes it on integers that fit in 64 bits.
    pub fn apply(self, left: i64, right: i64) -> Result<i64, ErrorKind> {
        if right == 0 && matches!(self, Self::FloorDiv | Self::Mod) {
            return Err(ErrorKind::DivisionByZero);
        }

        let value = match self {
            Self::Add => left.checked_add(right),
            Self::Sub => left.checked_sub(right),
            Self::Mul => left.checked_mul(right),
            Self::FloorDiv => floor_div(left, right),
            Self::Max => Some(left.max(right)),
            Self::Mod => floor_div(left, right)
                .and_then(|quotient| quotient.checked_mul(right))
                .and_then(|product| left.checked_sub(product)),
        };
        value.ok_or(ErrorKind::IntegerOverflow)
    }
}

/// The quotient rounded toward negative infinity, as Python's `//`.
fn floor_div(left: i64, right: i64) -> Option<i64> {
    let quotient = left.checked_div(right)?;
    let inexact = quotient.checked_mul(right)? != left;
    match inexact && (left < 0) != (right < 0) {
        true => quotient.checked_sub(1),
        false => Some(quotient),
    }
}

impl IndexExpr {
    pub fn binary(op: IndexOp, left: Self, right: Self) -> Self {
        Self::Binary(op, Box::new(left), Box::new(right))
    }

    pub fn children(&self) -> Vec<&IndexExpr> {
        match self {
            Self::Int(_) | Self::Var(_) | Self::Dim(_) => Vec::new(),
            Self::Read { indices, .. } => indices.iter().collect(),
            Self::Binary(_, left, right) => vec![left, right],
        }
    }
}

impl IndexOp {
    fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::FloorDiv => "//",
            Self::Mod => "%",
            Self::Max => "max",
        }
    }

    fn precedence(self) -> u8 {
        match self {
            Self::Add | Self::Sub => 1,
            Self::Mul | Self::FloorDiv | Self::Mod => 2,
            Self::Max => 3,
        }
    }
}

impl fmt::Display for IndexExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(value) => write!(f, "{value}"),
            Self::Var(var) => write!(f, "{var}"),
            Self::Dim(dim) => write!(f, "{dim}"),
            Self::Read { tensor, indices } => {
                let indices: Vec<String> = indices.iter().map(Self::to_string).collect();
                write!(f, "{tensor}[{}]", indices.join(", "))
            }
            Self::Binary(IndexOp::Max, left, right) => write!(f, "max({left}, {right})"),
            Self::Binary(op, left, right) => {
                let needs_parens = |child: &Self, is_right: bool| match child {
                    Self::Binary(inner, ..) => {
                        inner.precedence() < op.precedence()
                            || (is_right && inner.precedence() == op.precedence())
                    }
                    _ => false,
                };
                let wrap = |child: &Self, is_right: bool| match needs_parens(child, is_right) {
                    true => format!("({child})"),
                    false => child.to_string(),
                };
                write!(
                    f,
                    "{} {} {}",
                    wrap(left, false),
                    op.symbol(),
                    wrap(right, true)
                )
            }
        }
    }
}

impl std::ops::Add for IndexExpr {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::binary(IndexOp::Add, self, other)
    }
}

impl std::ops::Sub for IndexExpr {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self::binary(IndexOp::Sub, self, other)
    }
}

impl std::ops::Mul for IndexExpr {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self::binary(IndexOp::Mul, self, other)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Exp,
    Log,
    Sqrt,
    Abs,
    Sign,
    Erf,
    /// The complement of a 32-bit word, opaque.
    BitNot,
    /// The number of set bits of a 32-bit word, opaque.
    Popc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    /// The opaque operations on 32-bit words, as a kernel's `.b32` instructions compute them.
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    /// A logical shift right.
    Shr,
}

/// How a reduction combines its terms; an empty range gives the identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Comparison {
    Greater,
    GreaterEq,
    Less,
    LessEq,
    Equal,
    NotEqual,
}

impl Comparison {
    pub fn holds<T: PartialOrd>(self, lhs: T, rhs: T) -> bool {
        match self {
            Self::Greater => lhs > rhs,
            Self::GreaterEq => lhs >= rhs,
            Self::Less => lhs < rhs,
            Self::LessEq => lhs <= rhs,
            Self::Equal => lhs == rhs,
            Self::NotEqual => lhs != rhs,
        }
    }
}

/// `lhs op rhs`: a truth value, never itself a value.
#[derive(Debug, Clone)]
pub struct Condition {
    pub op: Comparison,
    pub lhs: SpecExpr,
    pub rhs: SpecExpr,
}

/// `op(body for var in range(start, end))`, unrolled when unfolding.
#[derive(Debug, Clone)]
pub struct Reduction {
    pub op: ReduceOp,
    pub var: IndexVar,
    pub start: IndexExpr,
    pub end: IndexExpr,
    pub body: SpecExpr,
}

/// `where(condition, then, otherwise)`.
#[derive(Debug, Clone)]
pub struct Select {
    pub condition: Condition,
    pub then: SpecExpr,
    pub otherwise: SpecExpr,
}

/// The value of one element.
#[derive(Debug, Clone)]
pub enum SpecExpr {
    Int(i64),
    Real(f64),
    Param(ParamName),
    /// An integer expression read as a value.
    Integer(IndexExpr),
    /// An element of an input, or of an output or intermediate the spec defines.
    Read {
        tensor: TensorName,
        indices: Vec<IndexExpr>,
    },
    Unary(UnaryOp, Box<SpecExpr>),
    Binary(BinaryOp, Box<SpecExpr>, Box<SpecExpr>),
    Reduce(Box<Reduction>),
    Where(Box<Select>),
    /// An output element the kernel does not write; only valid as an element's whole value.
    Unwritten,
}

impl SpecExpr {
    /// The integers this value reads directly: a subscript, a range bound, or the integer
    /// it is.
    pub fn integers(&self) -> Vec<&IndexExpr> {
        match self {
            Self::Integer(index) => vec![index],
            Self::Read { indices, .. } => indices.iter().collect(),
            Self::Reduce(reduction) => vec![&reduction.start, &reduction.end],
            Self::Int(_)
            | Self::Real(_)
            | Self::Param(_)
            | Self::Unary(..)
            | Self::Binary(..)
            | Self::Where(_)
            | Self::Unwritten => Vec::new(),
        }
    }

    /// The values this one is built from; integers are not values.
    pub fn children(&self) -> Vec<&SpecExpr> {
        match self {
            Self::Int(_)
            | Self::Real(_)
            | Self::Param(_)
            | Self::Integer(_)
            | Self::Read { .. }
            | Self::Unwritten => Vec::new(),
            Self::Unary(_, operand) => vec![operand],
            Self::Binary(_, left, right) => vec![left, right],
            Self::Reduce(reduction) => vec![&reduction.body],
            Self::Where(select) => vec![
                &select.condition.lhs,
                &select.condition.rhs,
                &select.then,
                &select.otherwise,
            ],
        }
    }

    pub fn unary(op: UnaryOp, operand: Self) -> Self {
        Self::Unary(op, Box::new(operand))
    }

    pub fn binary(op: BinaryOp, left: Self, right: Self) -> Self {
        Self::Binary(op, Box::new(left), Box::new(right))
    }
}
