//! What the source says, before any name is resolved.

use revolta_common::span::Span;

use crate::core::{Comparison, Padding};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ident {
    pub name: String,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct SpecAst {
    pub statements: Vec<Statement>,
}

#[derive(Debug, Clone)]
pub enum Statement {
    /// `dims M, N`
    Dims(Vec<Ident>),
    /// `param alpha, beta`
    Params(Vec<Ident>),
    /// `input x[M, K], w[K]`, `index idx[K]` or `output y[M]`.
    Declare {
        kind: DeclKind,
        tensors: Vec<TensorShape>,
    },
    /// `softplus(x, threshold=20) = ...`
    Function {
        name: Ident,
        params: Vec<Parameter>,
        body: Expr,
    },
    /// `y[i, j] = ...`, or `y = ...` for a whole tensor or a scalar.
    Define {
        name: Ident,
        vars: Option<Vec<Ident>>,
        body: Expr,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclKind {
    Input(Padding),
    Index,
    Output,
}

/// `name[extent, ...]`; a name alone declares a scalar.
#[derive(Debug, Clone)]
pub struct TensorShape {
    pub name: Ident,
    pub extents: Vec<Expr>,
}

#[derive(Debug, Clone)]
pub struct Parameter {
    pub name: Ident,
    pub default: Option<Expr>,
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

impl Expr {
    /// The expressions this one is built from, in source order.
    pub fn children(&self) -> Vec<&Expr> {
        match &self.kind {
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Name(_) => Vec::new(),
            ExprKind::Tuple(items) => items.iter().collect(),
            ExprKind::Unary(_, operand) => vec![operand],
            ExprKind::Binary(_, left, right) | ExprKind::Compare(_, left, right) => {
                vec![left, right]
            }
            ExprKind::Subscript { base, items } => {
                let positions = items.iter().flat_map(|item| match item {
                    SubscriptItem::At(at) => vec![at],
                    SubscriptItem::Slice { start, end } => start.iter().chain(end).collect(),
                });
                std::iter::once(base.as_ref()).chain(positions).collect()
            }
            ExprKind::Attribute { base, .. } => vec![base],
            ExprKind::Call {
                callee,
                args,
                generators,
            } => {
                let values = args.iter().map(|arg| &arg.value);
                let bounds = generators.iter().flat_map(|g| g.range.iter().flatten());
                std::iter::once(callee.as_ref())
                    .chain(values)
                    .chain(bounds)
                    .collect()
            }
        }
    }

    /// Whether the expression nests more than `limit` levels deep, found without
    /// recursing past the limit.
    pub fn deeper_than(&self, limit: usize) -> bool {
        limit == 0
            || self
                .children()
                .iter()
                .any(|child| child.deeper_than(limit - 1))
    }

    /// Whether the expression reads any of `names`.
    pub fn reads_any(&self, names: &[&str]) -> bool {
        match &self.kind {
            ExprKind::Name(name) => names.contains(&name.as_str()),
            _ => self.children().iter().any(|child| child.reads_any(names)),
        }
    }
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Int(u64),
    Float(f64),
    Name(String),
    /// `(a, b)`, as in `dim=(2, 4)`.
    Tuple(Vec<Expr>),
    Unary(UnaryOperator, Box<Expr>),
    Binary(BinaryOperator, Box<Expr>, Box<Expr>),
    Compare(Comparison, Box<Expr>, Box<Expr>),
    Subscript {
        base: Box<Expr>,
        items: Vec<SubscriptItem>,
    },
    /// `x.T`, or the method of `x.permute(0, 2, 1)` when it is a call's callee.
    Attribute {
        base: Box<Expr>,
        name: Ident,
    },
    /// `f(args)`, or `sum(body for k in range(K))` when it has generators.
    Call {
        callee: Box<Expr>,
        args: Vec<Argument>,
        generators: Vec<Generator>,
    },
}

#[derive(Debug, Clone)]
pub enum SubscriptItem {
    At(Expr),
    /// `start:end`, either end optional.
    Slice {
        start: Option<Expr>,
        end: Option<Expr>,
    },
}

#[derive(Debug, Clone)]
pub struct Argument {
    pub keyword: Option<Ident>,
    pub value: Expr,
}

/// `for var`, or `for var in range(...)` with one or two bounds.
#[derive(Debug, Clone)]
pub struct Generator {
    pub var: Ident,
    pub range: Option<Vec<Expr>>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOperator {
    Neg,
    /// `~`, the complement of a 32-bit word.
    Invert,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOperator {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    MatMul,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}
