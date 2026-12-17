//! Checked expressions: names resolved, shapes known, sugar not yet rewritten. A term
//! denotes a whole tensor; `lower` turns it into the formula for one element.

use crate::core::{
    BinaryOp, Comparison, DimName, IndexExpr, IndexOp, IndexVar, ParamName, ReduceOp, TensorName,
    UnaryOp,
};

use super::shape::Extent;

/// Whether a term's elements are integers, usable in subscripts, or values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Domain {
    Integer,
    Value,
}

#[derive(Debug, Clone)]
pub(crate) struct Term {
    pub kind: TermKind,
    pub shape: Vec<Extent>,
    pub domain: Domain,
}

impl Term {
    pub(crate) fn scalar(kind: TermKind, domain: Domain) -> Self {
        Self {
            kind,
            shape: Vec::new(),
            domain,
        }
    }

    pub(crate) fn rank(&self) -> usize {
        self.shape.len()
    }

    /// The integer extent this term is, when it is built from dims and integers alone.
    pub(crate) fn as_extent(&self) -> Option<Extent> {
        let expr = match &self.kind {
            TermKind::Int(value) => IndexExpr::Int(*value),
            TermKind::Dim(dim) => IndexExpr::Dim(dim.clone()),
            TermKind::Extent(extent) => return Some(extent.clone()),
            TermKind::IntBinary(op, left, right) => {
                let (left, right) = (left.as_extent()?, right.as_extent()?);
                return Some(Extent::binary(*op, &left, &right));
            }
            _ => return None,
        };
        Extent::new(expr)
    }
}

#[derive(Debug, Clone)]
pub(crate) enum TermKind {
    Int(i64),
    Real(f64),
    Param(ParamName),
    Var(IndexVar),
    Dim(DimName),
    /// An integer built from dims and integers alone.
    Extent(Extent),
    /// A whole declared or defined tensor.
    Tensor(TensorName),
    Subscript {
        base: SubscriptBase,
        items: Vec<Item>,
    },
    Permute {
        base: Box<Term>,
        axes: Vec<usize>,
    },
    Reshape(Box<Term>),
    Unary(UnaryOp, Box<Term>),
    /// An elementwise operation on values, its operands broadcast to its shape.
    Binary(BinaryOp, Box<Term>, Box<Term>),
    /// An elementwise operation on integers.
    IntBinary(IndexOp, Box<Term>, Box<Term>),
    Where {
        op: Comparison,
        operands: Box<[Term; 4]>,
    },
    /// `op(body for var in range(start, end))`.
    Generate {
        op: ReduceOp,
        var: IndexVar,
        start: Box<Term>,
        end: Box<Term>,
        body: Box<Term>,
    },
    /// `op(arg, dim=axes)`: `arg` reduced over `axes`, ascending.
    ReduceAxes {
        op: ReduceOp,
        axes: Vec<usize>,
        arg: Box<Term>,
    },
    MatMul(Box<Term>, Box<Term>),
    Softmax {
        arg: Box<Term>,
        axis: usize,
    },
    Gather {
        source: Box<Term>,
        index: Box<Term>,
        axis: usize,
    },
    Cat {
        parts: Vec<Term>,
        axis: usize,
    },
    Unwritten,
}

/// What a subscript reads from: a named tensor, which may be read element by element
/// before its whole shape is known, or any other term.
#[derive(Debug, Clone)]
pub(crate) enum SubscriptBase {
    Tensor(TensorName),
    Term(Box<Term>),
}

/// One subscript, taking the base's next axis.
#[derive(Debug, Clone)]
pub(crate) enum Item {
    /// A scalar integer: the axis is fixed and dropped.
    At(Term),
    /// `start:start + extent`: the axis is kept, shifted.
    Slice { start: IndexExpr },
    /// An integer tensor: the axis is replaced by its axes.
    Gather(Term),
}
