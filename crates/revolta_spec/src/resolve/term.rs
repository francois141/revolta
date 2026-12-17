//! Checked expressions: names resolved, shapes known, sugar not yet rewritten. A term
//! denotes a whole tensor; `lower` turns it into the formula for one element.

use crate::core::{
    BinaryOp, Comparison, DimName, IndexExpr, IndexOp, IndexVar, ParamName, ReduceOp, TensorName,
    UnaryOp,
};

use std::rc::Rc;

use super::shape::Extent;

/// Whether a term's elements are integers, usable in subscripts, or values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Domain {
    Integer,
    Value,
}

/// Terms share their parts, so a function argument read many times is not copied.
#[derive(Debug, Clone)]
pub(crate) struct Term {
    pub kind: Rc<TermKind>,
    pub shape: Vec<Extent>,
    pub domain: Domain,
    /// How deeply lowering this term recurses.
    pub depth: usize,
}

impl Term {
    pub(crate) fn new(kind: TermKind, shape: Vec<Extent>, domain: Domain) -> Self {
        Self {
            depth: kind.depth(),
            kind: Rc::new(kind),
            shape,
            domain,
        }
    }

    pub(crate) fn scalar(kind: TermKind, domain: Domain) -> Self {
        Self::new(kind, Vec::new(), domain)
    }

    pub(crate) fn rank(&self) -> usize {
        self.shape.len()
    }

    /// The integer extent this term is, when it is built from dims and integers alone.
    pub(crate) fn as_extent(&self) -> Option<Extent> {
        let expr = match self.kind.as_ref() {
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

impl TermKind {
    fn depth(&self) -> usize {
        let deepest = |terms: &[&Term]| terms.iter().map(|t| t.depth).max().unwrap_or(0);
        let below = match self {
            Self::Int(_)
            | Self::Real(_)
            | Self::Param(_)
            | Self::Var(_)
            | Self::Dim(_)
            | Self::Extent(_)
            | Self::Tensor(_)
            | Self::Unwritten => 0,
            Self::Subscript { base, items } => {
                let mut terms: Vec<&Term> = items.iter().filter_map(Item::term).collect();
                if let SubscriptBase::Term(base) = base {
                    terms.push(base);
                }
                deepest(&terms)
            }
            Self::Permute { base: term, .. }
            | Self::Reshape(term)
            | Self::Unary(_, term)
            | Self::ReduceAxes { arg: term, .. }
            | Self::Softmax { arg: term, .. } => term.depth,
            Self::Binary(_, left, right)
            | Self::IntBinary(_, left, right)
            | Self::MatMul(left, right)
            | Self::Gather {
                source: left,
                index: right,
                ..
            } => deepest(&[left, right]),
            Self::Where { operands, .. } => deepest(&operands.iter().collect::<Vec<_>>()),
            Self::Generate {
                start, end, body, ..
            } => deepest(&[start, end, body]),
            Self::Cat { parts, .. } => parts.len() + deepest(&parts.iter().collect::<Vec<_>>()),
        };
        below + 1
    }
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

impl Item {
    fn term(&self) -> Option<&Term> {
        match self {
            Self::At(term) | Self::Gather(term) => Some(term),
            Self::Slice { .. } => None,
        }
    }
}
