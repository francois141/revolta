//! Subscripts: positions, slices and gathers, `x[i]`, `x[a:b]` and `x[offsets]`.

use revolta_common::span::Span;

use crate::core::{IndexExpr, IndexOp, Requirement, TensorName};
use crate::error::{ErrorKind, SpecError};
use crate::syntax::ast::{Expr, ExprKind, SubscriptItem};

use crate::resolve::scope::{Found, Symbol};
use crate::resolve::shape::Extent;
use crate::resolve::term::{Domain, Item, SubscriptBase, Term, TermKind};

use super::Checker;

/// An axis of a subscripted tensor. An intermediate's axis that no subscript bounded
/// has no known extent, so it can only be read at a position.
enum Axis {
    Known(Extent),
    Unknown(TensorName),
}

impl Axis {
    fn known(&self, span: Span) -> Result<Extent, SpecError> {
        match self {
            Self::Known(extent) => Ok(extent.clone()),
            Self::Unknown(tensor) => {
                let kind = ErrorKind::UnknownShape(tensor.clone());
                Err(SpecError::at(span, kind))
            }
        }
    }
}

impl Checker<'_> {
    pub(super) fn subscript(
        &mut self,
        base: &Expr,
        items: &[SubscriptItem],
        span: Span,
    ) -> Result<Term, SpecError> {
        let (base, axes, domain) = self.subscript_base(base)?;
        if items.len() > axes.len() {
            let (rank, found) = (axes.len(), items.len());
            let kind = ErrorKind::TooManySubscripts { rank, found };
            return Err(SpecError::at(span, kind));
        }

        let mut checked = Vec::with_capacity(items.len());
        let mut shape = Vec::new();
        for (item, axis) in items.iter().zip(&axes) {
            let (item, kept) = self.subscript_item(item, axis, span)?;
            checked.push(item);
            shape.extend(kept);
        }
        valid_items(&base, &checked, span)?;

        for axis in &axes[items.len()..] {
            shape.push(axis.known(span)?);
        }
        let kind = TermKind::Subscript {
            base,
            items: checked,
        };
        Ok(Term::new(kind, shape, domain))
    }

    /// What a subscript reads: a named tensor, which may be read element by element
    /// before its whole shape is known, or any other term.
    fn subscript_base(
        &mut self,
        base: &Expr,
    ) -> Result<(SubscriptBase, Vec<Axis>, Domain), SpecError> {
        let named = match &base.kind {
            ExprKind::Name(name) => match self.lookup(name) {
                Found::Global(Symbol::Tensor(info)) => Some(info.clone()),
                _ => None,
            },
            _ => None,
        };

        match named {
            Some(info) => {
                self.record_read(&info, base.span)?;
                let axes = info
                    .shape
                    .into_iter()
                    .map(|axis| match axis {
                        Some(extent) => Axis::Known(extent),
                        None => Axis::Unknown(info.name.clone()),
                    })
                    .collect();
                Ok((SubscriptBase::Tensor(info.name), axes, info.domain))
            }
            None => {
                let term = self.term(base)?;
                let axes = term.shape.iter().cloned().map(Axis::Known).collect();
                let domain = term.domain;
                Ok((SubscriptBase::Term(Box::new(term)), axes, domain))
            }
        }
    }

    /// One subscript of `axis`, and the axes of the read it keeps.
    fn subscript_item(
        &mut self,
        item: &SubscriptItem,
        axis: &Axis,
        span: Span,
    ) -> Result<(Item, Vec<Extent>), SpecError> {
        match item {
            SubscriptItem::At(expr) => self.position(expr, axis),
            SubscriptItem::Slice { start, end } => {
                let (item, extent) = self.slice(start.as_ref(), end.as_ref(), axis, span)?;
                Ok((item, vec![extent]))
            }
        }
    }

    /// `x[i]`, or `x[offsets]` gathering along the axis.
    fn position(&mut self, expr: &Expr, axis: &Axis) -> Result<(Item, Vec<Extent>), SpecError> {
        let position = self.term(expr)?;
        if position.domain != Domain::Integer {
            let error = ErrorKind::NotAnInteger("a subscript");
            return Err(SpecError::at(expr.span, error));
        }

        if let (TermKind::Var(var), Axis::Known(extent)) = (position.kind.as_ref(), axis) {
            let extents = self.whole_subscripts.entry(var.clone()).or_default();
            extents.push(extent.clone());
        }
        match position.rank() {
            0 => Ok((Item::At(position), Vec::new())),
            _ => {
                let kept = position.shape.clone();
                Ok((Item::Gather(position), kept))
            }
        }
    }

    /// `x[start:end]`, either bound left out, and the extent of the axis it keeps.
    fn slice(
        &mut self,
        start: Option<&Expr>,
        end: Option<&Expr>,
        axis: &Axis,
        span: Span,
    ) -> Result<(Item, Extent), SpecError> {
        let start = match start {
            Some(start) => {
                let bound = self.extent(start, "a slice bound")?;
                self.require_non_negative(&bound, start.span)?;
                bound
            }
            None => Extent::int(0),
        };
        let end = match end {
            Some(end) => {
                let bound = self.extent(end, "a slice bound")?;
                if let Axis::Known(axis) = axis {
                    self.require_within(&bound, axis, end.span)?;
                }
                bound
            }
            None => axis.known(span)?,
        };

        let extent = match start.expr() {
            IndexExpr::Int(0) => end,
            _ => Extent::binary(IndexOp::Sub, &end, &start),
        };
        self.require_non_negative(&extent, span)?;
        let item = Item::Slice {
            start: start.expr().clone(),
        };
        Ok((item, extent))
    }

    /// Requires a slice's `end` not to pass the `axis` it slices: now when both are
    /// constants, otherwise once dims have values.
    fn require_within(&mut self, end: &Extent, axis: &Extent, span: Span) -> Result<(), SpecError> {
        match (end.constant(), axis.constant()) {
            (Some(end), Some(extent)) if end > extent => Err(SpecError::at(
                span,
                ErrorKind::SliceBeyondAxis { end, extent },
            )),
            (Some(_), Some(_)) => Ok(()),
            _ => {
                let (end, extent) = (end.expr().clone(), axis.expr().clone());
                self.require(Requirement::WithinAxis { end, extent }, span);
                Ok(())
            }
        }
    }
}

/// Checks the rules a read's subscripts follow together: at most one gathers, it sits
/// beside the integer subscripts, and only a named tensor is read element by element.
fn valid_items(base: &SubscriptBase, items: &[Item], span: Span) -> Result<(), SpecError> {
    let gathers = items
        .iter()
        .filter(|i| matches!(i, Item::Gather(_)))
        .count();
    if gathers > 1 {
        return Err(SpecError::at(span, ErrorKind::TwoTensorSubscripts));
    }
    if gathers == 1 && !positions_adjacent(items) {
        return Err(SpecError::at(span, ErrorKind::ReorderedGather));
    }

    let reads_elements = items.iter().any(|i| !matches!(i, Item::Slice { .. }));
    match (base, reads_elements) {
        (SubscriptBase::Term(_), true) => {
            Err(SpecError::at(span, ErrorKind::SubscriptedExpression))
        }
        (SubscriptBase::Term(_), false) | (SubscriptBase::Tensor(_), _) => Ok(()),
    }
}

/// Whether a read's integer and tensor subscripts are adjacent. NumPy moves the gathered
/// axes first when a slice separates them, which no spec should leave to the reader.
fn positions_adjacent(items: &[Item]) -> bool {
    let positions: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, item)| !matches!(item, Item::Slice { .. }))
        .map(|(position, _)| position)
        .collect();
    positions.windows(2).all(|pair| pair[1] == pair[0] + 1)
}
