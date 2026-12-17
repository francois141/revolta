//! Checks on a definition's lowered formula: where `unwritten` may appear, and how deeply
//! computing an element recurses through the definitions it reads.

use std::collections::HashMap;

use revolta_common::span::Span;

use crate::core::{IndexExpr, SpecExpr, TensorName};
use crate::error::ErrorKind;
use crate::limits::MAX_ELEMENT_DEPTH;
use crate::syntax::ast::{Expr, ExprKind};

/// Whether `unwritten` appears only where `footprint` can decide it: as an output
/// element's whole value, or as a branch of `where`s on integers. An intermediate's
/// formula never contains it.
pub(super) fn unwritten_decidable(body: &SpecExpr, target: Target) -> bool {
    match target {
        Target::Output => decided_by_integers(body),
        Target::Intermediate => !mentions_unwritten(body),
    }
}

/// Whether a definition defines a declared output or an intermediate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Target {
    Output,
    Intermediate,
}

fn decided_by_integers(body: &SpecExpr) -> bool {
    match body {
        SpecExpr::Unwritten => true,
        SpecExpr::Where(select)
            if is_integer(&select.condition.lhs) && is_integer(&select.condition.rhs) =>
        {
            decided_by_integers(&select.then) && decided_by_integers(&select.otherwise)
        }
        _ => !mentions_unwritten(body),
    }
}

fn is_integer(expr: &SpecExpr) -> bool {
    matches!(expr, SpecExpr::Int(_) | SpecExpr::Integer(_))
}

fn mentions_unwritten(expr: &SpecExpr) -> bool {
    matches!(expr, SpecExpr::Unwritten) || expr.children().into_iter().any(mentions_unwritten)
}

/// Where `name` is first written in `expr`.
pub(super) fn find_name(expr: &Expr, name: &str) -> Option<Span> {
    match &expr.kind {
        ExprKind::Name(found) if found == name => Some(expr.span),
        _ => expr
            .children()
            .into_iter()
            .find_map(|child| find_name(child, name)),
    }
}

/// How deeply computing an element of each definition so far recurses, through the
/// definitions it reads.
#[derive(Debug, Default)]
pub(super) struct ElementDepths(HashMap<TensorName, usize>);

impl ElementDepths {
    /// Records `tensor`'s depth, unless it is deeper than `MAX_ELEMENT_DEPTH`.
    pub(super) fn record(&mut self, tensor: &TensorName, body: &SpecExpr) -> Result<(), ErrorKind> {
        let depth = self.value(body);
        if depth > MAX_ELEMENT_DEPTH {
            return Err(ErrorKind::TooDeep);
        }
        self.0.insert(tensor.clone(), depth);
        Ok(())
    }

    fn value(&self, expr: &SpecExpr) -> usize {
        let below = match expr {
            SpecExpr::Integer(index) => self.integer(index),
            SpecExpr::Read { tensor, indices } => self.read(tensor, indices),
            SpecExpr::Reduce(reduction) => self
                .integer(&reduction.start)
                .max(self.integer(&reduction.end))
                .max(self.value(&reduction.body)),
            _ => expr
                .children()
                .into_iter()
                .map(|child| self.value(child))
                .max()
                .unwrap_or(0),
        };
        below + 1
    }

    fn integer(&self, expr: &IndexExpr) -> usize {
        let below = match expr {
            IndexExpr::Int(_) | IndexExpr::Var(_) | IndexExpr::Dim(_) => 0,
            IndexExpr::Read { tensor, indices } => self.read(tensor, indices),
            IndexExpr::Binary(_, left, right) => self.integer(left).max(self.integer(right)),
        };
        below + 1
    }

    fn read(&self, tensor: &TensorName, indices: &[IndexExpr]) -> usize {
        let index = indices.iter().map(|i| self.integer(i)).max().unwrap_or(0);
        let element = self.0.get(tensor).copied().unwrap_or(0);
        element.max(index)
    }
}
