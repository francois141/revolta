//! A tensor's attribute and methods: `.T`, `.permute(...)` and `.reshape(...)`.

use revolta_common::span::Span;

use crate::core::Requirement;
use crate::error::{Arity, ErrorKind, SpecError};
use crate::syntax::ast::{Argument, Expr, ExprKind, Ident};

use crate::resolve::shape::Extent;
use crate::resolve::term::{Term, TermKind, permute};

use super::Checker;
use super::arguments::{Arguments, axis, literal, miscounted};

impl Checker<'_> {
    /// `base.T`, the only attribute.
    pub(super) fn attribute(&mut self, base: &Expr, name: &Ident) -> Result<Term, SpecError> {
        if name.name != "T" {
            let method = name.name.clone();
            return Err(SpecError::at(name.span, ErrorKind::UnknownMethod(method)));
        }

        let base = self.term(base)?;
        if base.rank() != 2 {
            let kind = ErrorKind::TransposeRank(base.rank());
            return Err(SpecError::at(name.span, kind));
        }
        Ok(permute(base, vec![1, 0]))
    }

    /// `base.permute(...)` or `base.reshape(...)`, its arguments listed or in one tuple.
    pub(super) fn method(
        &mut self,
        base: &Expr,
        name: &Ident,
        args: &[Argument],
        span: Span,
    ) -> Result<Term, SpecError> {
        let call = Arguments::sorted(&name.name, args, &[], span)?;
        let listed: Vec<&Expr> = match call.positional[..] {
            [single] => match &single.kind {
                ExprKind::Tuple(items) => items.iter().collect(),
                _ => vec![single],
            },
            _ => call.positional,
        };

        match name.name.as_str() {
            "permute" => self.permute(base, &listed, span),
            "reshape" => self.reshape(base, &listed, span),
            other => {
                let method = other.to_string();
                Err(SpecError::at(name.span, ErrorKind::UnknownMethod(method)))
            }
        }
    }

    fn permute(&mut self, base: &Expr, listed: &[&Expr], span: Span) -> Result<Term, SpecError> {
        let base = self.term(base)?;
        if listed.len() != base.rank() {
            let expected = Arity::Exactly(base.rank());
            return Err(miscounted("permute", expected, listed.len(), span));
        }

        let axes = listed
            .iter()
            .map(|arg| axis(arg, base.rank()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut sorted = axes.clone();
        sorted.sort_unstable();
        if sorted != (0..base.rank()).collect::<Vec<_>>() {
            let given = listed.iter().map(|a| literal(a).unwrap_or(-1)).collect();
            return Err(SpecError::at(span, ErrorKind::InvalidPermutation(given)));
        }
        Ok(permute(base, axes))
    }

    /// `base.reshape(...)`: the same elements in row-major order. Element counts that
    /// differ only once dims have values are checked then.
    fn reshape(&mut self, base: &Expr, listed: &[&Expr], span: Span) -> Result<Term, SpecError> {
        let base = self.term(base)?;
        let mut shape = Vec::with_capacity(listed.len());
        for expr in listed {
            let extent = self.extent(expr, "an extent")?;
            self.require_non_negative(&extent, expr.span)?;
            shape.push(extent);
        }

        let (before, after) = (Extent::product(&base.shape), Extent::product(&shape));
        if before != after {
            let (left, right) = (before.expr().clone(), after.expr().clone());
            self.require(Requirement::SameSize(left, right), span);
        }
        let domain = base.domain;
        let kind = TermKind::Reshape(Box::new(base));
        Ok(Term::new(kind, shape, domain))
    }
}
