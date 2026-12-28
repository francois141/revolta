//! Reductions: `sum`, `mean`, `max` and `min`, over `for` clauses or over a tensor's axes.

use revolta_common::span::Span;

use crate::core::{IndexOp, IndexVar};
use crate::error::{ErrorKind, SpecError};
use crate::syntax::ast::{Argument, Expr, ForRange, Generator};

use crate::resolve::scope::Boundary;
use crate::resolve::shape::Extent;
use crate::resolve::term::{Domain, Term, TermKind, divided, elementwise, integer_term};

use super::Checker;
use super::arguments::{Arguments, axes};
use super::builtin::Reducer;

/// One `for` clause, its variable bound; `range` is `None` for a bare `for`.
struct Loop {
    var: IndexVar,
    range: Option<(Term, Term)>,
    span: Span,
}

/// A variable and the integers it takes, from `start` up to `end`.
struct Range {
    var: IndexVar,
    start: Term,
    end: Term,
}

impl Checker<'_> {
    /// `sum(x[k] for k)` over a body, `max(a, b)` of two tensors, or `sum(x, dim=1)` over
    /// the axes of one.
    pub(super) fn reduction(
        &mut self,
        name: &str,
        reducer: Reducer,
        args: &[Argument],
        generators: &[Generator],
        span: Span,
    ) -> Result<Term, SpecError> {
        if !generators.is_empty() {
            let [
                Argument {
                    keyword: None,
                    value: body,
                },
            ] = args
            else {
                return Err(SpecError::at(span, ErrorKind::GeneratorWithArguments));
            };
            return self.generate(reducer, body, generators);
        }

        let positional = args.iter().filter(|arg| arg.keyword.is_none()).count();
        match reducer.pairwise() {
            Some(op) if positional == 2 => {
                let [a, b] = self.operands(name, args, span)?;
                elementwise(op, a, b, span)
            }
            _ => self.reduce(name, reducer, args, span),
        }
    }

    /// `sum(x)`, `mean(x, dim=1)`: a whole tensor reduced over some or all of its axes.
    fn reduce(
        &mut self,
        name: &str,
        reducer: Reducer,
        args: &[Argument],
        span: Span,
    ) -> Result<Term, SpecError> {
        let call = Arguments::sorted(name, args, &["dim"], span)?;
        let [arg] = call.exactly()?;

        let arg = self.term(arg)?;
        let axes = match call.keyword("dim") {
            Some(dims) => axes(dims, arg.rank())?,
            None => (0..arg.rank()).collect(),
        };
        Ok(reduce_axes(reducer, arg, axes))
    }

    /// `op(body for var ...)`: the first generator is the outermost loop.
    fn generate(
        &mut self,
        reducer: Reducer,
        body: &Expr,
        generators: &[Generator],
    ) -> Result<Term, SpecError> {
        if reducer == Reducer::Mean {
            independent_ranges(generators)?;
        }

        let (loops, body) = self.in_frame(Boundary::Open, |checker| {
            let loops = checker.bind_generators(generators)?;
            Ok((loops, checker.term(body)?))
        })?;
        let ranges = loops
            .into_iter()
            .map(|bound| self.range(bound))
            .collect::<Result<Vec<_>, _>>()?;

        let count = term_count(&ranges);
        let shape = body.shape.clone();
        let reduced = ranges.into_iter().rev().fold(body, |body, range| {
            let kind = TermKind::Generate {
                op: reducer.op(),
                var: range.var,
                start: Box::new(range.start),
                end: Box::new(range.end),
                body: Box::new(body),
            };
            Term::new(kind, shape.clone(), Domain::Value)
        });

        match reducer {
            Reducer::Mean => Ok(divided(reduced, count)),
            Reducer::Sum | Reducer::Max | Reducer::Min => Ok(reduced),
        }
    }

    /// A loop's range, that of a bare `for` inferred from the axes its variable was the
    /// whole subscript of.
    fn range(&mut self, bound: Loop) -> Result<Range, SpecError> {
        let Loop { var, range, span } = bound;
        if let Some((start, end)) = range {
            return Ok(Range { var, start, end });
        }

        let whole_subscripts = self.whole_subscripts(&var);
        let Some(extent) = agreed_extent(&var, &whole_subscripts, span)? else {
            return Err(SpecError::at(span, ErrorKind::UnknownRange(var)));
        };
        Ok(Range {
            var,
            start: Term::int(0),
            end: Term::scalar(TermKind::Extent(extent), Domain::Integer),
        })
    }

    /// Binds each generator's variable after checking its own range, so a later range may
    /// read an earlier variable.
    fn bind_generators(&mut self, generators: &[Generator]) -> Result<Vec<Loop>, SpecError> {
        let mut loops = Vec::with_capacity(generators.len());
        for generator in generators {
            let mut bound = |expr| self.integer_scalar(expr, "a range bound");
            let range = match &generator.range {
                ForRange::Inferred => None,
                ForRange::To(end) => Some((Term::int(0), bound(end)?)),
                ForRange::Between(start, end) => Some((bound(start)?, bound(end)?)),
            };

            let var = self.local_var(&generator.var)?;
            let span = generator.span;
            loops.push(Loop { var, range, span });
        }
        Ok(loops)
    }
}

/// How many terms loops over `ranges` reduce, an empty range counting 0.
fn term_count(ranges: &[Range]) -> Term {
    let lengths = ranges.iter().map(|Range { start, end, .. }| {
        let length = match start.kind.as_ref() {
            TermKind::Int(0) => end.clone(),
            _ => integer_term(IndexOp::Sub, end.clone(), start.clone()),
        };
        integer_term(IndexOp::Max, length, Term::int(0))
    });
    lengths
        .reduce(|product, length| integer_term(IndexOp::Mul, product, length))
        .expect("a reduction has at least one range")
}

/// `op(arg, dim=axes)`; a scalar has no axis to reduce.
fn reduce_axes(reducer: Reducer, arg: Term, axes: Vec<usize>) -> Term {
    if axes.is_empty() {
        return arg;
    }

    let shape = (0..arg.rank())
        .filter(|axis| !axes.contains(axis))
        .map(|axis| arg.shape[axis].clone())
        .collect();
    let count = Extent::product(axes.iter().map(|&axis| &arg.shape[axis]));

    let kind = TermKind::ReduceAxes {
        op: reducer.op(),
        axes,
        arg: Box::new(arg),
    };
    let reduced = Term::new(kind, shape, Domain::Value);

    match reducer {
        Reducer::Mean => {
            let count = Term::scalar(TermKind::Extent(count), Domain::Integer);
            divided(reduced, count)
        }
        Reducer::Sum | Reducer::Max | Reducer::Min => reduced,
    }
}

/// The one extent of the axes `var` was the whole subscript of, or `None` when there
/// were none.
pub(in crate::resolve) fn agreed_extent(
    var: &IndexVar,
    extents: &[Extent],
    span: Span,
) -> Result<Option<Extent>, SpecError> {
    let Some(first) = extents.first() else {
        return Ok(None);
    };
    match extents.iter().find(|extent| *extent != first) {
        None => Ok(Some(first.clone())),
        Some(other) => Err(SpecError::at(
            span,
            ErrorKind::ConflictingRanges {
                var: var.clone(),
                first: first.to_string(),
                second: other.to_string(),
            },
        )),
    }
}

/// A `mean` divides by its number of terms, a product of range lengths only when no
/// range reads another of its variables.
fn independent_ranges(generators: &[Generator]) -> Result<(), SpecError> {
    for (position, generator) in generators.iter().enumerate() {
        let earlier: Vec<&str> = generators[..position]
            .iter()
            .map(|g| g.var.name.as_str())
            .collect();
        let bounds = generator.range.bounds();
        if bounds
            .iter()
            .any(|bound| bound.find_name(&earlier).is_some())
        {
            return Err(SpecError::at(generator.span, ErrorKind::DependentMeanRange));
        }
    }
    Ok(())
}
