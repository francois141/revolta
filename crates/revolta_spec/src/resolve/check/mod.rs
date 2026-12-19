//! Expressions to terms: names resolved, shapes computed and checked, and the range of
//! each bare `for` inferred from the subscripts its variable appears in.

mod builtin;
mod calls;
mod methods;

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use revolta_common::span::Span;

use crate::core::{
    BinaryOp, ExtentCheck, Fresh, IndexExpr, IndexOp, IndexVar, ReduceOp, Requirement, TensorName,
    UnaryOp,
};
use crate::error::{ErrorKind, SpecError};
use crate::limits::{MAX_CHECKED_EXPRESSIONS, MAX_EXPONENT, MAX_INLINED_DEPTH};
use crate::syntax::ast::{
    BinaryOperator, Expr, ExprKind, ForRange, Generator, Ident, SubscriptItem, UnaryOperator,
};

use super::scope::{
    Boundary, Definedness, Found, FunctionDef, Globals, Local, Locals, Symbol, TensorInfo,
};
use super::shape::Extent;
use super::term::{
    Domain, Item, SubscriptBase, Term, TermKind, divided, elementwise, elementwise_integer,
    integer_term, matmul,
};

use builtin::Mean;
pub(super) use builtin::reserved;

/// Checks the expressions of one statement against the globals declared before it.
pub(super) struct Checker<'a> {
    globals: &'a Globals,
    fresh: &'a mut Fresh,
    locals: Locals,
    /// The functions being called, innermost last.
    calls: Vec<Rc<FunctionDef>>,
    /// For each variable, the extents of the axes it is the whole subscript of: a bare
    /// `for`, or an intermediate's subscript, ranges over them once its body is checked.
    whole_subscripts: HashMap<IndexVar, Vec<Extent>>,
    /// The expressions left to check; functions are checked at each call, so nested
    /// calls can multiply the work.
    budget: usize,
    /// How deeply `term` is recursing, function bodies included.
    depth: usize,
    findings: Findings,
}

/// One `for` clause, its variable bound; `range` is `None` for a bare `for`.
struct Loop {
    var: IndexVar,
    range: Option<(Term, Term)>,
    span: Span,
}

/// What checking a statement found, beyond its terms.
#[derive(Debug, Default)]
pub(super) struct Findings {
    /// The tensors and spec functions it reads.
    pub reads: HashSet<String>,
    /// What its extents must satisfy once dims have values.
    pub extent_checks: Vec<ExtentCheck>,
}

/// A statement's variables, checked: each one, and the extents of the axes it is the
/// whole subscript of.
pub(super) struct BoundVars {
    pub vars: Vec<IndexVar>,
    pub whole_subscripts: Vec<Vec<Extent>>,
}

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

impl<'a> Checker<'a> {
    pub(super) fn new(globals: &'a Globals, fresh: &'a mut Fresh) -> Self {
        Self {
            globals,
            fresh,
            locals: Locals::default(),
            calls: Vec::new(),
            whole_subscripts: HashMap::new(),
            budget: MAX_CHECKED_EXPRESSIONS,
            depth: 0,
            findings: Findings::default(),
        }
    }

    pub(super) fn finish(self) -> Findings {
        self.findings
    }

    pub(super) fn term(&mut self, expr: &Expr) -> Result<Term, SpecError> {
        self.budget = self.budget.saturating_sub(1);
        if self.budget == 0 {
            return Err(SpecError::at(expr.span, ErrorKind::TooMuchChecking));
        }
        if self.depth == MAX_INLINED_DEPTH {
            return Err(SpecError::at(expr.span, ErrorKind::InlinedTooDeep));
        }

        self.depth += 1;
        let term = self.unbounded_term(expr);
        self.depth -= 1;
        // Recursion bounds the expressions checked; the term's own depth also counts what
        // checking builds without recursing, such as the factors of `x ** n`.
        match term? {
            term if term.depth > MAX_INLINED_DEPTH => {
                Err(SpecError::at(expr.span, ErrorKind::InlinedTooDeep))
            }
            term => Ok(term),
        }
    }

    /// An integer built from dims and integers alone, as an extent is.
    pub(super) fn extent(
        &mut self,
        expr: &Expr,
        context: &'static str,
    ) -> Result<Extent, SpecError> {
        self.integer_scalar(expr, context)?
            .as_extent()
            .ok_or_else(|| SpecError::at(expr.span, ErrorKind::NotAnExtent(context)))
    }

    /// `body` checked with each of `vars` bound to a new index variable.
    pub(super) fn with_vars(
        &mut self,
        vars: &[Ident],
        body: &Expr,
    ) -> Result<(BoundVars, Term), SpecError> {
        let (vars, term) = self.in_frame(Boundary::Open, |checker| {
            let vars = vars
                .iter()
                .map(|var| checker.local_var(var))
                .collect::<Result<Vec<_>, _>>()?;
            Ok((vars, checker.term(body)?))
        })?;

        let whole_subscripts = vars.iter().map(|var| self.whole_subscripts(var)).collect();
        let bound = BoundVars {
            vars,
            whole_subscripts,
        };
        Ok((bound, term))
    }
}

impl Checker<'_> {
    fn unbounded_term(&mut self, expr: &Expr) -> Result<Term, SpecError> {
        match &expr.kind {
            ExprKind::Int(value) => {
                let value = i64::try_from(*value)
                    .map_err(|_| SpecError::at(expr.span, ErrorKind::IntegerOverflow))?;
                Ok(Term::scalar(TermKind::Int(value), Domain::Integer))
            }
            ExprKind::Float(value) => Ok(Term::scalar(TermKind::Real(*value), Domain::Value)),
            ExprKind::Name(name) => self.name(name, expr.span),
            ExprKind::Tuple(_) => Err(SpecError::at(expr.span, ErrorKind::MisplacedTuple)),
            ExprKind::Compare(..) => {
                Err(SpecError::at(expr.span, ErrorKind::ComparisonOutsideWhere))
            }
            ExprKind::Unary(op, operand) => self.unary(*op, operand),
            ExprKind::Binary(op, left, right) => self.binary(*op, left, right, expr.span),
            ExprKind::Subscript { base, items } => self.subscript(base, items, expr.span),
            ExprKind::Attribute { base, name } => self.attribute(base, name),
            ExprKind::Call {
                callee,
                args,
                generators,
            } => self.call(callee, args, generators, expr.span),
        }
    }

    /// A term that must be one integer, as a range bound is.
    fn integer_scalar(&mut self, expr: &Expr, context: &'static str) -> Result<Term, SpecError> {
        let term = self.term(expr)?;
        match term.domain == Domain::Integer && term.rank() == 0 {
            true => Ok(term),
            false => Err(SpecError::at(expr.span, ErrorKind::NotAnInteger(context))),
        }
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

    /// Requires `extent` not to be negative: now when it is a constant, otherwise once
    /// dims have values.
    fn require_non_negative(&mut self, extent: &Extent, span: Span) -> Result<(), SpecError> {
        match extent.constant() {
            Some(value) if value < 0 => Err(SpecError::at(span, ErrorKind::NegativeSize(value))),
            Some(_) => Ok(()),
            None => {
                self.require(Requirement::NonNegative(extent.expr().clone()), span);
                Ok(())
            }
        }
    }

    fn require(&mut self, requirement: Requirement, span: Span) {
        let check = ExtentCheck { requirement, span };
        self.findings.extent_checks.push(check);
    }

    fn lookup(&self, name: &str) -> Found<'_> {
        self.locals.lookup(self.globals, name)
    }

    fn name(&mut self, name: &str, span: Span) -> Result<Term, SpecError> {
        if name == "unwritten" {
            return Ok(Term::scalar(TermKind::Unwritten, Domain::Value));
        }

        let symbol = match self.lookup(name) {
            Found::Local(Local::Var(var)) => {
                return Ok(Term::scalar(TermKind::Var(var.clone()), Domain::Integer));
            }
            Found::Local(Local::Argument(term)) => return Ok(term.clone()),
            Found::Global(symbol) => symbol.clone(),
            Found::Missing if reserved(name) => {
                return Err(SpecError::at(
                    span,
                    ErrorKind::FunctionAsValue(name.to_string()),
                ));
            }
            Found::Missing => {
                return Err(SpecError::at(
                    span,
                    ErrorKind::UnknownName(name.to_string()),
                ));
            }
        };

        match symbol {
            Symbol::Dim(dim) => Ok(Term::scalar(TermKind::Dim(dim), Domain::Integer)),
            Symbol::Param(param) => Ok(Term::scalar(TermKind::Param(param), Domain::Value)),
            Symbol::Function(_) => Err(SpecError::at(
                span,
                ErrorKind::FunctionAsValue(name.to_string()),
            )),
            Symbol::Tensor(info) => {
                self.read(&info, span)?;
                let shape = info
                    .shape
                    .iter()
                    .cloned()
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| {
                        SpecError::at(span, ErrorKind::UnknownShape(info.name.clone()))
                    })?;
                let kind = TermKind::Tensor(info.name);
                Ok(Term::new(kind, shape, info.domain))
            }
        }
    }

    /// Records a read of `info`, which must already hold its value.
    fn read(&mut self, info: &TensorInfo, span: Span) -> Result<(), SpecError> {
        if info.definedness == Definedness::Undefined {
            let name = info.name.clone();
            return Err(SpecError::at(span, ErrorKind::UsedBeforeDefinition(name)));
        }
        self.findings.reads.insert(info.name.0.clone());
        Ok(())
    }

    fn unary(&mut self, op: UnaryOperator, operand: &Expr) -> Result<Term, SpecError> {
        let operand = self.term(operand)?;
        let shape = operand.shape.clone();

        let (kind, domain) = match (op, operand.kind.as_ref(), operand.domain) {
            (UnaryOperator::Neg, TermKind::Int(value), _) => {
                (TermKind::Int(-value), Domain::Integer)
            }
            (UnaryOperator::Neg, _, Domain::Integer) => {
                let zero = Term::scalar(TermKind::Int(0), Domain::Integer);
                let kind = TermKind::IntBinary(IndexOp::Sub, Box::new(zero), Box::new(operand));
                (kind, Domain::Integer)
            }
            (UnaryOperator::Neg, _, Domain::Value) => (
                TermKind::Unary(UnaryOp::Neg, Box::new(operand)),
                Domain::Value,
            ),
            (UnaryOperator::Invert, ..) => (
                TermKind::Unary(UnaryOp::BitNot, Box::new(operand)),
                Domain::Value,
            ),
        };
        Ok(Term::new(kind, shape, domain))
    }

    fn binary(
        &mut self,
        op: BinaryOperator,
        left: &Expr,
        right: &Expr,
        span: Span,
    ) -> Result<Term, SpecError> {
        let arithmetic = match operation(op) {
            Operation::Power => return self.power(left, right),
            Operation::MatMul => return matmul(self.term(left)?, self.term(right)?, span),
            Operation::Arithmetic(arithmetic) => arithmetic,
        };

        let (left, right) = (self.term(left)?, self.term(right)?);
        let integers = left.domain == Domain::Integer && right.domain == Domain::Integer;
        match (arithmetic, integers) {
            (Arithmetic::Either(op, _) | Arithmetic::Integer(op), true) => {
                elementwise_integer(op, left, right, span)
            }
            (Arithmetic::Either(_, op) | Arithmetic::Value(op), _) => {
                elementwise(op, left, right, span)
            }
            (Arithmetic::Integer(_), false) => {
                let operands = ErrorKind::NotAnInteger("each operand of '//' and '%'");
                Err(SpecError::at(span, operands))
            }
        }
    }

    /// `base ** n` for a constant integer `n`: `n` factors of `base`.
    fn power(&mut self, base: &Expr, exponent: &Expr) -> Result<Term, SpecError> {
        let invalid = || SpecError::at(exponent.span, ErrorKind::InvalidExponent);
        let n = match self.integer_scalar(exponent, "an exponent") {
            Ok(n) => n.as_extent().and_then(|n| n.constant()),
            Err(error) if matches!(error.kind, ErrorKind::NotAnInteger(_)) => None,
            Err(error) => return Err(error),
        };
        let n = n
            .filter(|n| (1..=MAX_EXPONENT).contains(n))
            .ok_or_else(invalid)?;

        let base = self.term(base)?;
        let mut product = base.clone();
        for _ in 1..n {
            let kind = match base.domain {
                Domain::Integer => {
                    TermKind::IntBinary(IndexOp::Mul, Box::new(product), Box::new(base.clone()))
                }
                Domain::Value => {
                    TermKind::Binary(BinaryOp::Mul, Box::new(product), Box::new(base.clone()))
                }
            };
            product = Term::new(kind, base.shape.clone(), base.domain);
        }
        Ok(product)
    }

    fn subscript(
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
                self.read(&info, base.span)?;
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

    /// `op(body for var ...)`: the first generator is the outermost loop.
    fn generate(
        &mut self,
        op: ReduceOp,
        mean: Mean,
        body: &Expr,
        generators: &[Generator],
    ) -> Result<Term, SpecError> {
        if mean == Mean::Average {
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

        let count = ranges.iter().map(|(_, start, end)| {
            let length = match start.kind.as_ref() {
                TermKind::Int(0) => end.clone(),
                _ => integer_term(IndexOp::Sub, end.clone(), start.clone()),
            };
            let zero = Term::scalar(TermKind::Int(0), Domain::Integer);
            integer_term(IndexOp::Max, length, zero)
        });
        let count = count.reduce(|a, b| integer_term(IndexOp::Mul, a, b));

        let shape = body.shape.clone();
        let reduced = ranges
            .into_iter()
            .rev()
            .fold(body, |body, (var, start, end)| {
                let kind = TermKind::Generate {
                    op,
                    var,
                    start: Box::new(start),
                    end: Box::new(end),
                    body: Box::new(body),
                };
                Term::new(kind, shape.clone(), Domain::Value)
            });

        match (mean, count) {
            (Mean::Average, Some(count)) => Ok(divided(reduced, count)),
            (Mean::Average, None) | (Mean::Total, _) => Ok(reduced),
        }
    }

    /// A loop's variable with its start and end, the range of a bare `for` inferred from
    /// the axes its variable was the whole subscript of.
    fn range(&mut self, bound: Loop) -> Result<(IndexVar, Term, Term), SpecError> {
        let Loop { var, range, span } = bound;
        if let Some((start, end)) = range {
            return Ok((var, start, end));
        }

        let whole_subscripts = self.whole_subscripts(&var);
        let Some(extent) = agreed_extent(&var, &whole_subscripts, span)? else {
            return Err(SpecError::at(span, ErrorKind::UnknownRange(var)));
        };
        let zero = Term::scalar(TermKind::Int(0), Domain::Integer);
        let end = Term::scalar(TermKind::Extent(extent), Domain::Integer);
        Ok((var, zero, end))
    }

    /// Binds each generator's variable after checking its own range, so a later range may
    /// read an earlier variable.
    fn bind_generators(&mut self, generators: &[Generator]) -> Result<Vec<Loop>, SpecError> {
        let mut loops = Vec::with_capacity(generators.len());
        for generator in generators {
            let mut bound = |expr| self.integer_scalar(expr, "a range bound");
            let range = match &generator.range {
                ForRange::Inferred => None,
                ForRange::To(end) => {
                    let zero = Term::scalar(TermKind::Int(0), Domain::Integer);
                    Some((zero, bound(end)?))
                }
                ForRange::Between(start, end) => Some((bound(start)?, bound(end)?)),
            };

            let var = self.local_var(&generator.var)?;
            let span = generator.span;
            loops.push(Loop { var, range, span });
        }
        Ok(loops)
    }

    /// Binds `ident` to a fresh variable; a name already visible here, or one the
    /// language reserves, would be ambiguous.
    fn local_var(&mut self, ident: &Ident) -> Result<IndexVar, SpecError> {
        if reserved(&ident.name) {
            let name = ident.name.clone();
            return Err(SpecError::at(ident.span, ErrorKind::ReservedName(name)));
        }
        if !matches!(self.lookup(&ident.name), Found::Missing) {
            let name = ident.name.clone();
            return Err(SpecError::at(ident.span, ErrorKind::DuplicateName(name)));
        }

        let var = self.fresh.var(&ident.name);
        self.locals.bind(&ident.name, Local::Var(var.clone()));
        Ok(var)
    }

    /// The extents of the axes `var` was the whole subscript of, taken once its body is
    /// checked.
    fn whole_subscripts(&mut self, var: &IndexVar) -> Vec<Extent> {
        self.whole_subscripts.remove(var).unwrap_or_default()
    }

    /// Runs `check` in a new frame of locals, which it may bind, popped even on error.
    fn in_frame<T>(
        &mut self,
        boundary: Boundary,
        check: impl FnOnce(&mut Self) -> Result<T, SpecError>,
    ) -> Result<T, SpecError> {
        self.locals.push(boundary);
        let result = check(self);
        self.locals.pop();
        result
    }

    /// `op(arg, dim=axes)`, every axis when `axes` is `None`.
    fn reduce_axes(
        &mut self,
        op: ReduceOp,
        mean: Mean,
        arg: Term,
        axes: Option<Vec<usize>>,
    ) -> Term {
        let axes = axes.unwrap_or_else(|| (0..arg.rank()).collect());
        if axes.is_empty() {
            return arg;
        }

        let shape = (0..arg.rank())
            .filter(|axis| !axes.contains(axis))
            .map(|axis| arg.shape[axis].clone())
            .collect();
        let count = Extent::product(axes.iter().map(|&axis| &arg.shape[axis]));

        let kind = TermKind::ReduceAxes {
            op,
            axes,
            arg: Box::new(arg),
        };
        let reduced = Term::new(kind, shape, Domain::Value);
        match mean {
            Mean::Average => {
                let count = Term::scalar(TermKind::Extent(count), Domain::Integer);
                divided(reduced, count)
            }
            Mean::Total => reduced,
        }
    }
}

/// The one extent of the axes `var` was the whole subscript of, or `None` when there
/// were none.
pub(super) fn agreed_extent(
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

/// What a binary operator computes.
enum Operation {
    Power,
    MatMul,
    Arithmetic(Arithmetic),
}

/// Elementwise arithmetic, on integers, values, or either: on two integers, an operator
/// that has an integer form keeps the result an integer.
#[derive(Clone, Copy)]
enum Arithmetic {
    Either(IndexOp, BinaryOp),
    Integer(IndexOp),
    Value(BinaryOp),
}

fn operation(op: BinaryOperator) -> Operation {
    let arithmetic = match op {
        BinaryOperator::Pow => return Operation::Power,
        BinaryOperator::MatMul => return Operation::MatMul,
        BinaryOperator::Add => Arithmetic::Either(IndexOp::Add, BinaryOp::Add),
        BinaryOperator::Sub => Arithmetic::Either(IndexOp::Sub, BinaryOp::Sub),
        BinaryOperator::Mul => Arithmetic::Either(IndexOp::Mul, BinaryOp::Mul),
        BinaryOperator::FloorDiv => Arithmetic::Integer(IndexOp::FloorDiv),
        BinaryOperator::Mod => Arithmetic::Integer(IndexOp::Mod),
        BinaryOperator::Div => Arithmetic::Value(BinaryOp::Div),
        BinaryOperator::BitAnd => Arithmetic::Value(BinaryOp::BitAnd),
        BinaryOperator::BitOr => Arithmetic::Value(BinaryOp::BitOr),
        BinaryOperator::BitXor => Arithmetic::Value(BinaryOp::BitXor),
        BinaryOperator::Shl => Arithmetic::Value(BinaryOp::Shl),
        BinaryOperator::Shr => Arithmetic::Value(BinaryOp::Shr),
    };
    Operation::Arithmetic(arithmetic)
}
