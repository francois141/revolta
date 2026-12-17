//! Expressions to terms: names resolved, shapes computed and checked, and the range of
//! each bare `for` inferred from the subscripts its variable appears in.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use revolta_common::span::Span;

use crate::core::{
    BinaryOp, ExtentCheck, IndexExpr, IndexOp, IndexVar, ReduceOp, Requirement, SpecExpr, UnaryOp,
};
use crate::error::{ErrorKind, SpecError};
use crate::limits::{MAX_CHECKED_EXPRESSIONS, MAX_EXPONENT, MAX_INLINED_DEPTH};
use crate::syntax::ast::{
    BinaryOperator, Expr, ExprKind, Generator, Ident, SubscriptItem, UnaryOperator,
};

use super::lower::{Fresh, lower};
use super::scope::{Boundary, Definedness, Found, FunctionDef, Local, Scope, Symbol, TensorInfo};
use super::shape::Extent;
use super::term::{
    Domain, Item, SubscriptBase, Term, TermKind, divided, elementwise, elementwise_integer,
    integer_term, matmul, permute,
};

use calls::BUILTINS;

mod calls;

pub(super) struct Checker {
    scope: Scope,
    fresh: Fresh,
    /// The names of the tensors and functions read so far.
    reads: HashSet<String>,
    /// The functions being called, innermost last.
    calls: Vec<String>,
    /// For each variable, the extents of the axes it is the whole subscript of.
    observed: HashMap<IndexVar, Vec<Extent>>,
    /// The expressions left to check; functions are checked at each call, so nested
    /// calls can multiply the work.
    budget: usize,
    /// How deeply `term` is recursing, function bodies included.
    depth: usize,
    extent_checks: Vec<ExtentCheck>,
}

pub(crate) fn err(span: Span, kind: ErrorKind) -> SpecError {
    SpecError::at(span, kind)
}

/// What the resolver needs of the checker: the globals it declares, the definitions it
/// checks and lowers, and what the checking found.
impl Checker {
    pub(super) fn new(prelude: Vec<Rc<FunctionDef>>) -> Self {
        let mut checker = Self {
            scope: Scope::default(),
            fresh: Fresh::default(),
            reads: HashSet::new(),
            calls: Vec::new(),
            observed: HashMap::new(),
            budget: MAX_CHECKED_EXPRESSIONS,
            depth: 0,
            extent_checks: Vec::new(),
        };
        for function in prelude {
            let name = function.name.name.clone();
            checker.declare(&name, Symbol::Function(function));
        }
        checker
    }

    pub(super) fn declare(&mut self, name: &str, symbol: Symbol) {
        self.scope.insert_global(name, symbol);
    }

    pub(super) fn global(&self, name: &str) -> Option<&Symbol> {
        self.scope.global(name)
    }

    pub(super) fn globals(&self) -> impl Iterator<Item = &Symbol> {
        self.scope.globals()
    }

    pub(super) fn was_read(&self, name: &str) -> bool {
        self.reads.contains(name)
    }

    pub(super) fn fresh_var(&mut self, hint: &str) -> IndexVar {
        self.fresh.var(hint)
    }

    /// `body` checked with each of `vars` bound to a new index variable.
    pub(super) fn with_vars(
        &mut self,
        vars: &[Ident],
        body: &Expr,
    ) -> Result<(Vec<IndexVar>, Term), SpecError> {
        self.scope.push(Boundary::Open);
        let bound = vars
            .iter()
            .map(|var| self.local_var(var))
            .collect::<Result<Vec<_>, _>>();
        let term = bound.and_then(|bound| Ok((bound, self.term(body)?)));
        self.scope.pop();
        term
    }

    /// The extent of the axes `var` is the whole subscript of, or `None` when it is the
    /// whole subscript of none.
    pub(super) fn subscripted_extent(
        &mut self,
        var: &IndexVar,
        span: Span,
    ) -> Result<Option<Extent>, SpecError> {
        match self.observed.contains_key(var) {
            true => self.inferred_range(var, span).map(Some),
            false => Ok(None),
        }
    }

    pub(super) fn lower(&mut self, term: &Term, index: &[IndexExpr]) -> Option<SpecExpr> {
        lower(&mut self.fresh, term, index)
    }

    pub(super) fn into_extent_checks(self) -> Vec<ExtentCheck> {
        self.extent_checks
    }
}

impl Checker {
    pub(super) fn term(&mut self, expr: &Expr) -> Result<Term, SpecError> {
        self.budget = self.budget.saturating_sub(1);
        if self.budget == 0 {
            return Err(err(expr.span, ErrorKind::TooLarge));
        }
        if self.depth == MAX_INLINED_DEPTH {
            return Err(err(expr.span, ErrorKind::TooDeep));
        }

        self.depth += 1;
        let term = self.unbounded_term(expr);
        self.depth -= 1;
        match term? {
            term if term.depth > MAX_INLINED_DEPTH => Err(err(expr.span, ErrorKind::TooDeep)),
            term => Ok(term),
        }
    }

    fn unbounded_term(&mut self, expr: &Expr) -> Result<Term, SpecError> {
        match &expr.kind {
            ExprKind::Int(value) => {
                let value = i64::try_from(*value)
                    .map_err(|_| err(expr.span, ErrorKind::IntegerOverflow))?;
                Ok(Term::scalar(TermKind::Int(value), Domain::Integer))
            }
            ExprKind::Float(value) => Ok(Term::scalar(TermKind::Real(*value), Domain::Value)),
            ExprKind::Name(name) => self.name(name, expr.span),
            ExprKind::Tuple(_) => Err(err(expr.span, ErrorKind::MisplacedTuple)),
            ExprKind::Compare(..) => Err(err(expr.span, ErrorKind::ComparisonOutsideWhere)),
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
            false => Err(err(expr.span, ErrorKind::NotAnInteger(context))),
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
            .ok_or_else(|| err(expr.span, ErrorKind::NotAnExtent(context)))
    }

    /// Requires a slice's `end` not to pass the `axis` it slices: now when both are
    /// constants, otherwise once dims have values.
    fn require_within(&mut self, end: &Extent, axis: &Extent, span: Span) -> Result<(), SpecError> {
        match (end.constant(), axis.constant()) {
            (Some(end), Some(extent)) if end > extent => {
                Err(err(span, ErrorKind::SliceBeyondAxis { end, extent }))
            }
            (Some(_), Some(_)) => Ok(()),
            _ => {
                let (end, extent) = (end.expr().clone(), axis.expr().clone());
                let requirement = Requirement::WithinAxis { end, extent };
                self.extent_checks.push(ExtentCheck { requirement, span });
                Ok(())
            }
        }
    }

    /// Requires `extent` not to be negative: now when it is a constant, otherwise once
    /// dims have values.
    fn require_non_negative(&mut self, extent: &Extent, span: Span) -> Result<(), SpecError> {
        match extent.constant() {
            Some(value) if value < 0 => Err(err(span, ErrorKind::NegativeSize(value))),
            Some(_) => Ok(()),
            None => {
                let requirement = Requirement::NonNegative(extent.expr().clone());
                self.extent_checks.push(ExtentCheck { requirement, span });
                Ok(())
            }
        }
    }

    fn name(&mut self, name: &str, span: Span) -> Result<Term, SpecError> {
        if name == "unwritten" {
            return Ok(Term::scalar(TermKind::Unwritten, Domain::Value));
        }

        let symbol = match self.scope.lookup(name) {
            Found::Local(Local::Var(var)) => {
                return Ok(Term::scalar(TermKind::Var(var.clone()), Domain::Integer));
            }
            Found::Local(Local::Argument(term)) => return Ok(term.clone()),
            Found::Global(symbol) => symbol.clone(),
            Found::Missing => return Err(err(span, ErrorKind::UnknownName(name.to_string()))),
        };

        match symbol {
            Symbol::Dim(dim) => Ok(Term::scalar(TermKind::Dim(dim), Domain::Integer)),
            Symbol::Param(param) => Ok(Term::scalar(TermKind::Param(param), Domain::Value)),
            Symbol::Function(_) => Err(err(span, ErrorKind::UnknownName(name.to_string()))),
            Symbol::Tensor(info) => {
                self.read(&info, span)?;
                let shape = info
                    .shape
                    .iter()
                    .cloned()
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| err(span, ErrorKind::UnknownShape(name.to_string())))?;
                let kind = TermKind::Tensor(info.name.clone());
                Ok(Term::new(kind, shape, info.domain))
            }
        }
    }

    /// Records a read of `info`, which must already hold its value.
    fn read(&mut self, info: &TensorInfo, span: Span) -> Result<(), SpecError> {
        if info.definedness == Definedness::Undefined {
            let name = info.name.0.clone();
            return Err(err(span, ErrorKind::UsedBeforeDefinition(name)));
        }
        self.reads.insert(info.name.0.clone());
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
        if op == BinaryOperator::Pow {
            return self.power(left, right);
        }

        let (left, right) = (self.term(left)?, self.term(right)?);
        if op == BinaryOperator::MatMul {
            return matmul(left, right, span);
        }

        let integers = left.domain == Domain::Integer && right.domain == Domain::Integer;
        let integer_op = match op {
            BinaryOperator::Add => Some(IndexOp::Add),
            BinaryOperator::Sub => Some(IndexOp::Sub),
            BinaryOperator::Mul => Some(IndexOp::Mul),
            BinaryOperator::FloorDiv => Some(IndexOp::FloorDiv),
            BinaryOperator::Mod => Some(IndexOp::Mod),
            _ => None,
        };

        match (integer_op, integers) {
            (Some(op), true) => elementwise_integer(op, left, right, span),
            (Some(IndexOp::FloorDiv | IndexOp::Mod), false) => Err(err(
                span,
                ErrorKind::NotAnInteger("each operand of '//' and '%'"),
            )),
            _ => {
                let op = match op {
                    BinaryOperator::Add => BinaryOp::Add,
                    BinaryOperator::Sub => BinaryOp::Sub,
                    BinaryOperator::Mul => BinaryOp::Mul,
                    BinaryOperator::Div => BinaryOp::Div,
                    BinaryOperator::BitAnd => BinaryOp::BitAnd,
                    BinaryOperator::BitOr => BinaryOp::BitOr,
                    BinaryOperator::BitXor => BinaryOp::BitXor,
                    BinaryOperator::Shl => BinaryOp::Shl,
                    BinaryOperator::Shr => BinaryOp::Shr,
                    BinaryOperator::FloorDiv
                    | BinaryOperator::Mod
                    | BinaryOperator::Pow
                    | BinaryOperator::MatMul => unreachable!("handled above"),
                };
                elementwise(op, left, right, span)
            }
        }
    }

    /// `base ** n` for a constant integer `n`: `n` factors of `base`.
    fn power(&mut self, base: &Expr, exponent: &Expr) -> Result<Term, SpecError> {
        let invalid = || err(exponent.span, ErrorKind::InvalidExponent);
        let n = self
            .integer_scalar(exponent, "an exponent")
            .ok()
            .and_then(|n| n.as_extent())
            .and_then(|n| n.constant())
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
        let named = match &base.kind {
            ExprKind::Name(name) => match self.scope.lookup(name) {
                Found::Global(Symbol::Tensor(info)) => Some(info.clone()),
                _ => None,
            },
            _ => None,
        };

        let (base, base_shape, domain) = match named {
            Some(info) => {
                self.read(&info, base.span)?;
                let base = SubscriptBase::Tensor(info.name.clone());
                (base, info.shape, info.domain)
            }
            None => {
                let term = self.term(base)?;
                let shape = term.shape.iter().cloned().map(Some).collect();
                let domain = term.domain;
                (SubscriptBase::Term(Box::new(term)), shape, domain)
            }
        };

        if items.len() > base_shape.len() {
            let (rank, found) = (base_shape.len(), items.len());
            return Err(err(span, ErrorKind::TooManySubscripts { rank, found }));
        }

        let mut checked = Vec::with_capacity(items.len());
        let mut shape = Vec::new();
        for (item, axis) in items.iter().zip(&base_shape) {
            checked.push(self.subscript_item(item, axis.as_ref(), &mut shape, span)?);
        }
        let gathers = checked
            .iter()
            .filter(|i| matches!(i, Item::Gather(_)))
            .count();
        if gathers > 1 {
            return Err(err(span, ErrorKind::TwoTensorSubscripts));
        }
        if gathers == 1 && !positions_adjacent(&checked) {
            return Err(err(span, ErrorKind::ReorderedGather));
        }
        let reads_elements = checked.iter().any(|i| !matches!(i, Item::Slice { .. }));
        if matches!(base, SubscriptBase::Term(_)) && reads_elements {
            return Err(err(span, ErrorKind::SubscriptedExpression));
        }

        for axis in &base_shape[items.len()..] {
            let extent = axis
                .clone()
                .ok_or_else(|| err(span, ErrorKind::UnknownShape(base_name(&base))))?;
            shape.push(extent);
        }

        let kind = TermKind::Subscript {
            base,
            items: checked,
        };
        Ok(Term::new(kind, shape, domain))
    }

    fn subscript_item(
        &mut self,
        item: &SubscriptItem,
        axis: Option<&Extent>,
        shape: &mut Vec<Extent>,
        span: Span,
    ) -> Result<Item, SpecError> {
        match item {
            SubscriptItem::At(expr) => {
                let position = self.term(expr)?;
                if position.domain != Domain::Integer {
                    return Err(err(expr.span, ErrorKind::NotAnInteger("a subscript")));
                }

                if let (TermKind::Var(var), Some(extent)) = (position.kind.as_ref(), axis) {
                    self.observed
                        .entry(var.clone())
                        .or_default()
                        .push(extent.clone());
                }
                match position.rank() {
                    0 => Ok(Item::At(position)),
                    _ => {
                        shape.extend(position.shape.iter().cloned());
                        Ok(Item::Gather(position))
                    }
                }
            }
            SubscriptItem::Slice { start, end } => {
                let start = match start {
                    Some(start) => {
                        let bound = self.extent(start, "a slice bound")?;
                        self.require_non_negative(&bound, start.span)?;
                        bound
                    }
                    None => Extent::int(0),
                };
                let end = match end {
                    Some(bound) => {
                        let end = self.extent(bound, "a slice bound")?;
                        if let Some(axis) = axis {
                            self.require_within(&end, axis, bound.span)?;
                        }
                        end
                    }
                    None => axis.cloned().ok_or_else(|| {
                        err(
                            span,
                            ErrorKind::UnknownShape("the sliced tensor".to_string()),
                        )
                    })?,
                };

                let extent = match start.expr() {
                    IndexExpr::Int(0) => end,
                    _ => Extent::binary(IndexOp::Sub, &end, &start),
                };
                self.require_non_negative(&extent, span)?;
                shape.push(extent);
                Ok(Item::Slice {
                    start: start.expr().clone(),
                })
            }
        }
    }

    fn attribute(
        &mut self,
        base: &Expr,
        name: &crate::syntax::ast::Ident,
    ) -> Result<Term, SpecError> {
        if name.name != "T" {
            return Err(err(
                name.span,
                ErrorKind::UnknownName(format!(".{}", name.name)),
            ));
        }

        let base = self.term(base)?;
        if base.rank() != 2 {
            return Err(err(name.span, ErrorKind::TransposeRank(base.rank())));
        }
        Ok(permute(base, vec![1, 0]))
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

        self.scope.push(Boundary::Open);
        let loops = self.bind_generators(generators);
        let body = loops.and_then(|loops| Ok((loops, self.term(body)?)));
        self.scope.pop();
        let (loops, body) = body?;

        let mut ranges = Vec::with_capacity(loops.len());
        for (var, explicit, generator) in loops {
            let (start, end) = match explicit {
                Some(range) => range,
                None => {
                    let zero = Term::scalar(TermKind::Int(0), Domain::Integer);
                    let extent = self.inferred_range(&var, generator.span)?;
                    (
                        zero,
                        Term::scalar(TermKind::Extent(extent), Domain::Integer),
                    )
                }
            };
            ranges.push((var, start, end));
        }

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
            _ => Ok(reduced),
        }
    }

    /// Binds each generator's variable after checking its own range, so a later range may
    /// read an earlier variable.
    #[allow(clippy::type_complexity)]
    fn bind_generators<'g>(
        &mut self,
        generators: &'g [Generator],
    ) -> Result<Vec<(IndexVar, Option<(Term, Term)>, &'g Generator)>, SpecError> {
        let mut loops = Vec::with_capacity(generators.len());
        for generator in generators {
            let range = match &generator.range {
                None => None,
                Some(bounds) => {
                    let mut bounds = bounds
                        .iter()
                        .map(|b| self.integer_scalar(b, "a range bound"))
                        .collect::<Result<Vec<_>, _>>()?;
                    let end = bounds.pop().expect("a range has an end");
                    let start = bounds
                        .pop()
                        .unwrap_or_else(|| Term::scalar(TermKind::Int(0), Domain::Integer));
                    Some((start, end))
                }
            };

            let var = self.local_var(&generator.var)?;
            loops.push((var, range, generator));
        }
        Ok(loops)
    }

    /// Binds `ident` to a fresh variable; a global or builtin of the same name would be
    /// ambiguous.
    fn local_var(&mut self, ident: &crate::syntax::ast::Ident) -> Result<IndexVar, SpecError> {
        if self.scope.global(&ident.name).is_some() || reserved(&ident.name) {
            return Err(err(
                ident.span,
                ErrorKind::DuplicateName(ident.name.clone()),
            ));
        }

        let var = self.fresh.var(&ident.name);
        self.scope.bind(&ident.name, Local::Var(var.clone()));
        Ok(var)
    }

    /// The one extent every axis `var` is the whole subscript of.
    fn inferred_range(&mut self, var: &IndexVar, span: Span) -> Result<Extent, SpecError> {
        let observed = self.observed.remove(var).unwrap_or_default();
        let Some(first) = observed.first() else {
            return Err(err(span, ErrorKind::UnknownRange(var.written())));
        };

        match observed.iter().find(|extent| *extent != first) {
            None => Ok(first.clone()),
            Some(other) => Err(err(
                span,
                ErrorKind::ConflictingRanges {
                    var: var.written(),
                    first: first.to_string(),
                    second: other.to_string(),
                },
            )),
        }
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

/// Whether a reduction divides its total by its count, as `mean` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mean {
    Total,
    Average,
}

/// Whether `name` means something to the language itself, so a spec cannot bind it.
pub(crate) fn reserved(name: &str) -> bool {
    BUILTINS.contains(&name) || name == "unwritten"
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
        let bounds = generator.range.iter().flatten();
        if bounds.into_iter().any(|bound| bound.reads_any(&earlier)) {
            return Err(err(generator.span, ErrorKind::DependentMeanRange));
        }
    }
    Ok(())
}

fn base_name(base: &SubscriptBase) -> String {
    match base {
        SubscriptBase::Tensor(name) => name.0.clone(),
        SubscriptBase::Term(_) => "the subscripted expression".to_string(),
    }
}
