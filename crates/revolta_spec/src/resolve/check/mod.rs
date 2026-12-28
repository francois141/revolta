//! Expressions to terms: names resolved, shapes computed and checked, and the range of
//! each bare `for` inferred from the subscripts its variable appears in.

mod arguments;
mod builtin;
mod calls;
mod methods;
mod operators;
mod reductions;
mod subscripts;

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use revolta_common::span::Span;

use crate::core::{ExtentCheck, Fresh, IndexVar, Requirement};
use crate::error::{ErrorKind, SpecError};
use crate::limits::{MAX_CHECKED_EXPRESSIONS, MAX_INLINED_DEPTH};
use crate::syntax::ast::{Expr, ExprKind, Ident};

use super::scope::{
    Boundary, Definedness, Found, FunctionDef, Globals, Local, Locals, Symbol, TensorInfo,
};
use super::shape::Extent;
use super::term::{Domain, Term, TermKind};

use builtin::reserved;

pub(super) use builtin::bindable;
pub(super) use reductions::agreed_extent;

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
        let term = term?;
        if term.depth > MAX_INLINED_DEPTH {
            return Err(SpecError::at(expr.span, ErrorKind::InlinedTooDeep));
        }
        Ok(term)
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
                Ok(Term::int(value))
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
        if term.domain == Domain::Integer && term.rank() == 0 {
            Ok(term)
        } else {
            Err(SpecError::at(expr.span, ErrorKind::NotAnInteger(context)))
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

        let error = |kind: fn(String) -> ErrorKind| SpecError::at(span, kind(name.to_string()));
        match self.lookup(name) {
            Found::Local(Local::Var(var)) => {
                Ok(Term::scalar(TermKind::Var(var.clone()), Domain::Integer))
            }
            Found::Local(Local::Argument(term)) => Ok(term.clone()),
            Found::Global(Symbol::Dim(dim)) => {
                Ok(Term::scalar(TermKind::Dim(dim.clone()), Domain::Integer))
            }
            Found::Global(Symbol::Param(param)) => {
                Ok(Term::scalar(TermKind::Param(param.clone()), Domain::Value))
            }
            Found::Global(Symbol::Tensor(info)) => {
                let info = info.clone();
                self.whole_tensor(info, span)
            }
            Found::Global(Symbol::Function(_)) => Err(error(ErrorKind::FunctionAsValue)),
            Found::Missing if reserved(name) => Err(error(ErrorKind::FunctionAsValue)),
            Found::Missing => Err(error(ErrorKind::UnknownName)),
        }
    }

    fn whole_tensor(&mut self, info: TensorInfo, span: Span) -> Result<Term, SpecError> {
        self.record_read(&info, span)?;
        let Some(shape) = info.shape.into_iter().collect::<Option<Vec<_>>>() else {
            return Err(SpecError::at(span, ErrorKind::UnknownShape(info.name)));
        };
        Ok(Term::new(TermKind::Tensor(info.name), shape, info.domain))
    }

    /// Records a read of `info`, which must already hold its value.
    fn record_read(&mut self, info: &TensorInfo, span: Span) -> Result<(), SpecError> {
        if info.definedness == Definedness::Undefined {
            let name = info.name.clone();
            return Err(SpecError::at(span, ErrorKind::UsedBeforeDefinition(name)));
        }
        self.findings.reads.insert(info.name.0.clone());
        Ok(())
    }

    /// Binds `ident` to a fresh variable; a name already visible here, or one the
    /// language reserves, would be ambiguous.
    fn local_var(&mut self, ident: &Ident) -> Result<IndexVar, SpecError> {
        bindable(ident)?;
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
}
