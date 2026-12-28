//! Calls: builtins, which the language defines, and functions, which the prelude or the
//! spec defines in the language itself.

use std::rc::Rc;

use revolta_common::span::Span;

use crate::core::IndexOp;
use crate::error::{Arity, ErrorKind, SpecError};
use crate::limits::MAX_CAT_PARTS;
use crate::syntax::ast::{Argument, Expr, ExprKind, Generator, Parameter};

use crate::resolve::scope::{Boundary, Found, FunctionDef, Local, Origin, Symbol};
use crate::resolve::shape::{Extent, mismatch, same_except_along};
use crate::resolve::term::{Domain, Term, TermKind, broadcast_all, matmul, unary};

use super::Checker;
use super::arguments::{Arguments, axis};
use super::builtin::Builtin;

impl Checker<'_> {
    pub(super) fn call(
        &mut self,
        callee: &Expr,
        args: &[Argument],
        generators: &[Generator],
        span: Span,
    ) -> Result<Term, SpecError> {
        match &callee.kind {
            ExprKind::Name(name) => match (self.lookup(name), Builtin::named(name)) {
                (Found::Global(Symbol::Function(function)), _) => {
                    let function = Rc::clone(function);
                    no_generators(generators, span)?;
                    self.apply(function, args, span)
                }
                (Found::Missing, Some(builtin)) => {
                    self.builtin(name, builtin, args, generators, span)
                }
                (Found::Missing, None) if name == "range" => {
                    Err(SpecError::at(callee.span, ErrorKind::MisplacedRange))
                }
                (Found::Local(_) | Found::Global(_) | Found::Missing, _) => {
                    let name = name.clone();
                    Err(SpecError::at(callee.span, ErrorKind::UnknownFunction(name)))
                }
            },
            ExprKind::Attribute { base, name } => {
                no_generators(generators, span)?;
                self.method(base, name, args, span)
            }
            _ => {
                let name = "this expression".to_string();
                Err(SpecError::at(callee.span, ErrorKind::UnknownFunction(name)))
            }
        }
    }

    fn builtin(
        &mut self,
        name: &str,
        builtin: Builtin,
        args: &[Argument],
        generators: &[Generator],
        span: Span,
    ) -> Result<Term, SpecError> {
        if !matches!(builtin, Builtin::Reduce(_)) {
            no_generators(generators, span)?;
        }

        match builtin {
            Builtin::Reduce(reducer) => self.reduction(name, reducer, args, generators, span),
            Builtin::Unary(op) => {
                let [arg] = self.operands(name, args, span)?;
                Ok(unary(op, arg))
            }
            Builtin::Matmul => {
                let [a, b] = self.operands(name, args, span)?;
                matmul(a, b, span)
            }
            Builtin::Where => self.select(args, span),
            Builtin::Softmax => self.softmax(args, span),
            Builtin::Gather => self.gather(args, span),
            Builtin::Cat => self.cat(args, span),
        }
    }

    /// Exactly `N` positional arguments, checked.
    pub(super) fn operands<const N: usize>(
        &mut self,
        name: &str,
        args: &[Argument],
        span: Span,
    ) -> Result<[Term; N], SpecError> {
        let call = Arguments::sorted(name, args, &[], span)?;
        self.terms(call.exactly()?)
    }

    fn terms<const N: usize>(&mut self, exprs: [&Expr; N]) -> Result<[Term; N], SpecError> {
        let terms = exprs
            .into_iter()
            .map(|expr| self.term(expr))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(terms.try_into().expect("one term per expression"))
    }

    /// `where(lhs < rhs, then, otherwise)`.
    fn select(&mut self, args: &[Argument], span: Span) -> Result<Term, SpecError> {
        let call = Arguments::sorted("where", args, &[], span)?;
        let [condition, then, otherwise] = call.exactly()?;
        let ExprKind::Compare(op, lhs, rhs) = &condition.kind else {
            let kind = ErrorKind::ConditionNotComparison;
            return Err(SpecError::at(condition.span, kind));
        };

        let operands: [Term; 4] = self.terms([lhs, rhs, then, otherwise])?;
        let shape = broadcast_all(&operands.each_ref(), span)?;
        let kind = TermKind::Where {
            op: *op,
            operands: Box::new(operands),
        };
        Ok(Term::new(kind, shape, Domain::Value))
    }

    fn softmax(&mut self, args: &[Argument], span: Span) -> Result<Term, SpecError> {
        let call = Arguments::sorted("softmax", args, &["dim"], span)?;
        let [arg] = call.exactly()?;
        let arg = self.term(arg)?;
        let axis = call.axis_or(-1, arg.rank())?;

        let shape = arg.shape.clone();
        let kind = TermKind::Softmax {
            arg: Box::new(arg),
            axis,
        };
        Ok(Term::new(kind, shape, Domain::Value))
    }

    /// `gather(source, index, dim=d)`, as `torch.gather`: `index` gives, at each element,
    /// the position along `d` to read.
    fn gather(&mut self, args: &[Argument], span: Span) -> Result<Term, SpecError> {
        let call = Arguments::sorted("gather", args, &["dim"], span)?;
        let operands = call.exactly()?;
        let dim = call.keyword("dim").ok_or_else(|| call.missing("dim"))?;

        let [source, index] = self.terms(operands)?;
        if index.domain != Domain::Integer {
            let kind = ErrorKind::NotAnInteger("the index of 'gather'");
            return Err(SpecError::at(span, kind));
        }

        let axis = axis(dim, source.rank())?;
        if !same_except_along(axis, &source.shape, &index.shape) {
            return Err(mismatch(&source.shape, &index.shape, span));
        }

        let shape = index.shape.clone();
        let kind = TermKind::Gather {
            source: Box::new(source),
            index: Box::new(index),
            axis,
        };
        Ok(Term::new(kind, shape, Domain::Value))
    }

    /// `cat(a, b, ..., dim=d)`: the parts laid end to end along `d`.
    fn cat(&mut self, args: &[Argument], span: Span) -> Result<Term, SpecError> {
        let call = Arguments::sorted("cat", args, &["dim"], span)?;
        if !(1..=MAX_CAT_PARTS).contains(&call.positional.len()) {
            return Err(call.miscounted(Arity::Between(1, MAX_CAT_PARTS)));
        }

        let parts = call
            .positional
            .iter()
            .map(|part| self.term(part))
            .collect::<Result<Vec<_>, _>>()?;
        let axis = call.axis_or(0, parts[0].rank())?;

        let mut shape = parts[0].shape.clone();
        for part in &parts[1..] {
            if !same_except_along(axis, &parts[0].shape, &part.shape) {
                return Err(mismatch(&parts[0].shape, &part.shape, span));
            }
            shape[axis] = Extent::binary(IndexOp::Add, &shape[axis], &part.shape[axis]);
        }

        let kind = TermKind::Cat { parts, axis };
        Ok(Term::new(kind, shape, Domain::Value))
    }

    /// A function's body checked with its parameters bound to the arguments, so it applies
    /// elementwise to tensors of any shape.
    fn apply(
        &mut self,
        function: Rc<FunctionDef>,
        args: &[Argument],
        span: Span,
    ) -> Result<Term, SpecError> {
        self.callable(&function, span)?;
        let name = &function.name.name;
        let parameters: Vec<&str> = function
            .params
            .iter()
            .map(|param| param.name.name.as_str())
            .collect();

        let call = Arguments::sorted(name, args, &parameters, span)?;
        if call.positional.len() > parameters.len() {
            return Err(call.miscounted(Arity::AtMost(parameters.len())));
        }

        let mut given = Vec::with_capacity(parameters.len());
        for (position, param) in function.params.iter().enumerate() {
            let argument = call.parameter(position, &param.name.name)?;
            let value = argument.map(|arg| self.term(arg)).transpose()?;
            given.push((param, value));
        }

        if function.origin == Origin::Spec {
            self.findings.reads.insert(name.clone());
        }
        self.calls.push(Rc::clone(&function));
        let result = self.in_frame(Boundary::Function, |checker| {
            checker.function_body(&function.body, given, &call)
        });
        self.calls.pop();
        result
    }

    /// Checks that the function whose body is being checked may call `function`: only one
    /// defined before it, so no function calls itself, directly or through others.
    fn callable(&self, function: &FunctionDef, span: Span) -> Result<(), SpecError> {
        let Some(caller) = self.calls.last() else {
            return Ok(());
        };
        let name = function.name.name.clone();
        if caller.name.name == name {
            return Err(SpecError::at(span, ErrorKind::RecursiveFunction(name)));
        }
        if function.defined_before(caller) {
            return Ok(());
        }

        let caller = caller.name.name.clone();
        let kind = ErrorKind::CalledBeforeDefinition {
            caller,
            function: name,
        };
        Err(SpecError::at(span, kind))
    }

    /// Binds each parameter to its argument, or else to its default, then checks the body.
    /// Defaults are checked before any parameter is bound, so none reads another.
    fn function_body(
        &mut self,
        body: &Expr,
        given: Vec<(&Parameter, Option<Term>)>,
        call: &Arguments,
    ) -> Result<Term, SpecError> {
        let mut bound = Vec::with_capacity(given.len());
        for (param, value) in given {
            let value = match (value, &param.default) {
                (Some(value), _) => value,
                (None, Some(default)) => self.term(default)?,
                (None, None) => return Err(call.missing(&param.name.name)),
            };
            bound.push((param, value));
        }

        for (param, value) in bound {
            self.locals.bind(&param.name.name, Local::Argument(value));
        }
        self.term(body)
    }
}

fn no_generators(generators: &[Generator], span: Span) -> Result<(), SpecError> {
    if generators.is_empty() {
        Ok(())
    } else {
        Err(SpecError::at(span, ErrorKind::MisplacedGenerator))
    }
}
