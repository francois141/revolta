//! Calls: builtins, which the language defines, and functions, which the prelude or the
//! spec defines in the language itself.

use std::collections::HashMap;
use std::rc::Rc;

use revolta_common::span::Span;

use crate::core::{BinaryOp, IndexOp, ReduceOp};
use crate::error::{Arity, ErrorKind, SpecError};
use crate::limits::MAX_CAT_PARTS;
use crate::syntax::ast::{Argument, Expr, ExprKind, Generator, Parameter, UnaryOperator};

use crate::resolve::scope::{Boundary, Found, FunctionDef, Local, Origin, Symbol};
use crate::resolve::shape::{Extent, render};
use crate::resolve::term::{Domain, Term, TermKind, broadcast_all, elementwise, matmul, unary};

use super::Checker;
use super::builtin::{Builtin, Mean};

/// A call's arguments, positional in order and keyword by name.
pub(super) struct Arguments<'a> {
    pub positional: Vec<&'a Expr>,
    pub keywords: HashMap<&'a str, &'a Expr>,
}

/// Sorts a call's arguments as Python does: positional ones first, each keyword one of
/// `allowed` and given once.
pub(super) fn arguments<'a>(
    function: &str,
    args: &'a [Argument],
    allowed: &[&str],
) -> Result<Arguments<'a>, SpecError> {
    let mut sorted = Arguments {
        positional: Vec::new(),
        keywords: HashMap::new(),
    };

    for arg in args {
        match &arg.keyword {
            None if !sorted.keywords.is_empty() => {
                return Err(SpecError::at(
                    arg.value.span,
                    ErrorKind::PositionalAfterKeyword,
                ));
            }
            None => sorted.positional.push(&arg.value),
            Some(keyword) if allowed.contains(&keyword.name.as_str()) => {
                if sorted.keywords.insert(&keyword.name, &arg.value).is_some() {
                    return Err(repeated(function, &keyword.name, keyword.span));
                }
            }
            Some(keyword) => {
                let (function, keyword) = (function.to_string(), keyword.name.clone());
                return Err(SpecError::at(
                    arg.value.span,
                    ErrorKind::UnknownKeyword { function, keyword },
                ));
            }
        }
    }
    Ok(sorted)
}

fn repeated(function: &str, argument: &str, span: Span) -> SpecError {
    let (function, argument) = (function.to_string(), argument.to_string());
    SpecError::at(span, ErrorKind::RepeatedArgument { function, argument })
}

fn count(function: &str, expected: Arity, found: usize, span: Span) -> SpecError {
    let function = function.to_string();
    let kind = ErrorKind::ArgumentCount {
        function,
        expected,
        found,
    };
    SpecError::at(span, kind)
}

fn missing(function: &str, parameter: &str, span: Span) -> SpecError {
    let (function, parameter) = (function.to_string(), parameter.to_string());
    SpecError::at(
        span,
        ErrorKind::MissingArgument {
            function,
            parameter,
        },
    )
}

/// An integer literal, possibly negated, as an axis is written.
pub(super) fn literal(expr: &Expr) -> Option<i64> {
    match &expr.kind {
        ExprKind::Int(value) => i64::try_from(*value).ok(),
        ExprKind::Unary(UnaryOperator::Neg, operand) => literal(operand).map(|v| -v),
        _ => None,
    }
}

/// An axis of a tensor of `rank` axes, counted from the end when negative.
pub(super) fn axis(expr: &Expr, rank: usize) -> Result<usize, SpecError> {
    let not_literal = || SpecError::at(expr.span, ErrorKind::NotAnInteger("an axis"));
    let value = literal(expr).ok_or_else(not_literal)?;
    existing_axis(value, rank, expr.span)
}

/// `dim=d` when given, else the axis `default`.
fn axis_or(dim: Option<&&Expr>, default: i64, rank: usize, span: Span) -> Result<usize, SpecError> {
    match dim {
        Some(dim) => axis(dim, rank),
        None => existing_axis(default, rank, span),
    }
}

fn existing_axis(value: i64, rank: usize, span: Span) -> Result<usize, SpecError> {
    let normalized = match value < 0 {
        true => value + rank as i64,
        false => value,
    };
    match (0..rank as i64).contains(&normalized) {
        true => Ok(normalized as usize),
        false => Err(SpecError::at(
            span,
            ErrorKind::InvalidAxis { axis: value, rank },
        )),
    }
}

/// `dim=1` or `dim=(2, 4)`: distinct axes, ascending.
fn axes(expr: &Expr, rank: usize) -> Result<Vec<usize>, SpecError> {
    let listed = match &expr.kind {
        ExprKind::Tuple(items) => items.iter().collect(),
        _ => vec![expr],
    };

    let mut axes = Vec::with_capacity(listed.len());
    for item in listed {
        let axis = axis(item, rank)?;
        if axes.contains(&axis) {
            return Err(SpecError::at(item.span, ErrorKind::RepeatedAxis(axis)));
        }
        axes.push(axis);
    }
    axes.sort_unstable();
    Ok(axes)
}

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
        let reduces = matches!(builtin, Builtin::Reduce(..));
        if !reduces && !generators.is_empty() {
            return Err(SpecError::at(span, ErrorKind::MisplacedGenerator));
        }

        match builtin {
            Builtin::Unary(op) => {
                let [arg] = self.positional(name, args, span)?;
                Ok(unary(op, arg))
            }
            Builtin::Reduce(op, mean) => self.reduction(name, op, mean, args, generators, span),
            Builtin::Matmul => {
                let [a, b] = self.positional(name, args, span)?;
                matmul(a, b, span)
            }
            Builtin::Where => self.where_(args, span),
            Builtin::Softmax => self.softmax(args, span),
            Builtin::Gather => self.gather(args, span),
            Builtin::Cat => self.cat(args, span),
        }
    }

    /// `sum(x[k] for k)` over a body, `max(a, b)` of two tensors, or `sum(x, dim=1)` over
    /// the axes of one.
    fn reduction(
        &mut self,
        name: &str,
        op: ReduceOp,
        mean: Mean,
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
            return self.generate(op, mean, body, generators);
        }

        match (pairwise(op), positional_count(args)) {
            (Some(op), 2) => {
                let [a, b] = self.positional(name, args, span)?;
                elementwise(op, a, b, span)
            }
            _ => self.reduce(name, op, mean, args, span),
        }
    }

    /// Exactly `N` positional arguments, checked.
    fn positional<const N: usize>(
        &mut self,
        name: &str,
        args: &[Argument],
        span: Span,
    ) -> Result<[Term; N], SpecError> {
        let call = arguments(name, args, &[])?;
        if call.positional.len() != N {
            return Err(count(name, Arity::Exactly(N), call.positional.len(), span));
        }

        let terms = call
            .positional
            .into_iter()
            .map(|arg| self.term(arg))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(terms.try_into().expect("N terms"))
    }

    /// `sum(x)`, `mean(x, dim=1)`: a whole tensor reduced over some or all of its axes.
    fn reduce(
        &mut self,
        name: &str,
        op: ReduceOp,
        mean: Mean,
        args: &[Argument],
        span: Span,
    ) -> Result<Term, SpecError> {
        let call = arguments(name, args, &["dim"])?;
        let [arg] = call.positional[..] else {
            return Err(count(name, Arity::Exactly(1), call.positional.len(), span));
        };

        let arg = self.term(arg)?;
        let axes = match call.keywords.get("dim") {
            Some(dims) => Some(axes(dims, arg.rank())?),
            None => None,
        };
        Ok(self.reduce_axes(op, mean, arg, axes))
    }

    fn where_(&mut self, args: &[Argument], span: Span) -> Result<Term, SpecError> {
        let call = arguments("where", args, &[])?;
        let [condition, then, otherwise] = call.positional[..] else {
            return Err(count(
                "where",
                Arity::Exactly(3),
                call.positional.len(),
                span,
            ));
        };
        let ExprKind::Compare(op, lhs, rhs) = &condition.kind else {
            return Err(SpecError::at(
                condition.span,
                ErrorKind::ConditionNotComparison,
            ));
        };

        let operands = [
            self.term(lhs)?,
            self.term(rhs)?,
            self.term(then)?,
            self.term(otherwise)?,
        ];
        let shape = broadcast_all(&operands.each_ref(), span)?;
        let kind = TermKind::Where {
            op: *op,
            operands: Box::new(operands),
        };
        Ok(Term::new(kind, shape, Domain::Value))
    }

    fn softmax(&mut self, args: &[Argument], span: Span) -> Result<Term, SpecError> {
        let call = arguments("softmax", args, &["dim"])?;
        let [arg] = call.positional[..] else {
            return Err(count(
                "softmax",
                Arity::Exactly(1),
                call.positional.len(),
                span,
            ));
        };
        let arg = self.term(arg)?;
        let axis = axis_or(call.keywords.get("dim"), -1, arg.rank(), span)?;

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
        let call = arguments("gather", args, &["dim"])?;
        let [source, index] = call.positional[..] else {
            return Err(count(
                "gather",
                Arity::Exactly(2),
                call.positional.len(),
                span,
            ));
        };
        let dim = call
            .keywords
            .get("dim")
            .ok_or_else(|| missing("gather", "dim", span))?;

        let (source, index) = (self.term(source)?, self.term(index)?);
        if index.domain != Domain::Integer {
            let error = ErrorKind::NotAnInteger("the index of 'gather'");
            return Err(SpecError::at(span, error));
        }

        let axis = axis(dim, source.rank())?;
        let same_elsewhere = source.rank() == index.rank()
            && (0..source.rank()).all(|a| a == axis || source.shape[a] == index.shape[a]);
        if !same_elsewhere {
            let (left, right) = (render(&source.shape), render(&index.shape));
            return Err(SpecError::at(
                span,
                ErrorKind::ShapeMismatch { left, right },
            ));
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
        let call = arguments("cat", args, &["dim"])?;
        let found = call.positional.len();
        if !(1..=MAX_CAT_PARTS).contains(&found) {
            return Err(count("cat", Arity::Between(1, MAX_CAT_PARTS), found, span));
        }

        let parts = call
            .positional
            .iter()
            .map(|part| self.term(part))
            .collect::<Result<Vec<_>, _>>()?;
        let rank = parts[0].rank();
        let axis = axis_or(call.keywords.get("dim"), 0, rank, span)?;

        for part in &parts[1..] {
            let matches = part.rank() == rank
                && (0..rank).all(|a| a == axis || part.shape[a] == parts[0].shape[a]);
            if !matches {
                let (left, right) = (render(&parts[0].shape), render(&part.shape));
                return Err(SpecError::at(
                    span,
                    ErrorKind::ShapeMismatch { left, right },
                ));
            }
        }

        let mut shape = parts[0].shape.clone();
        shape[axis] = parts[1..].iter().fold(shape[axis].clone(), |total, part| {
            Extent::binary(IndexOp::Add, &total, &part.shape[axis])
        });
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

        let allowed: Vec<&str> = function
            .params
            .iter()
            .map(|p| p.name.name.as_str())
            .collect();
        let call = arguments(name, args, &allowed)?;
        let found = call.positional.len();
        if found > function.params.len() {
            let expected = Arity::AtMost(function.params.len());
            return Err(count(name, expected, found, span));
        }

        let mut bound = Vec::with_capacity(function.params.len());
        for (position, param) in function.params.iter().enumerate() {
            let keyword = call.keywords.get(param.name.name.as_str()).copied();
            let given = match (call.positional.get(position).copied(), keyword) {
                (Some(_), Some(again)) => return Err(repeated(name, &param.name.name, again.span)),
                (positional, keyword) => positional.or(keyword),
            };
            let value = match given {
                Some(arg) => Some(self.term(arg)?),
                None => None,
            };
            bound.push((param, value));
        }

        if function.origin == Origin::Spec {
            self.findings.reads.insert(name.clone());
        }
        self.calls.push(Rc::clone(&function));
        let result = self.in_frame(Boundary::Function, |checker| {
            checker.function_body(&function, bound, span)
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
        function: &FunctionDef,
        bound: Vec<(&Parameter, Option<Term>)>,
        span: Span,
    ) -> Result<Term, SpecError> {
        let mut values = Vec::with_capacity(bound.len());
        for (param, value) in bound {
            let value = match (value, &param.default) {
                (Some(value), _) => value,
                (None, Some(default)) => self.term(default)?,
                (None, None) => return Err(missing(&function.name.name, &param.name.name, span)),
            };
            values.push((param, value));
        }

        for (param, value) in values {
            self.locals.bind(&param.name.name, Local::Argument(value));
        }
        self.term(&function.body)
    }
}

fn no_generators(generators: &[Generator], span: Span) -> Result<(), SpecError> {
    match generators.is_empty() {
        true => Ok(()),
        false => Err(SpecError::at(span, ErrorKind::MisplacedGenerator)),
    }
}

/// The operation `max(a, b)` or `min(a, b)` applies to two tensors.
fn pairwise(op: ReduceOp) -> Option<BinaryOp> {
    match op {
        ReduceOp::Sum => None,
        ReduceOp::Max => Some(BinaryOp::Max),
        ReduceOp::Min => Some(BinaryOp::Min),
    }
}

fn positional_count(args: &[Argument]) -> usize {
    args.iter().filter(|arg| arg.keyword.is_none()).count()
}
