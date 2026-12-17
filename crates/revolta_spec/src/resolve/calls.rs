//! Calls: builtins, which the language defines, and functions, which the prelude or the
//! spec defines in the language itself.

use std::collections::HashMap;
use std::rc::Rc;

use revolta_common::span::Span;

use crate::core::{BinaryOp, ExtentCheck, IndexOp, ReduceOp, Requirement, UnaryOp};
use crate::error::{ErrorKind, SpecError};
use crate::syntax::ast::{Argument, Expr, ExprKind, Generator, Ident, UnaryOperator};

use super::check::{Checker, Mean, broadcast_all, elementwise, err, matmul, permute};
use super::scope::{Boundary, Found, FunctionDef, Local, Symbol};
use super::shape::{Extent, render};
use super::term::{Domain, Term, TermKind};

/// Every name the language itself gives a meaning to when called.
pub(crate) const BUILTINS: &[&str] = &[
    "exp", "log", "sqrt", "abs", "sign", "erf", "tanh", "popc", "where", "sum", "mean", "max",
    "min", "matmul", "softmax", "gather", "cat", "range",
];

/// A call's arguments, positional in order and keyword by name.
struct Arguments<'a> {
    positional: Vec<&'a Expr>,
    keywords: HashMap<&'a str, &'a Expr>,
}

fn arguments<'a>(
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
                return Err(err(arg.value.span, ErrorKind::PositionalAfterKeyword));
            }
            None => sorted.positional.push(&arg.value),
            Some(keyword) if allowed.contains(&keyword.name.as_str()) => {
                if sorted.keywords.insert(&keyword.name, &arg.value).is_some() {
                    return Err(repeated(function, &keyword.name, keyword.span));
                }
            }
            Some(keyword) => {
                let (function, keyword) = (function.to_string(), keyword.name.clone());
                return Err(err(
                    arg.value.span,
                    ErrorKind::UnknownKeyword { function, keyword },
                ));
            }
        }
    }
    Ok(sorted)
}

/// The most parts a `cat` joins: an element's formula chooses among them one by one.
const MAX_CAT_PARTS: usize = 64;

fn repeated(function: &str, argument: &str, span: Span) -> SpecError {
    let (function, argument) = (function.to_string(), argument.to_string());
    err(span, ErrorKind::RepeatedArgument { function, argument })
}

fn count(function: &str, expected: &str, found: usize, span: Span) -> SpecError {
    let (function, expected) = (function.to_string(), expected.to_string());
    err(
        span,
        ErrorKind::ArgumentCount {
            function,
            expected,
            found,
        },
    )
}

/// An integer literal, possibly negated, as an axis is written.
fn literal(expr: &Expr) -> Option<i64> {
    match &expr.kind {
        ExprKind::Int(value) => i64::try_from(*value).ok(),
        ExprKind::Unary(UnaryOperator::Neg, operand) => literal(operand).map(|v| -v),
        _ => None,
    }
}

/// An axis of a tensor of `rank` axes, counted from the end when negative.
fn axis(expr: &Expr, rank: usize) -> Result<usize, SpecError> {
    let value = literal(expr).ok_or_else(|| err(expr.span, ErrorKind::NotAnInteger("an axis")))?;
    let normalized = if value < 0 {
        value + rank as i64
    } else {
        value
    };
    match (0..rank as i64).contains(&normalized) {
        true => Ok(normalized as usize),
        false => Err(err(expr.span, ErrorKind::InvalidAxis { axis: value, rank })),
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
            return Err(err(item.span, ErrorKind::RepeatedAxis(axis)));
        }
        axes.push(axis);
    }
    axes.sort_unstable();
    Ok(axes)
}

impl Checker {
    pub(crate) fn call(
        &mut self,
        callee: &Expr,
        args: &[Argument],
        generators: &[Generator],
        span: Span,
    ) -> Result<Term, SpecError> {
        match &callee.kind {
            ExprKind::Name(name) => match self.scope.lookup(name) {
                Found::Global(Symbol::Function(function)) => {
                    let function = Rc::clone(function);
                    if !generators.is_empty() {
                        return Err(err(span, ErrorKind::MisplacedGenerator));
                    }
                    self.apply(&function, args, span)
                }
                Found::Local(_) | Found::Global(_) => {
                    Err(err(callee.span, ErrorKind::UnknownFunction(name.clone())))
                }
                Found::Missing => self.builtin(name, args, generators, span),
            },
            ExprKind::Attribute { base, name } => {
                if !generators.is_empty() {
                    return Err(err(span, ErrorKind::MisplacedGenerator));
                }
                self.method(base, name, args, span)
            }
            _ => Err(err(
                callee.span,
                ErrorKind::UnknownFunction("this expression".to_string()),
            )),
        }
    }

    fn builtin(
        &mut self,
        name: &str,
        args: &[Argument],
        generators: &[Generator],
        span: Span,
    ) -> Result<Term, SpecError> {
        let reduction = match name {
            "sum" => Some((ReduceOp::Sum, Mean::Total)),
            "mean" => Some((ReduceOp::Sum, Mean::Average)),
            "max" => Some((ReduceOp::Max, Mean::Total)),
            "min" => Some((ReduceOp::Min, Mean::Total)),
            _ => None,
        };

        if !generators.is_empty() {
            let Some((op, mean)) = reduction else {
                return Err(err(span, ErrorKind::MisplacedGenerator));
            };
            let [arg] = args else {
                return Err(count(name, "one body and", args.len(), span));
            };
            if let Some(keyword) = &arg.keyword {
                let (function, keyword) = (name.to_string(), keyword.name.clone());
                return Err(err(
                    arg.value.span,
                    ErrorKind::UnknownKeyword { function, keyword },
                ));
            }
            return self.generate(op, mean, &arg.value, generators);
        }

        if let Some((op, mean)) = reduction {
            let call = arguments(name, args, &["dim"])?;
            let elementwise_pair = matches!(name, "max" | "min") && call.positional.len() == 2;
            if !elementwise_pair {
                let [arg] = call.positional[..] else {
                    return Err(count(name, "1", call.positional.len(), span));
                };
                let arg = self.term(arg)?;
                let axes = match call.keywords.get("dim") {
                    Some(dims) => Some(axes(dims, arg.rank())?),
                    None => None,
                };
                return Ok(self.reduce_axes(op, mean, arg, axes));
            }
        }

        match name {
            "exp" | "log" | "sqrt" | "abs" | "sign" | "erf" | "popc" => {
                let op = match name {
                    "exp" => UnaryOp::Exp,
                    "log" => UnaryOp::Log,
                    "sqrt" => UnaryOp::Sqrt,
                    "abs" => UnaryOp::Abs,
                    "sign" => UnaryOp::Sign,
                    "erf" => UnaryOp::Erf,
                    _ => UnaryOp::Popc,
                };
                let [arg] = self.positional(name, args, span)?;
                Ok(unary(op, arg))
            }
            "tanh" => {
                let [x] = self.positional(name, args, span)?;
                Ok(tanh(x))
            }
            "max" | "min" | "matmul" => {
                let [a, b] = self.positional(name, args, span)?;
                match name {
                    "max" => elementwise(BinaryOp::Max, a, b, span),
                    "min" => elementwise(BinaryOp::Min, a, b, span),
                    _ => matmul(a, b, span),
                }
            }
            "where" => self.where_(args, span),
            "softmax" => self.softmax(args, span),
            "gather" => self.gather(args, span),
            "cat" => self.cat(args, span),
            _ => Err(err(span, ErrorKind::UnknownFunction(name.to_string()))),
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
            return Err(count(name, &N.to_string(), call.positional.len(), span));
        }

        let terms = call
            .positional
            .into_iter()
            .map(|arg| self.term(arg))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(terms.try_into().expect("N terms"))
    }

    fn where_(&mut self, args: &[Argument], span: Span) -> Result<Term, SpecError> {
        let call = arguments("where", args, &[])?;
        let [condition, then, otherwise] = call.positional[..] else {
            return Err(count("where", "3", call.positional.len(), span));
        };
        let ExprKind::Compare(op, lhs, rhs) = &condition.kind else {
            return Err(err(condition.span, ErrorKind::ConditionNotComparison));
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
            return Err(count("softmax", "1", call.positional.len(), span));
        };
        let arg = self.term(arg)?;
        let last = minus_one(span);
        let axis = axis(
            call.keywords.get("dim").copied().unwrap_or(&last),
            arg.rank(),
        )?;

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
        let (&[source, index], Some(dim)) = (&call.positional[..], call.keywords.get("dim")) else {
            return Err(count("gather", "2 and 'dim='", call.positional.len(), span));
        };

        let (source, index) = (self.term(source)?, self.term(index)?);
        if index.domain != Domain::Integer {
            return Err(err(span, ErrorKind::NotAnInteger("the index of 'gather'")));
        }

        let axis = axis(dim, source.rank())?;
        let same_elsewhere = source.rank() == index.rank()
            && (0..source.rank()).all(|a| a == axis || source.shape[a] == index.shape[a]);
        if !same_elsewhere {
            let (left, right) = (render(&source.shape), render(&index.shape));
            return Err(err(span, ErrorKind::ShapeMismatch { left, right }));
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
        let parts = call.positional.len();
        if !(1..=MAX_CAT_PARTS).contains(&parts) {
            return Err(count("cat", &format!("1 to {MAX_CAT_PARTS}"), parts, span));
        }

        let parts = call
            .positional
            .iter()
            .map(|part| self.term(part))
            .collect::<Result<Vec<_>, _>>()?;
        let rank = parts[0].rank();
        let axis = match call.keywords.get("dim") {
            Some(dim) => axis(dim, rank)?,
            None => axis(&zero(span), rank)?,
        };

        for part in &parts[1..] {
            let matches = part.rank() == rank
                && (0..rank).all(|a| a == axis || part.shape[a] == parts[0].shape[a]);
            if !matches {
                let (left, right) = (render(&parts[0].shape), render(&part.shape));
                return Err(err(span, ErrorKind::ShapeMismatch { left, right }));
            }
        }

        let mut shape = parts[0].shape.clone();
        shape[axis] = parts[1..].iter().fold(shape[axis].clone(), |total, part| {
            Extent::binary(IndexOp::Add, &total, &part.shape[axis])
        });
        let kind = TermKind::Cat { parts, axis };
        Ok(Term::new(kind, shape, Domain::Value))
    }

    fn method(
        &mut self,
        base: &Expr,
        name: &Ident,
        args: &[Argument],
        span: Span,
    ) -> Result<Term, SpecError> {
        let call = arguments(&name.name, args, &[])?;
        let listed: Vec<&Expr> = match call.positional[..] {
            [single] if matches!(single.kind, ExprKind::Tuple(_)) => match &single.kind {
                ExprKind::Tuple(items) => items.iter().collect(),
                _ => unreachable!("matched a tuple"),
            },
            _ => call.positional,
        };

        match name.name.as_str() {
            "permute" => {
                let base = self.term(base)?;
                let given: Vec<i64> = listed.iter().map(|a| literal(a).unwrap_or(-1)).collect();
                let mut axes = Vec::with_capacity(listed.len());
                for arg in &listed {
                    axes.push(axis(arg, base.rank())?);
                }

                let mut sorted = axes.clone();
                sorted.sort_unstable();
                if sorted != (0..base.rank()).collect::<Vec<_>>() {
                    return Err(err(span, ErrorKind::InvalidPermutation(given)));
                }
                Ok(permute(base, axes))
            }
            "reshape" => {
                let base = self.term(base)?;
                let mut shape = Vec::with_capacity(listed.len());
                for expr in &listed {
                    let extent = self.extent(expr, "an extent")?;
                    self.require_non_negative(&extent, expr.span)?;
                    shape.push(extent);
                }

                let (before, after) = (Extent::product(&base.shape), Extent::product(&shape));
                if before != after {
                    let (left, right) = (before.expr().clone(), after.expr().clone());
                    let requirement = Requirement::SameSize(left, right);
                    self.extent_checks.push(ExtentCheck { requirement, span });
                }
                let domain = base.domain;
                let kind = TermKind::Reshape(Box::new(base));
                Ok(Term::new(kind, shape, domain))
            }
            other => Err(err(
                name.span,
                ErrorKind::UnknownFunction(format!(".{other}")),
            )),
        }
    }

    /// A function's body checked with its parameters bound to the arguments, so it applies
    /// elementwise to tensors of any shape.
    fn apply(
        &mut self,
        function: &FunctionDef,
        args: &[Argument],
        span: Span,
    ) -> Result<Term, SpecError> {
        let name = &function.name.name;
        if self.calls.contains(name) {
            return Err(err(span, ErrorKind::RecursiveFunction(name.clone())));
        }

        let allowed: Vec<&str> = function
            .params
            .iter()
            .map(|p| p.name.name.as_str())
            .collect();
        let call = arguments(name, args, &allowed)?;
        if call.positional.len() > function.params.len() {
            return Err(count(
                name,
                &function.params.len().to_string(),
                args.len(),
                span,
            ));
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

        self.reads.insert(name.clone());
        self.calls.push(name.clone());
        self.scope.push(Boundary::Function);
        let result = self.function_body(function, bound, span);
        self.scope.pop();
        self.calls.pop();
        result
    }

    fn function_body(
        &mut self,
        function: &FunctionDef,
        bound: Vec<(&crate::syntax::ast::Parameter, Option<Term>)>,
        span: Span,
    ) -> Result<Term, SpecError> {
        for (param, value) in bound {
            let value = match (value, &param.default) {
                (Some(value), _) => value,
                (None, Some(default)) => self.term(default)?,
                (None, None) => {
                    let (function, parameter) =
                        (function.name.name.clone(), param.name.name.clone());
                    return Err(err(
                        span,
                        ErrorKind::MissingArgument {
                            function,
                            parameter,
                        },
                    ));
                }
            };
            self.scope.bind(&param.name.name, Local::Argument(value));
        }
        self.term(&function.body)
    }
}

fn unary(op: UnaryOp, operand: Term) -> Term {
    let shape = operand.shape.clone();
    let kind = TermKind::Unary(op, Box::new(operand));
    Term::new(kind, shape, Domain::Value)
}

/// `(exp(2x) - 1) / (exp(2x) + 1)`: the arena has no tanh of its own.
fn tanh(x: Term) -> Term {
    let shape = x.shape.clone();
    let value = |kind| Term::new(kind, shape.clone(), Domain::Value);
    let int = |v| Term::scalar(TermKind::Int(v), Domain::Integer);

    let doubled = value(TermKind::Binary(
        BinaryOp::Mul,
        Box::new(int(2)),
        Box::new(x),
    ));
    let e2x = unary(UnaryOp::Exp, doubled);
    let below = value(TermKind::Binary(
        BinaryOp::Sub,
        Box::new(e2x.clone()),
        Box::new(int(1)),
    ));
    let above = value(TermKind::Binary(
        BinaryOp::Add,
        Box::new(e2x),
        Box::new(int(1)),
    ));
    value(TermKind::Binary(
        BinaryOp::Div,
        Box::new(below),
        Box::new(above),
    ))
}

fn zero(span: Span) -> Expr {
    Expr {
        kind: ExprKind::Int(0),
        span,
    }
}

fn minus_one(span: Span) -> Expr {
    let one = Box::new(Expr {
        kind: ExprKind::Int(1),
        span,
    });
    Expr {
        kind: ExprKind::Unary(UnaryOperator::Neg, one),
        span,
    }
}
