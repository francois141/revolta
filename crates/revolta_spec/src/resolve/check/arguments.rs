//! A call's arguments, sorted as Python does, and the axes they name.

use std::collections::HashMap;

use revolta_common::span::Span;

use crate::error::{Arity, ErrorKind, SpecError};
use crate::syntax::ast::{Argument, Expr, ExprKind, UnaryOperator};

/// The arguments of one call to `function`, at `span`.
pub(super) struct Arguments<'a> {
    function: &'a str,
    span: Span,
    pub positional: Vec<&'a Expr>,
    keywords: HashMap<&'a str, &'a Expr>,
}

impl<'a> Arguments<'a> {
    /// Positional arguments come first, and each keyword is one of `allowed`, given once.
    pub(super) fn sorted(
        function: &'a str,
        args: &'a [Argument],
        allowed: &[&str],
        span: Span,
    ) -> Result<Self, SpecError> {
        let mut positional = Vec::new();
        let mut keywords = HashMap::new();

        for Argument { keyword, value } in args {
            let Some(keyword) = keyword else {
                if !keywords.is_empty() {
                    let kind = ErrorKind::PositionalAfterKeyword;
                    return Err(SpecError::at(value.span, kind));
                }
                positional.push(value);
                continue;
            };

            if !allowed.contains(&keyword.name.as_str()) {
                let (function, keyword) = (function.to_string(), keyword.name.clone());
                let kind = ErrorKind::UnknownKeyword { function, keyword };
                return Err(SpecError::at(value.span, kind));
            }
            if keywords.insert(keyword.name.as_str(), value).is_some() {
                return Err(repeated(function, &keyword.name, keyword.span));
            }
        }

        Ok(Self {
            function,
            span,
            positional,
            keywords,
        })
    }

    pub(super) fn keyword(&self, name: &str) -> Option<&'a Expr> {
        self.keywords.get(name).copied()
    }

    /// The argument given to a function's parameter, by position or by name.
    pub(super) fn parameter(
        &self,
        position: usize,
        name: &str,
    ) -> Result<Option<&'a Expr>, SpecError> {
        match (self.positional.get(position), self.keyword(name)) {
            (Some(_), Some(again)) => Err(repeated(self.function, name, again.span)),
            (positional, keyword) => Ok(positional.copied().or(keyword)),
        }
    }

    pub(super) fn exactly<const N: usize>(&self) -> Result<[&'a Expr; N], SpecError> {
        <[&Expr; N]>::try_from(self.positional.as_slice())
            .map_err(|_| self.miscounted(Arity::Exactly(N)))
    }

    /// The axis `dim=` names, or else `default`.
    pub(super) fn axis_or(&self, default: i64, rank: usize) -> Result<usize, SpecError> {
        match self.keyword("dim") {
            Some(dim) => axis(dim, rank),
            None => existing_axis(default, rank, self.span),
        }
    }

    pub(super) fn miscounted(&self, expected: Arity) -> SpecError {
        miscounted(self.function, expected, self.positional.len(), self.span)
    }

    pub(super) fn missing(&self, parameter: &str) -> SpecError {
        let kind = ErrorKind::MissingArgument {
            function: self.function.to_string(),
            parameter: parameter.to_string(),
        };
        SpecError::at(self.span, kind)
    }
}

pub(super) fn miscounted(function: &str, expected: Arity, found: usize, span: Span) -> SpecError {
    let kind = ErrorKind::ArgumentCount {
        function: function.to_string(),
        expected,
        found,
    };
    SpecError::at(span, kind)
}

fn repeated(function: &str, argument: &str, span: Span) -> SpecError {
    let (function, argument) = (function.to_string(), argument.to_string());
    SpecError::at(span, ErrorKind::RepeatedArgument { function, argument })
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

fn existing_axis(value: i64, rank: usize, span: Span) -> Result<usize, SpecError> {
    let from_start = if value < 0 {
        value + rank as i64
    } else {
        value
    };
    if (0..rank as i64).contains(&from_start) {
        Ok(from_start as usize)
    } else {
        let kind = ErrorKind::InvalidAxis { axis: value, rank };
        Err(SpecError::at(span, kind))
    }
}

/// `dim=1` or `dim=(2, 4)`: distinct axes, ascending.
pub(super) fn axes(expr: &Expr, rank: usize) -> Result<Vec<usize>, SpecError> {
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
