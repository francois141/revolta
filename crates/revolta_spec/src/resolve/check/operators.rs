//! Unary and binary operators: arithmetic on integers or values, `**` and `@`.

use revolta_common::span::Span;

use crate::core::{BinaryOp, IndexOp, UnaryOp};
use crate::error::{ErrorKind, SpecError};
use crate::limits::MAX_EXPONENT;
use crate::syntax::ast::{BinaryOperator, Expr, UnaryOperator};

use crate::resolve::term::{Domain, Term, TermKind, elementwise, elementwise_integer, matmul};

use super::Checker;

impl Checker<'_> {
    pub(super) fn unary(&mut self, op: UnaryOperator, operand: &Expr) -> Result<Term, SpecError> {
        let operand = self.term(operand)?;
        let shape = operand.shape.clone();

        let (kind, domain) = match (op, operand.kind.as_ref(), operand.domain) {
            (UnaryOperator::Neg, TermKind::Int(value), _) => {
                (TermKind::Int(-value), Domain::Integer)
            }
            (UnaryOperator::Neg, _, Domain::Integer) => {
                let (zero, operand) = (Box::new(Term::int(0)), Box::new(operand));
                let kind = TermKind::IntBinary(IndexOp::Sub, zero, operand);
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

    pub(super) fn binary(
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
        let times_base = |product: Term| {
            let (product, factor) = (Box::new(product), Box::new(base.clone()));
            let kind = match base.domain {
                Domain::Integer => TermKind::IntBinary(IndexOp::Mul, product, factor),
                Domain::Value => TermKind::Binary(BinaryOp::Mul, product, factor),
            };
            Term::new(kind, base.shape.clone(), base.domain)
        };
        Ok((1..n).fold(base.clone(), |product, _| times_base(product)))
    }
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
