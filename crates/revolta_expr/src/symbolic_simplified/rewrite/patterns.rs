//! Expression-shape matchers, constant helpers, and replacement builders shared across activation
//! rewrites.

use std::collections::HashMap;

use revolta_common::commutative::either;
use revolta_common::monomial::Monomial;
use rug::Rational;

use crate::{ExprArena, ExprId, ExprNode, Real, RealRepr};

/// A select comparing `operand` against a constant `threshold`. Comparison strictness is dropped,
/// so callers rewriting a split must ensure `above` and `below` agree at `threshold`.
pub(super) struct Split {
    pub(super) operand: ExprId,
    pub(super) threshold: Rational,
    pub(super) above: ExprId,
    pub(super) below: ExprId,
}

#[derive(Clone, Copy)]
pub(super) struct Assume {
    pub(super) condition: ExprId,
    pub(super) holds: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Matcher<'a> {
    arena: &'a ExprArena,
}

pub(super) fn constant_node(arena: &mut ExprArena, value: &Rational) -> ExprId {
    match value.is_integer().then(|| value.numer().to_i64()).flatten() {
        Some(integer) => arena.int(integer),
        None => arena.real(Real::from_rational(value.clone())),
    }
}

pub(super) fn scaled_node(arena: &mut ExprArena, scale: &Rational, operand: ExprId) -> ExprId {
    if *scale == 1 {
        return operand;
    }
    let scale_id = constant_node(arena, scale);
    arena.mul(scale_id, operand)
}

pub(super) fn dyadic_float((mantissa, shift): (i64, u32)) -> Rational {
    Rational::from((mantissa, 1)) >> shift
}

pub(super) fn dyadic_floats(entries: &[(i64, u32)]) -> Vec<Rational> {
    entries.iter().copied().map(dyadic_float).collect()
}

pub(super) fn within_relative_tolerance(value: &Rational, target: f64, tolerance: f64) -> bool {
    ((value.to_f64() - target) / target).abs() <= tolerance
}

impl<'a> Matcher<'a> {
    pub(super) fn new(arena: &'a ExprArena) -> Self {
        Self { arena }
    }

    pub(super) fn node(self, expr_id: ExprId) -> &'a ExprNode {
        self.arena.node(expr_id)
    }

    pub(super) fn match_add<T>(
        self,
        expr_id: ExprId,
        try_order: impl Fn(ExprId, ExprId) -> Option<T>,
    ) -> Option<T> {
        let ExprNode::Add(left, right) = *self.node(expr_id) else {
            return None;
        };
        either(left, right, try_order)
    }

    pub(super) fn match_mul<T>(
        self,
        expr_id: ExprId,
        try_order: impl Fn(ExprId, ExprId) -> Option<T>,
    ) -> Option<T> {
        let ExprNode::Mul(left, right) = *self.node(expr_id) else {
            return None;
        };
        either(left, right, try_order)
    }

    pub(super) fn exp_arg(self, expr_id: ExprId) -> Option<ExprId> {
        match *self.node(expr_id) {
            ExprNode::Exp(argument) => Some(argument),
            _ => None,
        }
    }

    /// Peel outer constant factors and `operand + operand` doublings, returning `(scale, base)`.
    pub(super) fn scaled(self, mut expr_id: ExprId) -> (Rational, ExprId) {
        let mut scale = Rational::from(1);
        loop {
            if let Some((factor, rest)) = self.match_mul(expr_id, |const_id, rest| {
                Some((self.constant(const_id)?, rest))
            }) {
                scale *= factor;
                expr_id = rest;
            } else if let ExprNode::Add(left, right) = *self.node(expr_id)
                && self.same(left, right)
            {
                scale *= 2;
                expr_id = left;
            } else {
                break;
            }
        }
        (scale, expr_id)
    }

    pub(super) fn monomial(self, expr_id: ExprId, variable: ExprId) -> Option<Monomial<Rational>> {
        if self.same(expr_id, variable) {
            return Some(Monomial {
                coefficient: Rational::from(1),
                degree: 1,
            });
        }
        match *self.node(expr_id) {
            ExprNode::Mul(left, right) => {
                Some(self.monomial(left, variable)? * self.monomial(right, variable)?)
            }
            _ => Some(Monomial {
                coefficient: self.constant(expr_id)?,
                degree: 0,
            }),
        }
    }

    pub(super) fn same(self, left: ExprId, right: ExprId) -> bool {
        crate::structurally_equal(self.arena, left, self.arena, right)
    }

    pub(super) fn is_square_of(self, expr_id: ExprId, base: ExprId) -> bool {
        matches!(
            *self.node(expr_id),
            ExprNode::Mul(left, right) if self.same(left, base) && self.same(right, base)
        )
    }

    pub(super) fn split(self, expr_id: ExprId) -> Option<Split> {
        let ExprNode::Select(condition, true_branch, false_branch) = *self.node(expr_id) else {
            return None;
        };
        let (is_less, left, right) = match *self.node(condition) {
            ExprNode::Lt(left, right) | ExprNode::Le(left, right) => (true, left, right),
            ExprNode::Gt(left, right) | ExprNode::Ge(left, right) => (false, left, right),
            _ => return None,
        };
        let (operand, threshold, holds_above) = match (self.constant(left), self.constant(right)) {
            (None, Some(constant)) => (left, constant, !is_less),
            (Some(constant), None) => (right, constant, is_less),
            _ => return None,
        };
        let (above, below) = if holds_above {
            (true_branch, false_branch)
        } else {
            (false_branch, true_branch)
        };
        Some(Split {
            operand,
            threshold,
            above,
            below,
        })
    }

    /// Match `base + offset` or `base - offset` and return the signed `offset`.
    pub(super) fn offset(self, expr_id: ExprId, base: ExprId) -> Option<Rational> {
        if self.same(expr_id, base) {
            return Some(Rational::new());
        }
        if let Some(added) = self.match_add(expr_id, |term, const_id| {
            self.constant(const_id).filter(|_| self.same(term, base))
        }) {
            return Some(added);
        }
        match *self.node(expr_id) {
            ExprNode::Sub(term, const_id) if self.same(term, base) => {
                Some(-self.constant(const_id)?)
            }
            _ => None,
        }
    }

    pub(super) fn minus_one(self, expr_id: ExprId) -> Option<ExprId> {
        if let Some(operand) = self.match_add(expr_id, |operand, const_id| {
            self.is(const_id, -1).then_some(operand)
        }) {
            return Some(operand);
        }
        match *self.node(expr_id) {
            ExprNode::Sub(operand, one) if self.is(one, 1) => Some(operand),
            _ => None,
        }
    }

    pub(super) fn is_ln2(self, expr_id: ExprId) -> bool {
        matches!(*self.node(expr_id), ExprNode::Log(two) if self.is(two, 2))
    }

    /// Extract coefficients (highest degree first) of a Horner polynomial in `variable`, resolving
    /// head selects on `assumption`'s condition.
    pub(super) fn horner(
        self,
        expr_id: ExprId,
        variable: ExprId,
        assumption: Option<Assume>,
    ) -> Option<Vec<Rational>> {
        let resolved_id = self.resolve(expr_id, assumption);
        if let Some(constant) = self.constant(resolved_id) {
            return Some(vec![constant]);
        }
        let (product_id, constant_term) = match *self.node(resolved_id) {
            ExprNode::Add(..) => self.match_add(resolved_id, |product, const_id| {
                Some((product, self.constant(self.resolve(const_id, assumption))?))
            })?,
            ExprNode::Mul(..) => (resolved_id, Rational::new()),
            _ => return None,
        };
        let resolved_product = self.resolve(product_id, assumption);
        let resolved_var = self.resolve(variable, assumption);
        let mut coefficients = self.match_mul(resolved_product, |higher, factor| {
            self.same(self.resolve(factor, assumption), resolved_var)
                .then(|| self.horner(higher, resolved_var, assumption))
                .flatten()
        })?;
        coefficients.push(constant_term);
        Some(coefficients)
    }

    /// Extract coefficients (lowest degree first, without trailing zeros) of a polynomial in
    /// `variable`; when `square_root` is provided, `square_root * square_root` counts as
    /// `variable^2` (for `variable = |x|` and `x * x`).
    pub(super) fn polynomial(
        self,
        expr_id: ExprId,
        variable: ExprId,
        square_root: Option<ExprId>,
    ) -> Option<Vec<Rational>> {
        let mut memo = HashMap::new();
        let mut coefficients = self.read_polynomial(expr_id, variable, square_root, &mut memo)?;
        while coefficients.last().is_some_and(|coeff| *coeff == 0) {
            coefficients.pop();
        }
        Some(coefficients)
    }

    pub(super) fn linear(
        self,
        expr_id: ExprId,
        basis_leaves: &[ExprId],
    ) -> Option<(Vec<Rational>, Rational)> {
        let (terms, constant) =
            self.collect_linear_terms(&[expr_id], LinearBasis::Fixed(basis_leaves))?;
        let coefficients = basis_leaves
            .iter()
            .map(|&leaf| {
                terms
                    .iter()
                    .find(|(term, _)| self.same(*term, leaf))
                    .map_or_else(Rational::new, |(_, coeff)| coeff.clone())
            })
            .collect();
        Some((coefficients, constant))
    }

    pub(super) fn sum_linear_terms(
        self,
        roots: &[ExprId],
    ) -> Option<(Vec<(ExprId, Rational)>, Rational)> {
        self.collect_linear_terms(roots, LinearBasis::AnyTerm)
    }

    /// Match `sign_source < 0 ? -|magnitude| : |magnitude|` and return `(sign_source, magnitude)`.
    pub(super) fn copysign(self, expr_id: ExprId) -> Option<(ExprId, ExprId)> {
        let ExprNode::Select(condition, negative_branch, positive_branch) = *self.node(expr_id)
        else {
            return None;
        };
        let ExprNode::Lt(sign_source, zero) = *self.node(condition) else {
            return None;
        };
        let magnitude = self.abs(positive_branch)?;
        let negated_mag = self.abs(self.negated(negative_branch)?)?;
        (self.is(zero, 0) && self.same(magnitude, negated_mag)).then_some((sign_source, magnitude))
    }

    pub(super) fn negated(self, expr_id: ExprId) -> Option<ExprId> {
        match *self.node(expr_id) {
            ExprNode::Neg(operand) => Some(operand),
            ExprNode::Sub(zero, operand) if self.is(zero, 0) => Some(operand),
            _ => None,
        }
    }

    pub(super) fn abs(self, expr_id: ExprId) -> Option<ExprId> {
        match *self.node(expr_id) {
            ExprNode::Abs(operand) => Some(operand),
            _ => None,
        }
    }

    pub(super) fn is_abs_of(self, expr_id: ExprId, target: ExprId) -> bool {
        self.abs(expr_id)
            .is_some_and(|inner| self.same(inner, target))
    }

    /// Match `sign_source < 0 ? -|positive_branch| : positive_branch` and return `positive_branch`.
    pub(super) fn signed_by(self, expr_id: ExprId, sign_source: ExprId) -> Option<ExprId> {
        let ExprNode::Select(condition, negative_branch, positive_branch) = *self.node(expr_id)
        else {
            return None;
        };
        let ExprNode::Lt(compared, zero) = *self.node(condition) else {
            return None;
        };
        let magnitude = self.abs(self.negated(negative_branch)?)?;
        (self.same(compared, sign_source)
            && self.is(zero, 0)
            && self.same(magnitude, positive_branch))
        .then_some(positive_branch)
    }

    pub(super) fn is<T>(self, expr_id: ExprId, expected: T) -> bool
    where
        Rational: From<T>,
    {
        self.constant(expr_id)
            .is_some_and(|constant| constant == Rational::from(expected))
    }

    pub(super) fn constant(self, expr_id: ExprId) -> Option<Rational> {
        match self.node(expr_id) {
            ExprNode::IntConst(value) => Some(Rational::from(*value)),
            ExprNode::RealConst(value) => match value.repr() {
                RealRepr::Rational(rational) => Some(rational.clone()),
                RealRepr::NegInf | RealRepr::PosInf => None,
            },
            _ => None,
        }
    }

    fn resolve(self, mut expr_id: ExprId, assumption: Option<Assume>) -> ExprId {
        let Some(assumption) = assumption else {
            return expr_id;
        };
        while let ExprNode::Select(condition, true_branch, false_branch) = *self.node(expr_id) {
            if !self.same(condition, assumption.condition) {
                break;
            }
            expr_id = if assumption.holds {
                true_branch
            } else {
                false_branch
            };
        }
        expr_id
    }

    fn read_polynomial(
        self,
        expr_id: ExprId,
        variable: ExprId,
        square_root: Option<ExprId>,
        memo: &mut HashMap<ExprId, Option<Vec<Rational>>>,
    ) -> Option<Vec<Rational>> {
        if let Some(cached) = memo.get(&expr_id) {
            return cached.clone();
        }
        let evaluated = self.polynomial_node(expr_id, variable, square_root, memo);
        memo.insert(expr_id, evaluated.clone());
        evaluated
    }

    fn polynomial_node(
        self,
        expr_id: ExprId,
        variable: ExprId,
        square_root: Option<ExprId>,
        memo: &mut HashMap<ExprId, Option<Vec<Rational>>>,
    ) -> Option<Vec<Rational>> {
        if self.same(expr_id, variable) {
            return Some(vec![Rational::new(), Rational::from(1)]);
        }
        if let Some(constant) = self.constant(expr_id) {
            return Some(vec![constant]);
        }
        let is_root =
            |node_id: ExprId| square_root.is_some_and(|root_id| self.same(node_id, root_id));
        let mut eval_child =
            |child_id: ExprId| self.read_polynomial(child_id, variable, square_root, memo);
        match *self.node(expr_id) {
            ExprNode::Add(left, right) => Some(poly_add(eval_child(left)?, eval_child(right)?)),
            ExprNode::Sub(left, right) => {
                Some(poly_add(eval_child(left)?, poly_neg(eval_child(right)?)))
            }
            ExprNode::Neg(inner) => Some(poly_neg(eval_child(inner)?)),
            ExprNode::Mul(left, right) if is_root(left) && is_root(right) => {
                Some(vec![Rational::new(), Rational::new(), Rational::from(1)])
            }
            ExprNode::Mul(left, right) => {
                let product = poly_mul(&eval_child(left)?, &eval_child(right)?);
                (product.len() <= MAX_POLYNOMIAL_DEGREE + 1).then_some(product)
            }
            _ => None,
        }
    }

    fn collect_linear_terms(
        self,
        roots: &[ExprId],
        basis: LinearBasis<'_>,
    ) -> Option<(Vec<(ExprId, Rational)>, Rational)> {
        let mut terms: Vec<(ExprId, Rational)> = Vec::new();
        let mut constant = Rational::new();
        let mut pending: Vec<(ExprId, Rational)> = roots
            .iter()
            .rev()
            .map(|&root| (root, Rational::from(1)))
            .collect();

        let mut record_term = |term: ExprId, scale: Rational| match terms
            .iter_mut()
            .find(|(existing, _)| self.same(*existing, term))
        {
            Some((_, coeff)) => *coeff += scale,
            None => terms.push((term, scale)),
        };

        while let Some((expr_id, scale)) = pending.pop() {
            if let LinearBasis::Fixed(leaves) = basis
                && let Some(&leaf) = leaves.iter().find(|&&leaf| self.same(expr_id, leaf))
            {
                // Stop before decomposing `expr_id` further when it is itself a basis leaf.
                record_term(leaf, scale);
                continue;
            }
            if let Some(const_val) = self.constant(expr_id) {
                constant += scale * const_val;
                continue;
            }
            match *self.node(expr_id) {
                ExprNode::Add(left, right) => {
                    pending.extend([(right, scale.clone()), (left, scale)]);
                }
                ExprNode::Sub(left, right) => {
                    pending.extend([(right, -scale.clone()), (left, scale)]);
                }
                ExprNode::Neg(inner) => pending.push((inner, -scale)),
                ExprNode::Mul(..) => {
                    let (factor, rest) = self.match_mul(expr_id, |const_id, rest| {
                        Some((self.constant(const_id)?, rest))
                    })?;
                    pending.push((rest, scale * factor));
                }
                _ => match basis {
                    LinearBasis::AnyTerm => record_term(expr_id, scale),
                    LinearBasis::Fixed(_) => return None,
                },
            }
        }

        Some((terms, constant))
    }
}

const MAX_POLYNOMIAL_DEGREE: usize = 24;

#[derive(Clone, Copy)]
enum LinearBasis<'a> {
    Fixed(&'a [ExprId]),
    AnyTerm,
}

fn poly_add(mut left: Vec<Rational>, right: Vec<Rational>) -> Vec<Rational> {
    if left.len() < right.len() {
        left.resize(right.len(), Rational::new());
    }
    for (left_coeff, right_coeff) in left.iter_mut().zip(right) {
        *left_coeff += right_coeff;
    }
    left
}

fn poly_neg(poly: Vec<Rational>) -> Vec<Rational> {
    poly.into_iter().map(|coeff| -coeff).collect()
}

fn poly_mul(left: &[Rational], right: &[Rational]) -> Vec<Rational> {
    let mut product = vec![Rational::new(); left.len() + right.len() - 1];
    for (left_deg, left_coeff) in left.iter().enumerate() {
        for (right_deg, right_coeff) in right.iter().enumerate() {
            product[left_deg + right_deg] += Rational::from(left_coeff * right_coeff);
        }
    }
    product
}
