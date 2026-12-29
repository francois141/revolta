//! Composite mathematical functions expanded into primitive [`ExprNode`] operations (`rcp`, `fma`,
//! `tanh`, `sigmoid`, `median3`, and `copysign`).

use super::node::{ExprArena, ExprId, ExprNode, Real};

impl ExprArena {
    pub(crate) fn rcp(&mut self, operand: ExprId) -> ExprId {
        let one = self.real(Real::one());
        self.div(one, operand)
    }

    pub(crate) fn fma(&mut self, factor_a: ExprId, factor_b: ExprId, addend: ExprId) -> ExprId {
        let product = self.mul(factor_a, factor_b);
        self.add(product, addend)
    }

    pub(crate) fn tanh(&mut self, operand: ExprId) -> ExprId {
        let two = self.int(2);
        let one = self.int(1);
        let double_operand = self.mul(operand, two);
        let exp_double = self.exp(double_operand);
        let numerator = self.sub(exp_double, one);
        let denominator = self.add(exp_double, one);
        self.div(numerator, denominator)
    }

    pub(crate) fn sigmoid(&mut self, operand: ExprId) -> ExprId {
        let one = self.real(Real::one());
        let negated = self.neg(operand);
        let exp_neg = self.exp(negated);
        let denominator = self.add(one, exp_neg);
        self.rcp(denominator)
    }

    /// Expand median-of-three into `max(min(a, b), min(max(a, b), c))`, or into the canonical
    /// clamp `min(max(variable, low), high)` when two operands are constants (`v_med3_f32`).
    pub(crate) fn median3(&mut self, first: ExprId, second: ExprId, third: ExprId) -> ExprId {
        let is_constant = |arena: &Self, expr_id| {
            matches!(
                arena.node(expr_id),
                ExprNode::RealConst(_) | ExprNode::IntConst(_)
            )
        };
        let operands = [first, second, third];
        let const_indices: Vec<usize> = (0..3)
            .filter(|&index| is_constant(self, operands[index]))
            .collect();
        if let [first_const, second_const] = const_indices[..] {
            let variable = operands[3 - first_const - second_const];
            let low = self.min(operands[first_const], operands[second_const]);
            let high = self.max(operands[first_const], operands[second_const]);
            let floored = self.max(variable, low);
            return self.min(floored, high);
        }
        let low = self.min(first, second);
        let high = self.max(first, second);
        let capped = self.min(high, third);
        self.max(low, capped)
    }

    pub(crate) fn copysign(&mut self, magnitude: ExprId, sign: ExprId) -> ExprId {
        let zero = self.real(Real::zero());
        let non_negative = self.ge(sign, zero);
        let absolute = self.abs(magnitude);
        let negated = self.neg(absolute);
        self.select(non_negative, absolute, negated)
    }
}
