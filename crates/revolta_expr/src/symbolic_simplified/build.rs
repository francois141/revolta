//! `ExprArena`'s constructors, each folding constants eagerly and exactly.

use std::collections::{HashMap, HashSet};

use super::node::{
    ExprArena, ExprId, ExprNode, IntegerRounding, NanError, Real, RealRepr, StringId, SymbolId,
    structurally_equal,
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DomainFact {
    Unknown,
    Finite,
    Positive,
}

impl DomainFact {
    pub(crate) fn from_int(value: i64) -> Self {
        if value > 0 {
            Self::Positive
        } else {
            Self::Finite
        }
    }

    pub(crate) fn from_real(real: &Real) -> Self {
        if real.is_infinite() {
            Self::Unknown
        } else if real.is_positive() {
            Self::Positive
        } else {
            Self::Finite
        }
    }

    pub(crate) fn add_or_mul(self, other: Self) -> Self {
        self.min(other)
    }

    pub(crate) fn sub_or_min(self, other: Self) -> Self {
        if self.min(other) >= Self::Finite {
            Self::Finite
        } else {
            Self::Unknown
        }
    }

    fn max_op(self, other: Self) -> Self {
        if self.min(other) < Self::Finite {
            Self::Unknown
        } else if self.max(other) == Self::Positive {
            Self::Positive
        } else {
            Self::Finite
        }
    }
}

impl ExprArena {
    // -----------------------------------------------------------------
    // Atom constructors
    // -----------------------------------------------------------------

    /// Create an integer constant node.
    pub fn int(&mut self, v: i64) -> ExprId {
        self.push(ExprNode::IntConst(v))
    }

    /// Create an exact real constant node.
    pub fn real(&mut self, v: Real) -> ExprId {
        self.push(ExprNode::RealConst(v))
    }

    /// Create a real constant node from an f64, converting exactly. Fallible: NaN has no place in
    /// the reals model (see [`NanError`]), so every f64 ingestion point propagates the error.
    pub fn float_from_f64(&mut self, v: f64) -> Result<ExprId, NanError> {
        Ok(self.real(Real::from_f64(v)?))
    }

    /// Create a boolean constant node.
    pub fn bool_val(&mut self, v: bool) -> ExprId {
        self.push(ExprNode::BoolConst(v))
    }

    /// Create a fresh machine symbolic variable - the constructor for any
    /// value without a launch-config identity (see [`SymbolRef`]).
    pub fn symbol(&mut self) -> ExprId {
        self.push(ExprNode::Symbol(SymbolId::fresh()))
    }

    /// Intern a string, returning its id. Does not deduplicate; callers
    /// creating many nodes that share a string (e.g. one array's elements)
    /// should intern once and reuse the id.
    pub fn intern_string(&mut self, s: impl Into<String>) -> StringId {
        self.strings.push(s.into())
    }

    /// Create a launch-config symbolic parameter (`sym:NAME`); the name
    /// must come from the launch config (see [`SymbolRef`]).
    pub fn param_symbol(&mut self, name: impl Into<String>) -> ExprId {
        let sid = self.strings.push(name.into());
        self.push(ExprNode::ParamSymbol(sid))
    }

    /// Create the symbol for element `index` of the launch-config input
    /// array whose name is interned at `array`.
    pub fn input_element(&mut self, array: StringId, index: u64) -> ExprId {
        self.push(ExprNode::InputElement { array, index })
    }

    /// Create an undefined-value node.
    pub fn undefined(&mut self) -> ExprId {
        self.push(ExprNode::Undefined)
    }

    // =================================================================
    // Arithmetic builders (with eager constant folding)
    // =================================================================

    /// Addition with constant folding (exact on rationals; `inf + -inf` builds the node so canon
    /// fails loudly). An infinite constant also absorbs a *non-constant* (real) operand, keeping
    /// a `-INFINITY` seed out of live expressions.
    pub fn add(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.node(a), self.node(b)) {
            (ExprNode::IntConst(x), ExprNode::IntConst(y)) => {
                let r = x.wrapping_add(*y);
                return self.int(r);
            }
            (ExprNode::RealConst(x), ExprNode::RealConst(y)) => {
                if let Some(r) = x.try_add(y) {
                    return self.real(r);
                }
            }
            (ExprNode::IntConst(0), _) => return b,
            (_, ExprNode::IntConst(0)) => return a,
            // A negative integer constant reads as a subtraction: `x - 1`,
            // not `x + -1` (the same polynomial to the canonicalizer).
            (_, &ExprNode::IntConst(y)) if y < 0 && y != i64::MIN => {
                let magnitude = self.int(-y);
                return self.sub(a, magnitude);
            }
            (&ExprNode::IntConst(x), _) if x < 0 && x != i64::MIN => {
                let magnitude = self.int(-x);
                return self.sub(b, magnitude);
            }
            (ExprNode::RealConst(x), _) if x.is_zero() => return b,
            (_, ExprNode::RealConst(y)) if y.is_zero() => return a,
            (ExprNode::RealConst(x), other)
                if x.is_infinite() && !other.is_real_const() && !self.has_undefined(b) =>
            {
                return a;
            }
            (other, ExprNode::RealConst(y))
                if y.is_infinite() && !other.is_real_const() && !self.has_undefined(a) =>
            {
                return b;
            }
            _ => {}
        }
        self.push(ExprNode::Add(a, b))
    }

    /// Subtraction with constant folding (exact; see [`ExprArena::add`],
    /// including its infinity-absorption rule - here `-inf - x = -inf` and
    /// `x - inf = -inf` for a non-constant, hence real, `x`).
    pub fn sub(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.node(a), self.node(b)) {
            (ExprNode::IntConst(x), ExprNode::IntConst(y)) => {
                let r = x.wrapping_sub(*y);
                return self.int(r);
            }
            (ExprNode::RealConst(x), ExprNode::RealConst(y)) => {
                if let Some(r) = x.try_sub(y) {
                    return self.real(r);
                }
            }
            (_, ExprNode::IntConst(0)) => return a,
            // `x - -7` reads as `x + 7` (see `add`).
            (_, &ExprNode::IntConst(y)) if y < 0 && y != i64::MIN => {
                let magnitude = self.int(-y);
                return self.add(a, magnitude);
            }
            (_, ExprNode::RealConst(y)) if y.is_zero() => return a,
            (ExprNode::RealConst(x), other)
                if x.is_infinite() && !other.is_real_const() && !self.has_undefined(b) =>
            {
                return a;
            }
            (other, ExprNode::RealConst(y))
                if y.is_infinite() && !other.is_real_const() && !self.has_undefined(a) =>
            {
                let r = y.neg();
                return self.real(r);
            }
            _ => {}
        }
        self.push(ExprNode::Sub(a, b))
    }

    /// Multiplication with constant folding: `0.0 * x = 0` and `1.0 * x = x` over the reals (no
    /// IEEE `0 * inf`). Annihilation keeps `-INFINITY` running-max seeds out of live terms
    /// (`d * e^{m_0 - m_1}` with `d = 0.0` on FlashAttention's first iteration).
    pub fn mul(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.node(a), self.node(b)) {
            (ExprNode::IntConst(x), ExprNode::IntConst(y)) => {
                let r = x.wrapping_mul(*y);
                return self.int(r);
            }
            // Exact on rationals and the signed inf * nonzero forms;
            // a concrete 0 * inf builds the node unfolded (the arms below
            // must not annihilate it to 0).
            (ExprNode::RealConst(x), ExprNode::RealConst(y)) => {
                if let Some(r) = x.try_mul(y) {
                    return self.real(r);
                }
            }
            // Zero annihilates finite and symbolic real terms, while concrete infinities and
            // undefined operands stay unfolded.
            (ExprNode::IntConst(0), other)
                if !matches!(other, ExprNode::RealConst(r) if r.is_infinite())
                    && !self.has_undefined(b) =>
            {
                return self.int(0);
            }
            (other, ExprNode::IntConst(0))
                if !matches!(other, ExprNode::RealConst(r) if r.is_infinite())
                    && !self.has_undefined(a) =>
            {
                return self.int(0);
            }
            (ExprNode::RealConst(x), _) if x.is_zero() && !self.has_undefined(b) => {
                return self.real(Real::zero());
            }
            (_, ExprNode::RealConst(y)) if y.is_zero() && !self.has_undefined(a) => {
                return self.real(Real::zero());
            }
            (ExprNode::IntConst(1), _) => return b,
            (_, ExprNode::IntConst(1)) => return a,
            (ExprNode::RealConst(x), _) if x.is_one() => return b,
            (_, ExprNode::RealConst(y)) if y.is_one() => return a,
            _ => {}
        }
        self.push(ExprNode::Mul(a, b))
    }

    /// Division with constant folding: exact for a nonzero concrete divisor (`1.0 / 3.0` is exactly
    /// 1/3, as `rcp` and canon). `x / 0` and `0 / symbolic` stay unfolded, so a formally-zero
    /// denominator always reaches canon's loud division error.
    pub fn div(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.node(a), self.node(b)) {
            (ExprNode::IntConst(x), ExprNode::IntConst(y)) if *y != 0 => {
                let r = x.wrapping_div(*y);
                return self.int(r);
            }
            (ExprNode::RealConst(x), ExprNode::RealConst(y)) => {
                if let Some(r) = x.try_div(y) {
                    return self.real(r);
                }
            }
            (_, ExprNode::IntConst(1)) => return a,
            _ => {}
        }
        self.push(ExprNode::Div(a, b))
    }

    /// Remainder with constant folding (i64 semantics when concrete).
    pub fn rem(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.node(a), self.node(b)) {
            (ExprNode::IntConst(x), ExprNode::IntConst(y)) if *y != 0 => {
                let r = x.wrapping_rem(*y);
                return self.int(r);
            }
            _ => {}
        }
        self.push(ExprNode::Rem(a, b))
    }

    /// Negation with constant folding (total on the extended reals).
    pub fn neg(&mut self, a: ExprId) -> ExprId {
        match self.node(a) {
            ExprNode::IntConst(x) => {
                let r = x.wrapping_neg();
                return self.int(r);
            }
            ExprNode::RealConst(x) => {
                let r = x.neg();
                return self.real(r);
            }
            _ => {}
        }
        self.push(ExprNode::Neg(a))
    }

    /// Exponential: e^a. The infinite limits fold (`e^{-inf} = 0`, `e^{inf} = inf`): a running max
    /// seeded at `-INFINITY` reaches here via `ex2`, and the zero keeps the seed out of live terms.
    pub fn exp(&mut self, a: ExprId) -> ExprId {
        if let ExprNode::RealConst(x) = self.node(a) {
            if x.is_neg_inf() {
                return self.real(Real::zero());
            }
            if x.is_pos_inf() {
                return self.real(Real::pos_inf());
            }
        }
        self.push(ExprNode::Exp(a))
    }

    /// Natural logarithm: ln(a)
    pub fn log(&mut self, a: ExprId) -> ExprId {
        self.push(ExprNode::Log(a))
    }

    /// Square root: sqrt(a)
    pub fn sqrt(&mut self, a: ExprId) -> ExprId {
        // Exact only: a rational folds when its numerator and denominator are perfect squares.
        if let ExprNode::RealConst(x) = self.node(a)
            && let RealRepr::Rational(q) = x.repr()
            && q.cmp0() != std::cmp::Ordering::Less
            && q.numer().is_perfect_square()
            && q.denom().is_perfect_square()
        {
            let root = rug::Rational::from((q.numer().clone().sqrt(), q.denom().clone().sqrt()));
            return self.real(Real::from_rational(root));
        }
        self.push(ExprNode::Sqrt(a))
    }

    /// Maximum with constant folding (exact and total on the extended
    /// reals). `max(-inf, x) = x`: running-max chains start at -INFINITY.
    pub fn max(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.node(a), self.node(b)) {
            (ExprNode::IntConst(x), ExprNode::IntConst(y)) => {
                let r = *x.max(y);
                return self.int(r);
            }
            // Hand back the winning operand's existing node: no clone of
            // the rational, no new node (ties keep the left operand,
            // like `Real::max`).
            (ExprNode::RealConst(x), ExprNode::RealConst(y)) => {
                return if x >= y { a } else { b };
            }
            (ExprNode::RealConst(x), _) if x.is_neg_inf() => return b,
            (_, ExprNode::RealConst(y)) if y.is_neg_inf() => return a,
            _ => {}
        }
        if a == b {
            return a;
        }
        self.push(ExprNode::Max(a, b))
    }

    /// Minimum with constant folding (exact and total on the extended
    /// reals). `min(inf, x) = x`: running-min chains start at INFINITY.
    pub fn min(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.node(a), self.node(b)) {
            (ExprNode::IntConst(x), ExprNode::IntConst(y)) => {
                let r = *x.min(y);
                return self.int(r);
            }
            // See `max`: the winning operand's node, cloned from no one.
            (ExprNode::RealConst(x), ExprNode::RealConst(y)) => {
                return if x <= y { a } else { b };
            }
            (ExprNode::RealConst(x), _) if x.is_pos_inf() => return b,
            (_, ExprNode::RealConst(y)) if y.is_pos_inf() => return a,
            _ => {}
        }
        if a == b {
            return a;
        }
        self.push(ExprNode::Min(a, b))
    }

    /// Absolute value with constant folding (exact; `abs(+-inf) = inf`).
    pub fn abs(&mut self, a: ExprId) -> ExprId {
        match self.node(a) {
            ExprNode::IntConst(x) => {
                let r = x.wrapping_abs();
                return self.int(r);
            }
            ExprNode::RealConst(x) => {
                let r = x.abs();
                return self.real(r);
            }
            _ => {}
        }
        self.push(ExprNode::Abs(a))
    }

    pub fn sign(&mut self, operand: ExprId) -> ExprId {
        match self.node(operand) {
            ExprNode::IntConst(value) => return self.int(value.signum()),
            ExprNode::RealConst(value) => {
                return self.real(Real::from_i64(i64::from(value.sign())));
            }
            _ => {}
        }
        self.push(ExprNode::Sign(operand))
    }

    /// The error function; `erf(0)` folds to 0, the one value it takes exactly at a rational.
    pub fn erf(&mut self, a: ExprId) -> ExprId {
        if let ExprNode::RealConst(x) = self.node(a)
            && x.is_zero()
        {
            return a;
        }
        self.push(ExprNode::Erf(a))
    }

    /// PyTorch's tanh approximation of GELU (see [`ExprNode::Gelu`]); `x = 0` folds to 0.
    pub fn gelu(&mut self, x: ExprId) -> ExprId {
        if let ExprNode::RealConst(v) = self.node(x)
            && v.is_zero()
        {
            return x;
        }
        self.push(ExprNode::Gelu(x))
    }

    /// The integer nearest `a`, ties to even: exact on a constant, the identity on an
    /// integer-valued node.
    pub fn round_even(&mut self, operand: ExprId) -> ExprId {
        self.fold_integer_rounding(operand, IntegerRounding::NearestEven, ExprNode::RoundEven)
    }

    /// `a` rounded toward zero: exact on a constant, the identity on an integer-valued node.
    pub fn trunc(&mut self, operand: ExprId) -> ExprId {
        self.fold_integer_rounding(operand, IntegerRounding::TowardZero, ExprNode::Trunc)
    }

    /// The greatest integer at most `a`: exact on a constant, the identity on an integer-valued
    /// node.
    pub fn floor(&mut self, operand: ExprId) -> ExprId {
        self.fold_integer_rounding(operand, IntegerRounding::Down, ExprNode::Floor)
    }

    fn fold_integer_rounding(
        &mut self,
        operand: ExprId,
        mode: IntegerRounding,
        build_node: fn(ExprId) -> ExprNode,
    ) -> ExprId {
        match self.node(operand) {
            ExprNode::RealConst(value) => {
                let rounded = value.round_to_integer(mode);
                self.real(rounded)
            }
            _ if self.is_integer_valued(operand) => operand,
            _ => self.push(build_node(operand)),
        }
    }

    fn is_integer_valued(&self, a: ExprId) -> bool {
        matches!(
            self.node(a),
            ExprNode::IntConst(_)
                | ExprNode::RoundEven(_)
                | ExprNode::Trunc(_)
                | ExprNode::Floor(_)
                | ExprNode::ToFloat(_)
        )
    }

    /// Symbolic read `array_name[index]` from a launch-config input array: a concrete index
    /// resolves at once to its `InputElement`, else a `SymbolicRead` resolves on TID substitution.
    /// Negative concrete indices wrap into `u64` uniformly (they can't collide with real elements).
    pub fn symbolic_read(&mut self, array_name: &str, index: ExprId) -> ExprId {
        let sid = self.strings.push(array_name.to_string());
        // Eagerly resolve if index is concrete
        if let Some(i) = self.as_i64(index) {
            return self.input_element(sid, i as u64);
        }
        self.push(ExprNode::SymbolicRead { array: sid, index })
    }

    // =================================================================
    // Bitwise builders (with eager constant folding)
    // =================================================================

    /// Bitwise AND with constant folding.
    pub fn bit_and(&mut self, left: ExprId, right: ExprId) -> ExprId {
        self.fold_bitwise_binary(left, right, |x, y| x & y, ExprNode::BitAnd)
    }

    /// Bitwise OR with constant folding.
    pub fn bit_or(&mut self, left: ExprId, right: ExprId) -> ExprId {
        self.fold_bitwise_binary(left, right, |x, y| x | y, ExprNode::BitOr)
    }

    /// Bitwise XOR with constant folding.
    pub fn bit_xor(&mut self, left: ExprId, right: ExprId) -> ExprId {
        self.fold_bitwise_binary(left, right, |x, y| x ^ y, ExprNode::BitXor)
    }

    fn fold_bitwise_binary(
        &mut self,
        left: ExprId,
        right: ExprId,
        fold_ints: fn(i64, i64) -> i64,
        build_node: fn(ExprId, ExprId) -> ExprNode,
    ) -> ExprId {
        if let (&ExprNode::IntConst(x), &ExprNode::IntConst(y)) =
            (self.node(left), self.node(right))
        {
            return self.int(fold_ints(x, y));
        }
        self.push(build_node(left, right))
    }

    /// Bitwise NOT with constant folding.
    pub fn bit_not(&mut self, a: ExprId) -> ExprId {
        if let ExprNode::IntConst(x) = *self.node(a) {
            return self.int(!x);
        }
        self.push(ExprNode::BitNot(a))
    }

    /// Population count, folding a non-negative constant, whose set bits no width changes.
    pub fn popc(&mut self, a: ExprId) -> ExprId {
        if let ExprNode::IntConst(x @ 0..) = *self.node(a) {
            return self.int(i64::from(x.count_ones()));
        }
        self.push(ExprNode::Popc(a))
    }

    /// Left shift with constant folding.
    pub fn shl(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.node(a), self.node(b)) {
            (ExprNode::IntConst(x), ExprNode::IntConst(y)) => {
                let r = x.wrapping_shl(*y as u32);
                return self.int(r);
            }
            (_, ExprNode::IntConst(0)) => return a,
            _ => {}
        }
        self.push(ExprNode::Shl(a, b))
    }

    /// Arithmetic right shift with constant folding.
    pub fn shr(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.node(a), self.node(b)) {
            (ExprNode::IntConst(x), ExprNode::IntConst(y)) => {
                let r = x.wrapping_shr(*y as u32);
                return self.int(r);
            }
            (_, ExprNode::IntConst(0)) => return a,
            _ => {}
        }
        self.push(ExprNode::Shr(a, b))
    }

    /// Logical right shift with constant folding.
    pub fn lshr(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.node(a), self.node(b)) {
            (ExprNode::IntConst(x), ExprNode::IntConst(y)) => {
                let r = (*x as u64).wrapping_shr(*y as u32) as i64;
                return self.int(r);
            }
            (_, ExprNode::IntConst(0)) => return a,
            (ExprNode::IntConst(0), _) if !self.has_undefined(b) => return self.int(0),
            _ => {}
        }
        self.push(ExprNode::LShr(a, b))
    }

    // =================================================================
    // Comparison builders (with eager constant folding)
    // =================================================================

    /// Equal with constant folding (exact rational comparison; over the
    /// extended reals equality of concrete constants is decidable, unlike
    /// IEEE where `-0.0 == 0.0` and NaN muddy it - both are out of model).
    pub fn eq(&mut self, left: ExprId, right: ExprId) -> ExprId {
        self.fold_comparison(left, right, std::cmp::Ordering::is_eq, ExprNode::Eq)
    }

    /// Not-equal with constant folding (exact; see [`ExprArena::eq`]).
    pub fn ne(&mut self, left: ExprId, right: ExprId) -> ExprId {
        self.fold_comparison(left, right, std::cmp::Ordering::is_ne, ExprNode::Ne)
    }

    /// Less-than with constant folding (exact extended-real order).
    pub fn lt(&mut self, left: ExprId, right: ExprId) -> ExprId {
        self.fold_comparison(left, right, std::cmp::Ordering::is_lt, ExprNode::Lt)
    }

    /// Less-or-equal with constant folding (exact extended-real order).
    pub fn le(&mut self, left: ExprId, right: ExprId) -> ExprId {
        self.fold_comparison(left, right, std::cmp::Ordering::is_le, ExprNode::Le)
    }

    /// Greater-than with constant folding (exact extended-real order).
    pub fn gt(&mut self, left: ExprId, right: ExprId) -> ExprId {
        self.fold_comparison(left, right, std::cmp::Ordering::is_gt, ExprNode::Gt)
    }

    /// Greater-or-equal with constant folding (exact extended-real order).
    pub fn ge(&mut self, left: ExprId, right: ExprId) -> ExprId {
        self.fold_comparison(left, right, std::cmp::Ordering::is_ge, ExprNode::Ge)
    }

    fn fold_comparison(
        &mut self,
        left: ExprId,
        right: ExprId,
        matches_order: fn(std::cmp::Ordering) -> bool,
        build_node: fn(ExprId, ExprId) -> ExprNode,
    ) -> ExprId {
        let known_order = match (self.node(left), self.node(right)) {
            (ExprNode::IntConst(x), ExprNode::IntConst(y)) => Some(x.cmp(y)),
            (ExprNode::RealConst(x), ExprNode::RealConst(y)) => Some(x.cmp(y)),
            _ => self
                .order_against_infinity(left, right)
                .or_else(|| self.order_against_zero(left, right)),
        };

        match known_order {
            Some(order) => self.bool_val(matches_order(order)),
            None => self.push(build_node(left, right)),
        }
    }

    /// How `a` compares with `b` when one is an infinite constant and the other provably
    /// finite (masked softmax's `m == -inf` of a maximum of real logits); `None` otherwise.
    fn order_against_infinity(&self, a: ExprId, b: ExprId) -> Option<std::cmp::Ordering> {
        let infinity = |id: ExprId| match self.node(id) {
            ExprNode::RealConst(real) if real.is_infinite() => Some(real.is_pos_inf()),
            _ => None,
        };
        let below = |positive: bool| {
            if positive {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Less
            }
        };
        match (infinity(a), infinity(b)) {
            (Some(positive), None) if self.is_finite(b) => Some(below(positive)),
            (None, Some(positive)) if self.is_finite(a) => Some(below(positive).reverse()),
            _ => None,
        }
    }

    /// How `a` compares with `b` when one is zero and the other provably positive (a softmax
    /// denominator's `sum == 0` of exponentials); `None` otherwise.
    fn order_against_zero(&self, a: ExprId, b: ExprId) -> Option<std::cmp::Ordering> {
        let zero = |id: ExprId| match self.node(id) {
            ExprNode::IntConst(0) => true,
            ExprNode::RealConst(real) => real.is_zero(),
            _ => false,
        };
        match (zero(a), zero(b)) {
            (true, false) if self.is_positive(b) => Some(std::cmp::Ordering::Less),
            (false, true) if self.is_positive(a) => Some(std::cmp::Ordering::Greater),
            _ => None,
        }
    }

    /// Whether `id` is positive and finite in every execution: an exponential of a finite
    /// value, a positive finite constant, or a sum, product or maximum of such terms (a
    /// maximum needs one positive side and a finite other).
    fn is_positive(&self, id: ExprId) -> bool {
        self.domain_fact(id) == DomainFact::Positive
    }

    /// Whether `id` is finite in every execution: built only from finite constants and the
    /// launch's real unknowns (inputs, parameters, fresh symbols) by operations that keep reals
    /// finite. Division, logarithms and undefined values may not be, so they answer `false`.
    fn is_finite(&self, id: ExprId) -> bool {
        self.domain_fact(id) >= DomainFact::Finite
    }

    /// Walk the DAG in postorder to compute whether `root` is provably finite or positive in every
    /// execution. Division, logarithms, and undefined values answer [`DomainFact::Unknown`].
    pub(crate) fn domain_fact(&self, root: ExprId) -> DomainFact {
        use ExprNode::*;

        let step = |id: ExprId, lookup: &dyn Fn(ExprId) -> Option<DomainFact>| {
            let ask = |child: ExprId| lookup(child).ok_or(child);
            Ok(match self.node(id) {
                IntConst(value) => DomainFact::from_int(*value),
                RealConst(real) => DomainFact::from_real(real),
                Symbol(_) | ParamSymbol(_) | InputElement { .. } => DomainFact::Finite,
                Neg(operand) | RoundEven(operand) | Trunc(operand) | Floor(operand)
                | ToFloat(operand) => {
                    if ask(*operand)? >= DomainFact::Finite {
                        DomainFact::Finite
                    } else {
                        DomainFact::Unknown
                    }
                }
                Abs(operand) => ask(*operand)?,
                Exp(operand) => {
                    if ask(*operand)? >= DomainFact::Finite {
                        DomainFact::Positive
                    } else {
                        DomainFact::Unknown
                    }
                }
                Add(left, right) | Mul(left, right) => ask(*left)?.add_or_mul(ask(*right)?),
                Sub(left, right) | Min(left, right) => ask(*left)?.sub_or_min(ask(*right)?),
                Max(left, right) => ask(*left)?.max_op(ask(*right)?),
                _ => DomainFact::Unknown,
            })
        };

        if (root.0 as usize) < 16 {
            let mut facts = [DomainFact::Unknown; 16];
            for raw_id in 0..=root.0 {
                let lookup = |child: ExprId| (child.0 < raw_id).then(|| facts[child.0 as usize]);
                facts[raw_id as usize] =
                    step(ExprId(raw_id), &lookup).unwrap_or(DomainFact::Unknown);
            }
            return facts[root.0 as usize];
        }

        let mut facts = HashMap::new();
        let mut stack = vec![root];
        while let Some(&current) = stack.last() {
            match step(current, &|child| facts.get(&child).copied()) {
                Ok(fact) => {
                    facts.insert(current, fact);
                    stack.pop();
                }
                Err(unvisited) => stack.push(unvisited),
            }
        }
        facts[&root]
    }

    pub(crate) fn has_undefined(&self, root: ExprId) -> bool {
        if !self.has_undefined_node {
            return false;
        }
        let is_leaf_value = |node: &ExprNode| {
            matches!(
                node,
                ExprNode::IntConst(_)
                    | ExprNode::RealConst(_)
                    | ExprNode::BoolConst(_)
                    | ExprNode::Symbol(_)
                    | ExprNode::ParamSymbol(_)
                    | ExprNode::InputElement { .. }
            )
        };

        match self.node(root) {
            ExprNode::Undefined | ExprNode::Discarded => return true,
            node if is_leaf_value(node) => return false,
            _ => {}
        }

        let mut visited = HashSet::new();
        let mut stack = vec![root];
        while let Some(current) = stack.pop() {
            let mut found = false;
            self.node(current)
                .for_each_child(|child| match self.node(child) {
                    ExprNode::Undefined | ExprNode::Discarded => found = true,
                    node if is_leaf_value(node) => {}
                    _ if visited.insert(child) => stack.push(child),
                    _ => {}
                });
            if found {
                return true;
            }
        }
        false
    }

    // =================================================================
    // Boolean builders
    // =================================================================

    /// Logical AND, folding a constant operand.
    pub fn and(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.as_bool(a), self.as_bool(b)) {
            (Some(false), _) if !self.has_undefined(b) => self.bool_val(false),
            (_, Some(false)) if !self.has_undefined(a) => self.bool_val(false),
            (Some(true), _) => b,
            (_, Some(true)) => a,
            _ => self.push(ExprNode::And(a, b)),
        }
    }

    /// Logical OR, folding a constant operand.
    pub fn or(&mut self, a: ExprId, b: ExprId) -> ExprId {
        match (self.as_bool(a), self.as_bool(b)) {
            (Some(true), _) if !self.has_undefined(b) => self.bool_val(true),
            (_, Some(true)) if !self.has_undefined(a) => self.bool_val(true),
            (Some(false), _) => b,
            (_, Some(false)) => a,
            _ => self.push(ExprNode::Or(a, b)),
        }
    }

    /// Logical NOT, folding a constant operand.
    pub fn not(&mut self, a: ExprId) -> ExprId {
        match self.as_bool(a) {
            Some(b) => self.bool_val(!b),
            None => self.push(ExprNode::Not(a)),
        }
    }

    // =================================================================
    // Conditional (with eager folding on concrete condition)
    // =================================================================

    /// Select: cond ? then_val : else_val
    pub fn select(&mut self, cond: ExprId, then_val: ExprId, else_val: ExprId) -> ExprId {
        match self.as_bool(cond) {
            Some(true) => return then_val,
            Some(false) => return else_val,
            None => {}
        }
        if let Some(id) = self.try_fold_sign_select(cond, then_val, else_val) {
            return id;
        }
        self.push(ExprNode::Select(cond, then_val, else_val))
    }

    /// Return `(outer_operand, inner_operand, positive_arm)` for a zero-guarded signed-step select.
    pub fn signed_step(
        &self,
        cond: ExprId,
        then_val: ExprId,
        else_val: ExprId,
    ) -> Option<(ExprId, ExprId, ExprId)> {
        let against_zero = |left, right| {
            self.is_zero_const(right)
                .then_some(left)
                .or_else(|| self.is_zero_const(left).then_some(right))
        };
        let (outer, nonzero_arm, zero_arm) = match *self.node(cond) {
            ExprNode::Ne(left, right) => (against_zero(left, right)?, then_val, else_val),
            ExprNode::Eq(left, right) => (against_zero(left, right)?, else_val, then_val),
            _ => return None,
        };
        if !self.is_zero_const(zero_arm) {
            return None;
        }
        let ExprNode::Select(inner_cond, inner_then, inner_else) = *self.node(nonzero_arm) else {
            return None;
        };
        let (high, low) = match *self.node(inner_cond) {
            ExprNode::Gt(left, right) | ExprNode::Ge(left, right) => (left, right),
            ExprNode::Lt(left, right) | ExprNode::Le(left, right) => (right, left),
            _ => return None,
        };
        let (inner, pos_arm, neg_arm) = if self.is_zero_const(low) {
            (high, inner_then, inner_else)
        } else if self.is_zero_const(high) {
            (low, inner_else, inner_then)
        } else {
            return None;
        };
        if self.finite_nonzero_real(pos_arm)?.neg() != self.finite_nonzero_real(neg_arm)? {
            return None;
        }
        Some((outer, inner, pos_arm))
    }

    fn try_fold_sign_select(
        &mut self,
        cond: ExprId,
        then_val: ExprId,
        else_val: ExprId,
    ) -> Option<ExprId> {
        let (outer, inner, pos_arm) = self.signed_step(cond, then_val, else_val)?;
        if !structurally_equal(self, outer, self, inner) {
            return None;
        }
        let sign_v = self.sign(outer);
        Some(self.mul(sign_v, pos_arm))
    }

    fn finite_nonzero_real(&self, id: ExprId) -> Option<Real> {
        let value = match self.node(id) {
            &ExprNode::IntConst(n) => Real::from_i64(n),
            ExprNode::RealConst(x) => x.clone(),
            _ => return None,
        };
        // Reject infinities because the select evaluates to `0` at `v = 0` while `0 * inf` is
        // undefined.
        (!value.is_zero() && !value.is_infinite()).then_some(value)
    }

    /// Whether `id` is the exact constant zero (int or real).
    fn is_zero_const(&self, id: ExprId) -> bool {
        match self.node(id) {
            ExprNode::IntConst(0) => true,
            ExprNode::RealConst(x) => x.is_zero(),
            _ => false,
        }
    }

    // =================================================================
    // Conversions
    // =================================================================

    /// Convert to float (from int), with constant folding. The fold is
    /// exact (an i64 converts to the rational it denotes, not to the
    /// nearest f64), matching canon's identity treatment of `ToFloat`.
    pub fn to_float(&mut self, a: ExprId) -> ExprId {
        if let ExprNode::IntConst(v) = *self.node(a) {
            return self.real(Real::from_i64(v));
        }
        self.push(ExprNode::ToFloat(a))
    }

    /// Create a discarded-value node.
    pub fn discarded(&mut self) -> ExprId {
        self.push(ExprNode::Discarded)
    }
}
