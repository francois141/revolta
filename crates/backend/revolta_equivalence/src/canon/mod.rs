//! The decision procedure: canonicalize into interned `Σ c·monomial·e^{poly}`
//! rationals and decide equality (`docs/canonicalizer-plan.md`). One `Session`
//! per run, so equal canonical objects have equal ids everywhere.

mod arena;
mod canonicalize;
mod coeff;
mod ops;

use std::collections::HashMap;

use revolta_expr::{ExprArena, ExprId};

pub use coeff::CoeffError;

use arena::{CanonArena, Rat, TermId};

/// Which kernel of a VC pair an expression comes from (memo key component;
/// the two kernels have independent `ExprArena`s with overlapping ids).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    Reference,
    Optimized,
}

/// Errors from canonicalization or equality checking.
#[derive(Debug, Clone, PartialEq)]
pub enum CanonError {
    /// Coefficient arithmetic failed (overflow / non-finite constant).
    Coeff(CoeffError),
    /// A factor power exceeded u32.
    PowerOverflow,
    /// Division by a (symbolically) zero denominator.
    DivisionByZero,
    /// An `Undefined`/`Discarded` value reached the decision procedure.
    Undefined,
    /// The session's term-operation budget was exhausted.
    Budget { limit: u64 },
}

impl From<CoeffError> for CanonError {
    fn from(e: CoeffError) -> Self {
        Self::Coeff(e)
    }
}

impl std::fmt::Display for CanonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Coeff(e) => write!(f, "{}", e),
            Self::PowerOverflow => write!(f, "monomial power overflowed"),
            Self::DivisionByZero => write!(f, "division by a symbolically zero value"),
            Self::Undefined => write!(f, "cannot check equivalence of undefined values"),
            Self::Budget { limit } => {
                write!(f, "VC too large: exceeded {} term operations", limit)
            }
        }
    }
}

impl std::error::Error for CanonError {}

/// Default term-operation budget: enough for the paper's largest VCs
/// (FlashAttention canonicalization is ~10^8 term ops) with headroom, small
/// enough to fail within tens of seconds instead of hanging.
pub const DEFAULT_BUDGET: u64 = 4_000_000_000;

/// One canonicalization session: intern tables + memos + budget. Only shared
/// results are interned; single-use chains stay transient owned vectors, so a
/// K-step accumulator costs O(K) memory, not O(K^2).
pub struct Session {
    pub(crate) arena: CanonArena,
    pub(crate) expr_memo: HashMap<(Side, ExprId), Rat>,
    pub(crate) term_mul_memo: HashMap<(TermId, TermId), TermId>,
    /// Per side: how many parents each `ExprId` has (over the whole arena)
    pub(crate) ref_counts: HashMap<Side, Vec<u32>>,
    pub(crate) ops: u64,
    pub(crate) budget: u64,
}

impl Session {
    pub fn new() -> Self {
        Self::with_budget(DEFAULT_BUDGET)
    }

    pub fn with_budget(budget: u64) -> Self {
        Self {
            arena: CanonArena::new(),
            expr_memo: HashMap::new(),
            term_mul_memo: HashMap::new(),
            ref_counts: HashMap::new(),
            ops: 0,
            budget,
        }
    }

    /// Number of interned terms - the dominant memory consumer. Recycle the
    /// session when this grows large: chain terms are interned per element,
    /// only partly shared.
    pub fn interned_terms(&self) -> usize {
        self.arena.terms.len()
    }

    /// Canonicalize two expressions (possibly from different arenas) and
    /// decide their equality over the reals.
    pub fn check_equivalent(
        &mut self,
        arena_a: &ExprArena,
        a: ExprId,
        arena_b: &ExprArena,
        b: ExprId,
    ) -> Result<bool, CanonError> {
        let ra = self.canonicalize(Side::Reference, arena_a, a)?;
        let rb = self.canonicalize(Side::Optimized, arena_b, b)?;
        self.equivalent(ra, rb)
    }
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use revolta_expr::ExprArena;

    fn check(arena: &ExprArena, a: ExprId, b: ExprId) -> bool {
        Session::new().check_equivalent(arena, a, arena, b).unwrap()
    }

    #[test]
    fn test_commutativity_and_association() {
        let mut ar = ExprArena::new();
        let (a, b, c) = (
            ar.param_symbol("a"),
            ar.param_symbol("b"),
            ar.param_symbol("c"),
        );
        let ab = ar.add(a, b);
        let e1 = ar.add(ab, c);
        let bc = ar.add(b, c);
        let e2 = ar.add(c, ab);
        let e3 = ar.add(a, bc);
        assert!(check(&ar, e1, e2));
        assert!(check(&ar, e1, e3));

        let prod_ab = ar.mul(a, b);
        let left_prod = ar.mul(prod_ab, c);
        let prod_ca = ar.mul(c, a);
        let right_prod = ar.mul(b, prod_ca);
        assert!(check(&ar, left_prod, right_prod));
    }

    #[test]
    fn test_distribution() {
        let mut ar = ExprArena::new();
        let (a, b, c) = (
            ar.param_symbol("a"),
            ar.param_symbol("b"),
            ar.param_symbol("c"),
        );
        let bc = ar.add(b, c);
        let e1 = ar.mul(a, bc);
        let ab = ar.mul(a, b);
        let ac = ar.mul(a, c);
        let e2 = ar.add(ab, ac);
        assert!(check(&ar, e1, e2));

        let (two, sum_ab, diff_ab) = (ar.int(2), ar.add(a, b), ar.sub(a, b));
        let (sq_a, sq_b) = (ar.mul(a, a), ar.mul(b, b));
        let square = ar.mul(sum_ab, sum_ab);
        let two_ab = ar.mul(two, ab);
        let sum_squares = ar.add(sq_a, sq_b);
        let expanded_square = ar.add(sum_squares, two_ab);
        assert!(check(&ar, square, expanded_square));

        let product_sum_diff = ar.mul(diff_ab, sum_ab);
        let diff_squares = ar.sub(sq_a, sq_b);
        assert!(check(&ar, product_sum_diff, diff_squares));
    }

    #[test]
    fn test_cancellation() {
        // a + b - a == b  (E + (-E) = 0)
        let mut ar = ExprArena::new();
        let (a, b) = (ar.param_symbol("a"), ar.param_symbol("b"));
        let ab = ar.add(a, b);
        let e1 = ar.sub(ab, a);
        assert!(check(&ar, e1, b));
    }

    #[test]
    fn test_not_equivalent() {
        let mut ar = ExprArena::new();
        let (a, b) = (ar.param_symbol("a"), ar.param_symbol("b"));
        assert!(!check(&ar, a, b));
        let two_a = ar.add(a, a);
        assert!(!check(&ar, two_a, a));
    }

    #[test]
    fn test_exp_fusion() {
        let mut ar = ExprArena::new();
        let (a, b) = (ar.param_symbol("a"), ar.param_symbol("b"));
        let ea = ar.exp(a);
        let eb = ar.exp(b);
        let e1 = ar.mul(ea, eb);
        let apb = ar.add(a, b);
        let e2 = ar.exp(apb);
        assert!(check(&ar, e1, e2));

        let na = ar.neg(a);
        let ena = ar.exp(na);
        let prod = ar.mul(ea, ena);
        let one = ar.float_from_f64(1.0).unwrap();
        assert!(check(&ar, prod, one));

        let sq_ea = ar.mul(ea, ea);
        let double_a = ar.add(a, a);
        let exp_double_a = ar.exp(double_a);
        assert!(check(&ar, sq_ea, exp_double_a));
    }

    #[test]
    fn test_exp_log_needs_positive_argument() {
        // e^{log x} is not x: at x = -1 hardware gives NaN.
        let mut ar = ExprArena::new();
        let x = ar.param_symbol("x");
        let log_x = ar.log(x);
        let exp_log_x = ar.exp(log_x);
        assert!(!check(&ar, exp_log_x, x));

        // Nor is an even power alone enough: x^2 may be zero, and
        // e^{-log(x^2)} = +inf there, not 1/0.
        let xx = ar.mul(x, x);
        let log_xx = ar.log(xx);
        let neg_log_xx = ar.neg(log_xx);
        let exp_neg_log_xx = ar.exp(neg_log_xx);
        let one = ar.float_from_f64(1.0).unwrap();
        let recip_xx = ar.div(one, xx);
        assert!(!check(&ar, exp_neg_log_xx, recip_xx));

        // Adding 1 makes x^2 + 1 strictly positive, so exp(log(x^2 + 1)) cancels.
        let xx1 = ar.add(xx, one);
        let log_xx1 = ar.log(xx1);
        let exp_log_xx1 = ar.exp(log_xx1);
        assert!(check(&ar, exp_log_xx1, xx1));

        // `exp` with a fractional argument cannot fuse into a monomial and stays an unfolded
        // `exp` atom, which is still strictly positive so `exp(log(...))` cancels.
        let rational_arg = ar.div(x, xx1);
        let opaque_exp = ar.exp(rational_arg);
        let log_opaque = ar.log(opaque_exp);
        let cancelled_opaque = ar.exp(log_opaque);
        assert!(check(&ar, cancelled_opaque, opaque_exp));
    }

    #[test]
    fn test_exp_log_cancels_sum_of_exps() {
        // The log-space normalizer: e^{a + log(e^b + e^c)} = e^{a+b} + e^{a+c}.
        let mut ar = ExprArena::new();
        let (a, b, c) = (
            ar.param_symbol("a"),
            ar.param_symbol("b"),
            ar.param_symbol("c"),
        );

        // Compute left side
        let (eb, ec) = (ar.exp(b), ar.exp(c));
        let sum = ar.add(eb, ec);
        let log_sum = ar.log(sum);
        let arg = ar.add(a, log_sum);
        let lhs = ar.exp(arg);

        // Compute right side
        let ab = ar.add(a, b);
        let ac = ar.add(a, c);
        let (eab, eac) = (ar.exp(ab), ar.exp(ac));
        let rhs = ar.add(eab, eac);

        assert!(check(&ar, lhs, rhs));
    }

    #[test]
    fn test_log_space_flash_attention_normalizer() {
        // Two blocks of FlashAttention's log-space running normalizer,
        // l = m + log(e^{l_prev - m} + sum_j e^{x_j - m}), must still
        // cancel back to the plain softmax: e^{x0 - l} = e^{x0} / sum e^{x}.
        let mut ar = ExprArena::new();
        let x: Vec<ExprId> = (0..4).map(|i| ar.param_symbol(format!("x{i}"))).collect();

        let m1 = ar.max(x[0], x[1]);
        let d0 = ar.sub(x[0], m1);
        let d1 = ar.sub(x[1], m1);
        let (e0, e1) = (ar.exp(d0), ar.exp(d1));
        let s1 = ar.add(e0, e1);
        let log_s1 = ar.log(s1);
        let l1 = ar.add(m1, log_s1);

        let m23 = ar.max(x[2], x[3]);
        let m2 = ar.max(m1, m23);
        let dl = ar.sub(l1, m2);
        let d2 = ar.sub(x[2], m2);
        let d3 = ar.sub(x[3], m2);
        let (el, e2, e3) = (ar.exp(dl), ar.exp(d2), ar.exp(d3));
        let s2 = ar.add(el, e2);
        let s2 = ar.add(s2, e3);
        let log_s2 = ar.log(s2);
        let l2 = ar.add(m2, log_s2);

        let p0 = ar.sub(x[0], l2);
        let lhs = ar.exp(p0);

        let ex: Vec<ExprId> = x.iter().map(|&xi| ar.exp(xi)).collect();
        let mut total = ex[0];
        for &e in &ex[1..] {
            total = ar.add(total, e);
        }
        let rhs = ar.div(ex[0], total);
        assert!(check(&ar, lhs, rhs));
    }

    #[test]
    fn test_exact_float_coefficients() {
        // 0.125 * (a + a) == 0.25 * a, exactly.
        let mut ar = ExprArena::new();
        let a = ar.param_symbol("a");
        let aa = ar.add(a, a);
        let eighth = ar.float_from_f64(0.125).unwrap();
        let e1 = ar.mul(eighth, aa);
        let quarter = ar.float_from_f64(0.25).unwrap();
        let e2 = ar.mul(quarter, a);
        assert!(check(&ar, e1, e2));
    }

    #[test]
    fn test_max_rules() {
        let mut ar = ExprArena::new();
        let (a, b, c) = (
            ar.param_symbol("a"),
            ar.param_symbol("b"),
            ar.param_symbol("c"),
        );
        let mab = ar.max(a, b);
        let e1 = ar.max(mab, c);
        let mca = ar.max(c, a);
        let e2 = ar.max(b, mca);
        assert!(check(&ar, e1, e2));

        let min_ab = ar.min(a, b);
        let min_ca = ar.min(c, a);
        let left_min = ar.min(min_ab, c);
        let right_min = ar.min(b, min_ca);
        assert!(check(&ar, left_min, right_min));

        let (sum_ab, sum_ba) = (ar.add(a, b), ar.add(b, a));
        let dedup_min = ar.min(sum_ab, sum_ba);
        assert!(check(&ar, dedup_min, sum_ab));

        let mixed = ar.max(min_ab, c);
        assert!(!check(&ar, mab, min_ab) && !check(&ar, mixed, e1));
    }

    #[test]
    fn test_fraction_normalization() {
        let mut ar = ExprArena::new();
        let (a, b, c, d, m) = (
            ar.param_symbol("a"),
            ar.param_symbol("b"),
            ar.param_symbol("c"),
            ar.param_symbol("d"),
            ar.param_symbol("m"),
        );
        let em = ar.exp(m);
        let e1 = ar.div(a, em);
        let nm = ar.neg(m);
        let enm = ar.exp(nm);
        let e2 = ar.mul(a, enm);
        assert!(check(&ar, e1, e2));

        let (frac_ab, frac_cb, frac_cd) = (ar.div(a, b), ar.div(c, b), ar.div(c, d));
        let same_denom_sum = ar.add(frac_ab, frac_cb);
        let sum_ac = ar.add(a, c);
        let expected_same = ar.div(sum_ac, b);
        assert!(check(&ar, same_denom_sum, expected_same));

        let cross_sum = ar.add(frac_ab, frac_cd);
        let (prod_ad, prod_bc, prod_bd) = (ar.mul(a, d), ar.mul(b, c), ar.mul(b, d));
        let cross_num = ar.add(prod_ad, prod_bc);
        let expected_cross = ar.div(cross_num, prod_bd);
        assert!(check(&ar, cross_sum, expected_cross));

        let nested_quotient = ar.div(frac_ab, frac_cd);
        let expected_quotient = ar.div(prod_ad, prod_bc);
        assert!(check(&ar, nested_quotient, expected_quotient));

        let prod_ab = ar.mul(a, b);
        let cancelled_factor = ar.div(prod_ab, b);
        assert!(check(&ar, cancelled_factor, a));

        let (three, four, quarter) = (ar.int(3), ar.int(4), ar.float_from_f64(0.25).unwrap());
        let (div_four, mul_quarter) = (ar.div(a, four), ar.mul(quarter, a));
        let third_a = ar.div(a, three);
        let rescaled_third = ar.mul(three, third_a);
        assert!(check(&ar, div_four, mul_quarter) && check(&ar, rescaled_third, a));

        // Top-level equality cross-multiplies fractions, so wrap both in `sqrt` to check that
        // `(2 * a) / (2 * (b + c))` scales its denominator's leading coefficient to `1`.
        let two = ar.int(2);
        let sum_bc = ar.add(b, c);
        let (double_a, double_bc) = (ar.mul(two, a), ar.mul(two, sum_bc));
        let (scaled_frac, unit_frac) = (ar.div(double_a, double_bc), ar.div(a, sum_bc));
        let (scaled_root, unit_root) = (ar.sqrt(scaled_frac), ar.sqrt(unit_frac));
        assert!(check(&ar, scaled_root, unit_root));

        let zero_denom = ar.sub(b, b);
        let div_zero = ar.div(a, zero_denom);
        assert!(matches!(
            Session::new().check_equivalent(&ar, div_zero, &ar, a),
            Err(CanonError::DivisionByZero)
        ));
    }

    #[test]
    fn test_online_softmax_paper_example() {
        // The paper's Section 2 example at N = 4: naive softmax equals the
        // online (FlashAttention) formulation with running max and rescaled
        // denominator.
        let mut ar = ExprArena::new();
        let xs: Vec<ExprId> = (0..4)
            .map(|i| ar.param_symbol(format!("x[{}]", i)))
            .collect();

        // Naive: y_i = e^{x_i} / Σ e^{x_j}
        let exps: Vec<ExprId> = xs.iter().map(|&x| ar.exp(x)).collect();
        let mut d_naive = exps[0];
        for &e in &exps[1..] {
            d_naive = ar.add(d_naive, e);
        }

        // Online: running max m_j, d = d*e^{m_prev - m} + e^{x_j - m}
        let neg_inf = ar.float_from_f64(f64::NEG_INFINITY).unwrap();
        let zero = ar.float_from_f64(0.0).unwrap();
        let (mut m_prev, mut d_online) = (neg_inf, zero);
        for &x in &xs {
            let m = ar.max(m_prev, x);
            let dm = ar.sub(m_prev, m);
            let scale = ar.exp(dm);
            let xm = ar.sub(x, m);
            let e = ar.exp(xm);
            let scaled = ar.mul(d_online, scale);
            d_online = ar.add(scaled, e);
            m_prev = m;
        }

        // y_0 both ways.
        let y_naive = ar.div(exps[0], d_naive);
        let x0m = ar.sub(xs[0], m_prev);
        let e0m = ar.exp(x0m);
        let y_online = ar.div(e0m, d_online);

        assert!(check(&ar, y_naive, y_online));

        // Perturbed online result must be rejected.
        let x1m = ar.sub(xs[1], m_prev);
        let e1m = ar.exp(x1m);
        let y_wrong = ar.div(e1m, d_online);
        let half_rescaled = ar.div(e0m, d_naive);
        assert!(!check(&ar, y_naive, y_wrong));
        assert!(!check(&ar, y_online, half_rescaled) && !check(&ar, y_naive, half_rescaled));
    }

    #[test]
    fn test_budget_error() {
        let mut ar = ExprArena::new();
        let (a, b, c, d) = (
            ar.param_symbol("a"),
            ar.param_symbol("b"),
            ar.param_symbol("c"),
            ar.param_symbol("d"),
        );
        let ab = ar.add(a, b);
        let cd = ar.add(c, d);
        let p = ar.mul(ab, cd);
        let mut session = Session::with_budget(2);
        assert!(matches!(
            session.check_equivalent(&ar, p, &ar, p),
            Err(CanonError::Budget { .. })
        ));
    }

    #[test]
    fn test_undefined_error() {
        let mut ar = ExprArena::new();
        let a = ar.param_symbol("a");
        let u = ar.undefined();
        assert!(matches!(
            Session::new().check_equivalent(&ar, a, &ar, u),
            Err(CanonError::Undefined)
        ));
    }

    #[test]
    fn test_select_rules() {
        let mut ar = ExprArena::new();
        let (x, y) = (ar.param_symbol("x"), ar.param_symbol("y"));
        let (zero, one, neg_one) = (ar.int(0), ar.int(1), ar.int(-1));
        let step = |ar: &mut ExprArena, outer, inner| {
            let pos = ar.gt(inner, zero);
            let arm = ar.select(pos, one, neg_one);
            let nz = ar.ne(outer, zero);
            ar.select(nz, arm, zero)
        };
        let two_x = ar.add(x, x);
        let x_alg = ar.sub(two_x, x);
        let (good, bad, sign_x) = (step(&mut ar, x, x_alg), step(&mut ar, x, y), ar.sign(x));
        assert!(check(&ar, good, sign_x) && !check(&ar, bad, sign_x));

        let (eq_xy, eq_yx) = (ar.eq(x, y), ar.eq(y, x));
        let (xy, yx) = (ar.add(x, y), ar.add(y, x));
        let (sel_xy, sel_yx, same_arms) = (
            ar.select(eq_xy, x, zero),
            ar.select(eq_yx, x, zero),
            ar.select(eq_xy, xy, yx),
        );
        assert!(check(&ar, sel_xy, sel_yx) && check(&ar, same_arms, xy));

        let x_plus_one = ar.add(x, one);
        let (always_gt, always_le) = (ar.gt(x_plus_one, x), ar.le(x_plus_one, x));
        let (taken_true, taken_false) = (ar.select(always_gt, x, y), ar.select(always_le, x, y));
        assert!(check(&ar, taken_true, x) && check(&ar, taken_false, y));

        let (lt_xy, gt_yx) = (ar.lt(x, y), ar.gt(y, x));
        let (mirrored_lt, mirrored_gt) = (ar.select(lt_xy, one, zero), ar.select(gt_yx, one, zero));
        assert!(check(&ar, mirrored_lt, mirrored_gt));

        // Equal arms must still reject division by zero inside the condition.
        let rem_zero = ar.rem(x, zero);
        let zero_cond = ar.eq(rem_zero, zero);
        let guarded_rem_zero = ar.select(zero_cond, x, x);
        assert!(matches!(
            Session::new().check_equivalent(&ar, guarded_rem_zero, &ar, x),
            Err(CanonError::DivisionByZero)
        ));
    }
}

#[cfg(test)]
mod chain_perf_tests {
    use super::*;
    use revolta_expr::ExprArena;

    #[test]
    fn test_chain_ops_linear() {
        // A K-step multiply-accumulate chain must canonicalize in O(K) term ops.
        let mut ar = ExprArena::new();
        let k = 1000u32;
        let mut acc = ar.float_from_f64(0.0).unwrap();
        for i in 0..k {
            let a = ar.param_symbol(format!("A[{}]", i));
            let b = ar.param_symbol(format!("B[{}]", i));
            let product = ar.mul(a, b);
            acc = ar.add(product, acc);
        }
        let mut session = Session::new();
        let _ = session.canonicalize(Side::Reference, &ar, acc).unwrap();
        let ops = session.ops;
        assert!(
            ops < 20_000,
            "chain of {} steps took {} term ops (expected O(K))",
            k,
            ops
        );
    }
}
