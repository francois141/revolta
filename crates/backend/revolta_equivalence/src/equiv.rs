//! Equivalence checking of symbolic expressions: a thin wrapper over `canon`.
//! Use one `EquivSession` for many elements of a kernel pair, so shared
//! structure (score polys, softmax denominators) is free after the first.

use crate::canon::{CanonError, CoeffError, Session};

use revolta_common::logging::info;
use revolta_expr::{ExprArena, ExprId, ExprNode, RealRepr};

/// Errors from equivalence checking.
#[derive(Debug)]
pub enum EquivError {
    /// The decision procedure failed (undefined value, coefficient
    /// overflow, or an oversized VC).
    Canon(CanonError),
}

impl From<CanonError> for EquivError {
    fn from(e: CanonError) -> Self {
        Self::Canon(e)
    }
}

impl std::fmt::Display for EquivError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Canon(e) => write!(f, "{}", e),
        }
    }
}

impl std::error::Error for EquivError {}

pub type EquivResult<T> = Result<T, EquivError>;

/// A reusable checking session fixed to one kernel pair (memos key on
/// `(Side, ExprId)`). Past a term bound its intern tables are dropped and
/// rebuilt lazily, trading re-canonicalization for a hard memory cap.
pub struct EquivSession<'a> {
    session: Session,
    recycle_terms: usize,
    arena1: &'a ExprArena,
    arena2: &'a ExprArena,
}

/// Default recycle bound. Bytes per term are workload-dependent: polynomial
/// terms (matmul) run a few hundred bytes, exp-heavy attention terms average
/// 2-4 KB, so 4M terms retains roughly 1-16 GiB.
pub const DEFAULT_RECYCLE_TERMS: usize = 4_000_000;

impl<'a> EquivSession<'a> {
    pub fn new(arena1: &'a ExprArena, arena2: &'a ExprArena) -> Self {
        Self::with_recycle_terms(arena1, arena2, DEFAULT_RECYCLE_TERMS)
    }

    /// A session that recycles its intern tables past `recycle_terms`
    /// interned terms (`0` = never): lower bounds memory, costs re-canon.
    pub fn with_recycle_terms(
        arena1: &'a ExprArena,
        arena2: &'a ExprArena,
        recycle_terms: usize,
    ) -> Self {
        Self {
            session: Session::new(),
            recycle_terms,
            arena1,
            arena2,
        }
    }

    /// Check whether `e1` (in the first arena) and `e2` (in the second)
    /// are equivalent over the reals. Coefficients that outgrow i128 leave the pair not shown
    /// equal, as any pair outside the fragment is; the session restarts after one.
    pub fn check(&mut self, e1: ExprId, e2: ExprId) -> EquivResult<bool> {
        // Canon's rationals carry no infinities: an element that is an infinite constant
        // (a masked logit's -inf) equals only the same constant, and is not shown equal to
        // anything else (a refutation still needs the numeric oracle).
        let infinity_repr = |arena: &'a ExprArena, expr: ExprId| -> Option<&'a RealRepr> {
            match arena.node(expr) {
                ExprNode::RealConst(real) => match real.repr() {
                    repr @ (RealRepr::NegInf | RealRepr::PosInf) => Some(repr),
                    RealRepr::Rational(_) => None,
                },
                _ => None,
            }
        };
        match (
            infinity_repr(self.arena1, e1),
            infinity_repr(self.arena2, e2),
        ) {
            (Some(left), Some(right)) => return Ok(left == right),
            (Some(_), None) | (None, Some(_)) => return Ok(false),
            (None, None) => {}
        }
        if self.recycle_terms != 0 && self.session.interned_terms() > self.recycle_terms {
            info!(
                "recycling VC session at {} interned terms",
                self.session.interned_terms()
            );
            self.session = Session::new();
        }
        match self
            .session
            .check_equivalent(self.arena1, e1, self.arena2, e2)
        {
            Err(CanonError::Coeff(CoeffError::Overflow)) => {
                info!("coefficient overflow: element not shown equal");
                self.session = Session::new();
                Ok(false)
            }
            result => Ok(result?),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_session_reuse_across_elements() {
        let mut arena = ExprArena::new();
        let sid = arena.intern_string("a");
        let tid = arena.intern_string("b");
        let elements: Vec<(ExprId, ExprId)> = (0..3)
            .map(|i| {
                let a = arena.input_element(sid, i);
                let b = arena.input_element(tid, i);
                (arena.add(a, b), arena.add(b, a))
            })
            .collect();
        let mut session = EquivSession::with_recycle_terms(&arena, &arena, 4);
        assert!(session.check(elements[0].0, elements[0].1).unwrap());
        assert!(session.check(elements[1].0, elements[1].1).unwrap());
        let before_recycle = session.session.interned_terms();
        assert!(before_recycle > 4);

        assert!(session.check(elements[2].0, elements[2].1).unwrap());
        assert!(session.session.interned_terms() < before_recycle);
    }

    #[test]
    fn infinities_and_wide_coefficients_leave_session_usable() {
        let mut arena = ExprArena::new();
        let input = arena.param_symbol("x");
        let (neg_inf, pos_inf) = (
            arena.float_from_f64(f64::NEG_INFINITY).unwrap(),
            arena.float_from_f64(f64::INFINITY).unwrap(),
        );
        let wide_odd = rug::Rational::from((rug::Integer::from(1) << 200u32) + 1u32);
        let overflow_const = arena.real(revolta_expr::Real::from_rational(wide_odd));

        let mut session = EquivSession::new(&arena, &arena);
        let baseline_terms = session.session.interned_terms();
        assert!(session.check(neg_inf, neg_inf).unwrap());
        assert!(!session.check(neg_inf, pos_inf).unwrap());
        assert!(!session.check(neg_inf, input).unwrap());
        assert!(!session.check(input, overflow_const).unwrap());
        assert_eq!(session.session.interned_terms(), baseline_terms);
        assert!(session.check(input, input).unwrap());
    }

    /// Regression: a named symbol spelling a machine symbol's name (`"s{N}"`)
    /// must not intern to the same canon variable as machine `Symbol(N)`.
    #[test]
    fn named_symbol_does_not_alias_machine_symbol() {
        use revolta_expr::ExprNode;

        let mut arena = ExprArena::new();
        let machine = arena.symbol();
        let ExprNode::Symbol(sym) = *arena.node(machine) else {
            panic!("arena.symbol() must produce ExprNode::Symbol");
        };
        let named = arena.param_symbol(sym.to_string());
        assert!(
            !EquivSession::new(&arena, &arena)
                .check(machine, named)
                .unwrap(),
            "machine Symbol({}) and NamedSymbol(\"{}\") are independent values",
            sym.0,
            sym
        );
        // And a named symbol still correlates with itself across arenas.
        let mut other = ExprArena::new();
        let named_other = other.param_symbol(sym.to_string());
        assert!(
            EquivSession::new(&arena, &other)
                .check(named, named_other)
                .unwrap()
        );
    }
}
