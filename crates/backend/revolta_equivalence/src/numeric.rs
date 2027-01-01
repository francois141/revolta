//! Seeded `f64` interval evaluation of expression DAGs over `[-1, 1)` samples.

use std::collections::HashMap;

use revolta_expr::{ExprArena, ExprId, ExprNode, Real, RealRepr, SymbolRef, structurally_equal};

/// Numeric evaluation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum NumericError {
    Indeterminate,
    /// An integer-only operation (bitwise, remainder, or array index) received a real value.
    NonInteger,
    ZeroRemainderDivisor,
    /// An `Undefined`/`Discarded` value was reached.
    Undefined,
}

impl std::fmt::Display for NumericError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Indeterminate => {
                write!(
                    f,
                    "numeric evaluation could not resolve a finite real enclosure"
                )
            }
            Self::Undefined => write!(f, "numeric evaluation reached an undefined value"),
            Self::NonInteger => {
                write!(
                    f,
                    "numeric evaluation reached an integer-only operation on a real value"
                )
            }
            Self::ZeroRemainderDivisor => {
                write!(f, "numeric evaluation divided by zero in remainder")
            }
        }
    }
}

impl std::error::Error for NumericError {}

// Heuristic ULP padding above `libm`'s empirical rounding error on `f64` transcendentals.
const TRANSCENDENTAL_ULPS: u32 = 8;

// Bounds satisfy `low <= high`, and infinite values only appear as exact `low == high` points.
#[derive(Debug, Clone, Copy)]
struct Interval {
    low: f64,
    high: f64,
}

/// Evaluated value of an expression node: either a real enclosure or an exact integer.
#[derive(Debug, Clone, Copy)]
enum Val {
    Real(Interval),
    Int(i64),
}

impl Interval {
    const fn exact(v: f64) -> Self {
        Self { low: v, high: v }
    }

    fn enclose(low: f64, high: f64) -> Result<Self, NumericError> {
        if (low.is_finite() && high.is_finite() && low <= high) || low == high {
            Ok(Self { low, high })
        } else {
            Err(NumericError::Indeterminate)
        }
    }

    fn widen(mut low: f64, mut high: f64, ulps: u32) -> Result<Self, NumericError> {
        for _ in 0..ulps {
            low = low.next_down();
            high = high.next_up();
        }
        (low.is_finite() && high.is_finite() && low <= high)
            .then_some(Self { low, high })
            .ok_or(NumericError::Indeterminate)
    }

    fn corners(self, other: Self, op: fn(f64, f64) -> f64) -> Result<Self, NumericError> {
        let values = [
            op(self.low, other.low),
            op(self.low, other.high),
            op(self.high, other.low),
            op(self.high, other.high),
        ];
        Self::widen(
            values.into_iter().fold(f64::INFINITY, f64::min),
            values.into_iter().fold(f64::NEG_INFINITY, f64::max),
            1,
        )
    }

    fn from_truth(truth: Option<bool>) -> Self {
        match truth {
            Some(flag) => Self::exact(if flag { 1.0 } else { 0.0 }),
            None => Self {
                low: 0.0,
                high: 1.0,
            },
        }
    }

    fn map(self, op: fn(f64) -> f64) -> Result<Self, NumericError> {
        Self::enclose(op(self.low), op(self.high))
    }

    fn map_transcendental(self, op: fn(f64) -> f64) -> Result<Self, NumericError> {
        Self::widen(op(self.low), op(self.high), TRANSCENDENTAL_ULPS)
    }

    fn is_finite(self) -> bool {
        self.low.is_finite() && self.high.is_finite()
    }

    fn contains_zero(self) -> bool {
        self.low <= 0.0 && 0.0 <= self.high
    }

    fn truth(self) -> Option<bool> {
        if self.low == 0.0 && self.high == 0.0 {
            Some(false)
        } else if !self.contains_zero() {
            Some(true)
        } else {
            None
        }
    }

    fn eq_truth(self, other: Self) -> Option<bool> {
        if self.low == self.high && other.low == other.high && self.low == other.low {
            Some(true)
        } else if self.high < other.low || other.high < self.low {
            Some(false)
        } else {
            None
        }
    }

    fn lt_truth(self, other: Self) -> Option<bool> {
        if self.high < other.low {
            Some(true)
        } else if self.low >= other.high {
            Some(false)
        } else {
            None
        }
    }

    fn neg(self) -> Self {
        Self {
            low: -self.high,
            high: -self.low,
        }
    }

    fn add(self, other: Self) -> Result<Self, NumericError> {
        if self.is_finite() && other.is_finite() {
            Self::widen(self.low + other.low, self.high + other.high, 1)
        } else {
            let sum = self.low + other.low;
            Self::enclose(sum, sum)
        }
    }

    fn mul(self, other: Self) -> Result<Self, NumericError> {
        if self.is_finite() && other.is_finite() {
            self.corners(other, std::ops::Mul::mul)
        } else if self.contains_zero() || other.contains_zero() {
            Err(NumericError::Indeterminate)
        } else {
            let product = self.low * other.low;
            Self::enclose(product, product)
        }
    }

    fn div(self, other: Self) -> Result<Self, NumericError> {
        if !self.is_finite() || !other.is_finite() || other.contains_zero() {
            return Err(NumericError::Indeterminate);
        }
        self.corners(other, std::ops::Div::div)
    }

    fn exp(self) -> Result<Self, NumericError> {
        if self.low == f64::NEG_INFINITY {
            return Ok(Self::exact(0.0));
        }
        if self.low == f64::INFINITY {
            return Ok(Self::exact(f64::INFINITY));
        }
        let widened = self.map_transcendental(libm::exp)?;
        Ok(Self {
            low: widened.low.max(0.0),
            high: widened.high,
        })
    }

    fn log(self) -> Result<Self, NumericError> {
        if !self.is_finite() || self.low <= 0.0 {
            return Err(NumericError::Indeterminate);
        }
        self.map_transcendental(libm::log)
    }

    fn sqrt(self) -> Result<Self, NumericError> {
        if !self.is_finite() || self.low < 0.0 {
            return Err(NumericError::Indeterminate);
        }
        if self.high == 0.0 {
            return Ok(Self::exact(0.0));
        }
        let widened = Self::widen(self.low.sqrt(), self.high.sqrt(), 1)?;
        Ok(Self {
            low: widened.low.max(0.0),
            high: widened.high,
        })
    }

    fn erf(self) -> Result<Self, NumericError> {
        if !self.is_finite() {
            return Err(NumericError::Indeterminate);
        }
        self.map_transcendental(libm::erf)
    }

    fn gelu(self) -> Result<Self, NumericError> {
        if !self.is_finite() {
            return Err(NumericError::Indeterminate);
        }
        let coeff = Self::widen(0.044715, 0.044715, 1)?;
        let root_two_over_pi = (2.0 / std::f64::consts::PI).sqrt();
        let scale = Self::widen(root_two_over_pi, root_two_over_pi, 4)?;
        let cubic = coeff.mul(self.mul(self)?.mul(self)?)?;
        let tanh = scale
            .mul(self.add(cubic)?)?
            .map_transcendental(libm::tanh)?;
        Self::exact(0.5).mul(self)?.mul(Self::exact(1.0).add(tanh)?)
    }

    fn max(self, other: Self) -> Result<Self, NumericError> {
        Self::enclose(self.low.max(other.low), self.high.max(other.high))
    }

    fn min(self, other: Self) -> Result<Self, NumericError> {
        Self::enclose(self.low.min(other.low), self.high.min(other.high))
    }

    fn abs(self) -> Result<Self, NumericError> {
        if self.low >= 0.0 {
            Ok(self)
        } else if self.high <= 0.0 {
            Ok(self.neg())
        } else {
            Self::enclose(0.0, (-self.low).max(self.high))
        }
    }

    fn sign(self) -> Result<Self, NumericError> {
        let point_sign = |value: f64| if value == 0.0 { 0.0 } else { value.signum() };
        Self::enclose(point_sign(self.low), point_sign(self.high))
    }
}

impl Val {
    fn as_interval(self) -> Interval {
        match self {
            Val::Real(v) => v,
            Val::Int(v) => {
                let approx = v as f64;
                if approx as i128 == i128::from(v) {
                    Interval::exact(approx)
                } else {
                    Interval {
                        low: approx.next_down(),
                        high: approx.next_up(),
                    }
                }
            }
        }
    }

    fn as_int(self) -> Result<i64, NumericError> {
        match self {
            Val::Int(v) => Ok(v),
            Val::Real(_) => Err(NumericError::NonInteger),
        }
    }
}

fn join_results<Left, Right>(
    left: Result<Left, NumericError>,
    right: Result<Right, NumericError>,
) -> Result<(Left, Right), NumericError> {
    match (left, right) {
        (Ok(left_val), Ok(right_val)) => Ok((left_val, right_val)),
        (Err(left_err), Err(right_err)) => Err(left_err.max(right_err)),
        (Err(error), Ok(_)) | (Ok(_), Err(error)) => Err(error),
    }
}

/// Deterministic value in [-1, 1) for a symbol under a seed: FNV-1a over the [`SymbolRef`]
/// identity and seed, domain-separated per namespace, with a fixed-width element index
/// prefix (so `("x", 12)` cannot alias `("x1", 2)`).
fn symbol_value(sym: SymbolRef<'_>, seed: u64) -> f64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ seed.wrapping_mul(0x9e3779b97f4a7c15);
    let mut feed = |b: u8| {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    };
    match sym {
        SymbolRef::Param(name) => {
            feed(b'p');
            name.bytes().for_each(feed);
        }
        SymbolRef::Element { array, index } => {
            feed(b'e');
            index.to_le_bytes().into_iter().for_each(&mut feed);
            array.bytes().for_each(&mut feed);
        }
        SymbolRef::Machine(id) => {
            feed(b'm');
            id.0.to_le_bytes().into_iter().for_each(feed);
        }
    }
    // splitmix-style finalize for good low-bit behavior
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

#[cfg(test)]
fn eval_f64(arena: &ExprArena, id: ExprId, seed: u64) -> Result<f64, NumericError> {
    eval_interval(arena, id, seed).map(|interval| 0.5 * (interval.low + interval.high))
}

fn eval_interval(arena: &ExprArena, id: ExprId, seed: u64) -> Result<Interval, NumericError> {
    let mut memo: HashMap<ExprId, Val> = HashMap::new();
    eval_memo(arena, id, seed, &mut memo).map(Val::as_interval)
}

fn eval_memo(
    arena: &ExprArena,
    id: ExprId,
    seed: u64,
    memo: &mut HashMap<ExprId, Val>,
) -> Result<Val, NumericError> {
    if let Some(&v) = memo.get(&id) {
        return Ok(v);
    }
    let v = stacker::maybe_grow(64 * 1024, 8 * 1024 * 1024, || {
        eval_inner(arena, id, seed, memo)
    })?;
    memo.insert(id, v);
    Ok(v)
}

fn eval_inner(
    arena: &ExprArena,
    id: ExprId,
    seed: u64,
    memo: &mut HashMap<ExprId, Val>,
) -> Result<Val, NumericError> {
    let ev = |e: ExprId, memo: &mut HashMap<ExprId, Val>| {
        eval_memo(arena, e, seed, memo).map(Val::as_interval)
    };
    let int =
        |e: ExprId, memo: &mut HashMap<ExprId, Val>| eval_memo(arena, e, seed, memo)?.as_int();
    let binary_real =
        |left: ExprId,
         right: ExprId,
         memo: &mut HashMap<ExprId, Val>,
         op: fn(Interval, Interval) -> Result<Interval, NumericError>| {
            let (left_val, right_val) = join_results(ev(left, memo), ev(right, memo))?;
            op(left_val, right_val).map(Val::Real)
        };
    let binary_int =
        |left: ExprId, right: ExprId, memo: &mut HashMap<ExprId, Val>, op: fn(i64, i64) -> i64| {
            join_results(int(left, memo), int(right, memo))
                .map(|(left_int, right_int)| Val::Int(op(left_int, right_int)))
        };
    let compare = |left: ExprId,
                   right: ExprId,
                   on_equal: bool,
                   invert: bool,
                   decide: fn(Interval, Interval) -> Option<bool>,
                   memo: &mut HashMap<ExprId, Val>| {
        let (left_val, right_val) = join_results(ev(left, memo), ev(right, memo))?;
        let truth = decide(left_val, right_val)
            .or_else(|| structurally_equal(arena, left, arena, right).then_some(on_equal))
            .map(|flag| flag ^ invert);
        Ok::<Val, NumericError>(Val::Real(Interval::from_truth(truth)))
    };

    let v = match arena.node(id) {
        ExprNode::IntConst(v) => Val::Int(*v),
        ExprNode::RealConst(v) => {
            let interval = match v.repr() {
                RealRepr::NegInf => Interval::exact(f64::NEG_INFINITY),
                RealRepr::PosInf => Interval::exact(f64::INFINITY),
                RealRepr::Rational(_) => {
                    let approx = v.to_f64();
                    // GMP `mpq_get_d` truncates within 1 ULP when `v` is not an exact `f64`.
                    if Real::from_f64(approx).as_ref() == Ok(v) {
                        Interval::exact(approx)
                    } else {
                        Interval::widen(approx, approx, 1)?
                    }
                }
            };
            Val::Real(interval)
        }
        ExprNode::BoolConst(b) => Val::Real(Interval::from_truth(Some(*b))),
        ExprNode::ParamSymbol(_) | ExprNode::InputElement { .. } | ExprNode::Symbol(_) => {
            let sym = arena
                .node(id)
                .symbol_ref(arena)
                .expect("symbolic atom must have a symbol_ref");
            Val::Real(Interval::exact(symbol_value(sym, seed)))
        }

        ExprNode::Add(a, b) => binary_real(*a, *b, memo, Interval::add)?,
        ExprNode::Sub(a, b) => {
            let (left_val, right_val) = join_results(ev(*a, memo), ev(*b, memo))?;
            let mut diff = left_val.add(right_val.neg())?;
            if diff.contains_zero()
                && diff.low < diff.high
                && structurally_equal(arena, *a, arena, *b)
            {
                diff = Interval::exact(0.0);
            }
            Val::Real(diff)
        }
        ExprNode::Mul(a, b) => binary_real(*a, *b, memo, Interval::mul)?,
        ExprNode::Div(a, b) => binary_real(*a, *b, memo, Interval::div)?,
        ExprNode::Rem(left, right) => {
            let divisor_res = int(*right, memo).and_then(|divisor| {
                if divisor == 0 {
                    Err(NumericError::ZeroRemainderDivisor)
                } else {
                    Ok(divisor)
                }
            });
            let (dividend, divisor) = join_results(int(*left, memo), divisor_res)?;
            Val::Int(dividend.wrapping_rem(divisor))
        }
        ExprNode::Neg(a) => Val::Real(ev(*a, memo)?.neg()),

        ExprNode::Exp(a) => Val::Real(ev(*a, memo)?.exp()?),
        ExprNode::Log(a) => Val::Real(ev(*a, memo)?.log()?),
        ExprNode::Sqrt(a) => Val::Real(ev(*a, memo)?.sqrt()?),
        ExprNode::Erf(a) => Val::Real(ev(*a, memo)?.erf()?),
        ExprNode::Gelu(x) => Val::Real(ev(*x, memo)?.gelu()?),
        ExprNode::RoundEven(a) => Val::Real(ev(*a, memo)?.map(f64::round_ties_even)?),
        ExprNode::Trunc(a) => Val::Real(ev(*a, memo)?.map(f64::trunc)?),
        ExprNode::Floor(a) => Val::Real(ev(*a, memo)?.map(f64::floor)?),

        ExprNode::Max(a, b) => binary_real(*a, *b, memo, Interval::max)?,
        ExprNode::Min(a, b) => binary_real(*a, *b, memo, Interval::min)?,
        ExprNode::Abs(a) => Val::Real(ev(*a, memo)?.abs()?),
        ExprNode::Sign(a) => Val::Real(ev(*a, memo)?.sign()?),

        ExprNode::BitAnd(a, b) => binary_int(*a, *b, memo, |lhs, rhs| lhs & rhs)?,
        ExprNode::BitOr(a, b) => binary_int(*a, *b, memo, |lhs, rhs| lhs | rhs)?,
        ExprNode::BitXor(a, b) => binary_int(*a, *b, memo, |lhs, rhs| lhs ^ rhs)?,
        ExprNode::BitNot(a) => Val::Int(!int(*a, memo)?),
        ExprNode::Popc(a) => Val::Int(int(*a, memo)?.count_ones() as i64),
        ExprNode::Shl(a, b) => binary_int(*a, *b, memo, |lhs, rhs| lhs.wrapping_shl(rhs as u32))?,
        ExprNode::Shr(a, b) => binary_int(*a, *b, memo, |lhs, rhs| lhs.wrapping_shr(rhs as u32))?,
        ExprNode::LShr(a, b) => binary_int(*a, *b, memo, |lhs, rhs| {
            ((lhs as u64).wrapping_shr(rhs as u32)) as i64
        })?,

        ExprNode::Eq(a, b) => compare(*a, *b, true, false, Interval::eq_truth, memo)?,
        ExprNode::Ne(a, b) => compare(*a, *b, true, true, Interval::eq_truth, memo)?,
        ExprNode::Lt(a, b) => compare(*a, *b, false, false, Interval::lt_truth, memo)?,
        ExprNode::Ge(a, b) => compare(*a, *b, false, true, Interval::lt_truth, memo)?,
        ExprNode::Gt(a, b) => compare(*b, *a, false, false, Interval::lt_truth, memo)?,
        ExprNode::Le(a, b) => compare(*b, *a, false, true, Interval::lt_truth, memo)?,
        ExprNode::And(a, b) => binary_real(*a, *b, memo, |left_val, right_val| {
            Ok(Interval::from_truth(
                match (left_val.truth(), right_val.truth()) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                },
            ))
        })?,
        ExprNode::Or(a, b) => binary_real(*a, *b, memo, |left_val, right_val| {
            Ok(Interval::from_truth(
                match (left_val.truth(), right_val.truth()) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                },
            ))
        })?,
        ExprNode::Not(a) => Val::Real(Interval::from_truth(
            ev(*a, memo)?.truth().map(|flag| !flag),
        )),

        ExprNode::Select(c, t, f) => match ev(*c, memo)?.truth() {
            Some(true) => eval_memo(arena, *t, seed, memo)?,
            Some(false) => eval_memo(arena, *f, seed, memo)?,
            None => return Err(NumericError::Indeterminate),
        },

        ExprNode::ToFloat(a) => Val::Real(ev(*a, memo)?),

        ExprNode::SymbolicRead { array, index } => {
            // Same identity as the materialized `InputElement`: negative indices wrap
            // into u64 like `symbolic_read`'s eager resolution (no in-bounds collision).
            let i = int(*index, memo)? as u64;
            Val::Real(Interval::exact(symbol_value(
                SymbolRef::Element {
                    array: arena.string(*array),
                    index: i,
                },
                seed,
            )))
        }

        ExprNode::Discarded | ExprNode::Undefined => return Err(NumericError::Undefined),
    };
    Ok(v)
}

const DEFAULT_SEEDS: [u64; 4] = [1, 42, 0xdeadbeef, 0x5eed];

fn separated_at(
    left_arena: &ExprArena,
    left: ExprId,
    right_arena: &ExprArena,
    right: ExprId,
    seed: u64,
    rel_tol: f64,
) -> Result<bool, NumericError> {
    let (left_val, right_val) = join_results(
        eval_interval(left_arena, left, seed),
        eval_interval(right_arena, right, seed),
    )?;
    if left_val.low == left_val.high
        && right_val.low == right_val.high
        && left_val.low == right_val.low
    {
        return Ok(false);
    }
    if !left_val.is_finite() || !right_val.is_finite() {
        return Ok(true);
    }
    let gap = (left_val.low - right_val.high).max(right_val.low - left_val.high);
    let scale = left_val
        .low
        .abs()
        .max(left_val.high.abs())
        .max(right_val.low.abs())
        .max(right_val.high.abs())
        .max(1e-30);
    Ok(gap > 0.0 && gap.next_down() > (scale * rel_tol).next_up().next_up())
}

fn separating_seed(
    left_arena: &ExprArena,
    left: ExprId,
    right_arena: &ExprArena,
    right: ExprId,
) -> Result<Option<u64>, NumericError> {
    const REL_TOL: f64 = 1e-9;
    for &seed in &DEFAULT_SEEDS {
        match separated_at(left_arena, left, right_arena, right, seed, REL_TOL) {
            Ok(true) => return Ok(Some(seed)),
            Ok(false) | Err(NumericError::Indeterminate | NumericError::NonInteger) => {}
            Err(error @ (NumericError::Undefined | NumericError::ZeroRemainderDivisor)) => {
                return Err(error);
            }
        }
    }
    Ok(None)
}

pub(crate) fn verify_equivalent(
    left_arena: &ExprArena,
    left: ExprId,
    right_arena: &ExprArena,
    right: ExprId,
) -> Result<(), String> {
    match separating_seed(left_arena, left, right_arena, right) {
        Ok(None) => Ok(()),
        Ok(Some(seed)) => Err(format!("claimed EQUIV but values differ at seed {seed:#x}")),
        Err(error) => Err(format!("numeric oracle failed: {error}")),
    }
}

pub(crate) fn confirm_difference(
    left_arena: &ExprArena,
    left: ExprId,
    right_arena: &ExprArena,
    right: ExprId,
) -> Result<bool, String> {
    separating_seed(left_arena, left, right_arena, right)
        .map(|seed| seed.is_some())
        .map_err(|error| format!("numeric oracle failed: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deterministic_and_seed_sensitive() {
        let mut ar = ExprArena::new();
        let a = ar.param_symbol("a");
        let v1 = eval_f64(&ar, a, 1).unwrap();
        let v2 = eval_f64(&ar, a, 1).unwrap();
        let v3 = eval_f64(&ar, a, 2).unwrap();
        assert_eq!(v1, v2);
        assert_ne!(v1, v3);
        assert!((-1.0..1.0).contains(&v1));
    }

    /// Regression: machine `Symbol(N)` and a symbol *named* `"s{N}"` must get distinct
    /// values, else the oracle is blind to canon conflating them.
    #[test]
    fn named_and_machine_symbols_get_independent_values() {
        use revolta_expr::ExprNode;

        let mut ar = ExprArena::new();
        let machine = ar.symbol();
        let ExprNode::Symbol(sym) = *ar.node(machine) else {
            panic!("arena.symbol() must produce ExprNode::Symbol");
        };
        let named = ar.param_symbol(sym.to_string());
        for seed in 0..4 {
            assert_ne!(
                eval_f64(&ar, machine, seed).unwrap(),
                eval_f64(&ar, named, seed).unwrap(),
                "seed {}: Symbol({}) and NamedSymbol(\"{}\") must differ",
                seed,
                sym.0,
                sym
            );
        }
    }

    #[test]
    fn test_same_name_same_value_across_arenas() {
        let mut ar1 = ExprArena::new();
        let mut ar2 = ExprArena::new();
        let a1 = ar1.param_symbol("x[3]");
        let a2 = ar2.param_symbol("x[3]");
        assert_eq!(
            eval_f64(&ar1, a1, 7).unwrap(),
            eval_f64(&ar2, a2, 7).unwrap()
        );
    }

    #[test]
    fn test_verify_verdicts() {
        let mut ar = ExprArena::new();
        let (a, b) = (ar.param_symbol("a"), ar.param_symbol("b"));
        let ab = ar.add(a, b);
        let ba = ar.add(b, a);
        verify_equivalent(&ar, ab, &ar, ba).unwrap();
        assert!(confirm_difference(&ar, a, &ar, b).unwrap());
        assert!(verify_equivalent(&ar, a, &ar, b).is_err());
        assert!(!confirm_difference(&ar, ab, &ar, ba).unwrap());

        let (zero, one) = (ar.int(0), ar.int(1));
        let (first_root, second_root) = (ar.sqrt(a), ar.sqrt(a));
        assert_ne!(first_root, second_root);
        let (equal_roots, root_diff) = (
            ar.eq(first_root, second_root),
            ar.sub(first_root, second_root),
        );
        let (guarded_root, diff_sign) = (ar.select(equal_roots, one, zero), ar.sign(root_diff));
        assert!(confirm_difference(&ar, guarded_root, &ar, zero).unwrap());
        assert!(confirm_difference(&ar, diff_sign, &ar, one).unwrap());

        let (neg_inf, pos_inf) = (
            ar.float_from_f64(f64::NEG_INFINITY).unwrap(),
            ar.float_from_f64(f64::INFINITY).unwrap(),
        );
        let is_negative = ar.lt(a, zero);
        let masked_input = ar.select(is_negative, neg_inf, a);
        let (exp_masked, exp_a) = (ar.exp(masked_input), ar.exp(a));
        let expected_exp = ar.select(is_negative, zero, exp_a);
        verify_equivalent(&ar, exp_masked, &ar, expected_exp).unwrap();
        assert!(confirm_difference(&ar, neg_inf, &ar, pos_inf).unwrap());

        let (thousand, two_thousand) = (ar.int(1000), ar.int(2000));
        let (overflow_a, overflow_b) = (ar.exp(thousand), ar.exp(two_thousand));
        assert!(!confirm_difference(&ar, overflow_a, &ar, overflow_b).unwrap());
        let shifted_low = ar.sub(a, thousand);
        let underflow_exp = ar.exp(shifted_low);
        let underflow_sign = ar.sign(underflow_exp);
        assert!(!confirm_difference(&ar, underflow_sign, &ar, one).unwrap());

        let (high_u32, low_u32) = (ar.int(4_294_967_295), ar.int(4_294_967_294));
        assert!(!confirm_difference(&ar, high_u32, &ar, low_u32).unwrap());
    }

    #[test]
    fn test_softmax_agreement() {
        // The softmax normalization identity agrees numerically.
        let mut ar = ExprArena::new();
        let (a, b) = (ar.param_symbol("a"), ar.param_symbol("b"));
        let m = ar.max(a, b);
        let ea = ar.exp(a);
        let eb = ar.exp(b);
        let d1 = ar.add(ea, eb);
        let e1 = ar.div(ea, d1);
        let am = ar.sub(a, m);
        let bm = ar.sub(b, m);
        let eam = ar.exp(am);
        let ebm = ar.exp(bm);
        let d2 = ar.add(eam, ebm);
        let e2 = ar.div(eam, d2);
        verify_equivalent(&ar, e1, &ar, e2).unwrap();
    }

    #[test]
    fn integer_ops_on_reals_neither_confirm_diff_nor_refute_equiv() {
        let mut ar = ExprArena::new();
        let x = ar.param_symbol("x");
        let sign = ar.int(0x8000_0000);
        let flipped = ar.bit_xor(x, sign);
        let negated = ar.neg(x);
        assert_eq!(eval_f64(&ar, flipped, 1), Err(NumericError::NonInteger));
        assert!(!confirm_difference(&ar, flipped, &ar, negated).unwrap());
        verify_equivalent(&ar, flipped, &ar, flipped).unwrap();

        // A whole-number real constant is still a real, not an integer.
        let one_real = ar.float_from_f64(1.0).unwrap();
        let flipped_one = ar.bit_xor(one_real, sign);
        let neg_one = ar.float_from_f64(-1.0).unwrap();
        assert_eq!(eval_f64(&ar, flipped_one, 1), Err(NumericError::NonInteger));
        assert!(!confirm_difference(&ar, flipped_one, &ar, neg_one).unwrap());

        // Remainder rejects reals and zero divisors while preserving negative integer divisors.
        let (two, ten, neg_three, zero) = (ar.int(2), ar.int(10), ar.int(-3), ar.int(0));
        let (x_pos, x_neg) = (ar.gt(x, zero), ar.lt(x, zero));
        let unfolded_neg_three = ar.select(x_pos, neg_three, neg_three);
        let untyped_sum = ar.add(unfolded_neg_three, two);
        let (rem_real, rem_sum, rem_neg, rem_zero) = (
            ar.rem(x, two),
            ar.rem(untyped_sum, two),
            ar.rem(ten, unfolded_neg_three),
            ar.rem(x, zero),
        );
        assert!(matches!(ar.node(rem_neg), ExprNode::Rem(..)));
        assert_eq!(eval_f64(&ar, rem_real, 1), Err(NumericError::NonInteger));
        assert_eq!(eval_f64(&ar, rem_sum, 1), Err(NumericError::NonInteger));
        assert_eq!(eval_f64(&ar, rem_neg, 1), Ok(1.0));
        assert_eq!(
            eval_f64(&ar, rem_zero, 1),
            Err(NumericError::ZeroRemainderDivisor)
        );

        let root_x = ar.sqrt(x);
        let (left_err_sum, right_err_sum) = (ar.add(root_x, rem_zero), ar.add(rem_zero, root_x));
        assert!(confirm_difference(&ar, left_err_sum, &ar, zero).is_err());
        assert!(confirm_difference(&ar, right_err_sum, &ar, zero).is_err());

        // Seeds 1 and 42 draw negative `x` and hit `NonInteger` before `0xdeadbeef` separates.
        let (branch_zero, branch_two) = (
            ar.select(x_neg, flipped, zero),
            ar.select(x_neg, flipped, two),
        );
        assert_eq!(
            separating_seed(&ar, branch_zero, &ar, branch_two),
            Ok(Some(0xdeadbeef))
        );

        // Pure integer bitwise operations continue to evaluate normally.
        let (six, three) = (ar.int(6), ar.int(3));
        let unfolded_six = ar.select(x_pos, six, six);
        let masked = ar.bit_and(unfolded_six, three);
        assert!(matches!(ar.node(masked), ExprNode::BitAnd(..)));
        assert_eq!(eval_f64(&ar, masked, 1), Ok(2.0));
    }
}
