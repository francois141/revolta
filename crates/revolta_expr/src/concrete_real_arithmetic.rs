//! Exact representation, conversions, and constant-folding arithmetic for concrete real values.

use std::fmt;
use std::num::NonZeroI64;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NanError;

impl fmt::Display for NanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NaN is outside the analysis model (reals)")
    }
}

impl std::error::Error for NanError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegerRounding {
    NearestEven,
    TowardZero,
    Down,
    Up,
}

#[derive(
    Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct Real(Arc<RealRepr>);

/// Variant order matches the total extended-real order (`-inf < rationals < +inf`).
#[derive(
    Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum RealRepr {
    NegInf,
    Rational(rug::Rational),
    PosInf,
}

impl Real {
    pub fn repr(&self) -> &RealRepr {
        &self.0
    }

    pub fn from_rational(rational: rug::Rational) -> Real {
        Real(Arc::new(RealRepr::Rational(rational)))
    }

    pub fn from_f64(value: f64) -> Result<Real, NanError> {
        if value.is_nan() {
            return Err(NanError);
        }

        if value == f64::INFINITY {
            return Ok(Real::pos_inf());
        }
        if value == f64::NEG_INFINITY {
            return Ok(Real::neg_inf());
        }

        let rational =
            rug::Rational::from_f64(value).expect("every finite f64 is an exact rational");
        Ok(Real::from_rational(rational))
    }

    pub fn from_i64(value: i64) -> Real {
        Real::from_rational(rug::Rational::from(value))
    }

    pub fn from_ratio(numerator: i64, denominator: NonZeroI64) -> Real {
        Real::from_rational(rug::Rational::from((numerator, denominator.get())))
    }

    pub fn zero() -> Real {
        Real::from_i64(0)
    }

    pub fn one() -> Real {
        Real::from_i64(1)
    }

    pub fn to_f64(&self) -> f64 {
        match self.repr() {
            RealRepr::NegInf => f64::NEG_INFINITY,
            RealRepr::Rational(rational) => rational.to_f64(),
            RealRepr::PosInf => f64::INFINITY,
        }
    }

    pub(crate) fn pos_inf() -> Real {
        Real(Arc::new(RealRepr::PosInf))
    }

    pub(crate) fn is_zero(&self) -> bool {
        matches!(self.repr(), RealRepr::Rational(q) if q.cmp0() == std::cmp::Ordering::Equal)
    }

    pub(crate) fn is_one(&self) -> bool {
        matches!(self.repr(), RealRepr::Rational(q) if *q == 1)
    }

    pub(crate) fn is_neg_inf(&self) -> bool {
        matches!(self.repr(), RealRepr::NegInf)
    }

    pub(crate) fn is_pos_inf(&self) -> bool {
        matches!(self.repr(), RealRepr::PosInf)
    }

    pub(crate) fn is_infinite(&self) -> bool {
        matches!(self.repr(), RealRepr::NegInf | RealRepr::PosInf)
    }

    pub(crate) fn is_positive(&self) -> bool {
        self.sign() > 0
    }

    pub(crate) fn neg(&self) -> Real {
        match self.repr() {
            RealRepr::NegInf => Real::pos_inf(),
            RealRepr::Rational(rational) => Real::from_rational(rug::Rational::from(-rational)),
            RealRepr::PosInf => Real::neg_inf(),
        }
    }

    pub(crate) fn abs(&self) -> Real {
        match self.repr() {
            RealRepr::NegInf | RealRepr::PosInf => Real::pos_inf(),
            RealRepr::Rational(rational) => {
                Real::from_rational(rug::Rational::from(rational.abs_ref()))
            }
        }
    }

    pub(crate) fn try_add(&self, other: &Real) -> Option<Real> {
        use RealRepr::*;
        match (self.repr(), other.repr()) {
            (Rational(left), Rational(right)) => {
                Some(Real::from_rational(rug::Rational::from(left + right)))
            }
            (PosInf, NegInf) | (NegInf, PosInf) => None,
            (PosInf, _) | (_, PosInf) => Some(Real::pos_inf()),
            (NegInf, _) | (_, NegInf) => Some(Real::neg_inf()),
        }
    }

    pub(crate) fn sign(&self) -> i32 {
        match self.repr() {
            RealRepr::NegInf => -1,
            RealRepr::Rational(rational) => match rational.cmp0() {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            },
            RealRepr::PosInf => 1,
        }
    }

    pub(crate) fn round_to_integer(&self, mode: IntegerRounding) -> Real {
        let RealRepr::Rational(rational) = self.repr() else {
            return self.clone();
        };

        let rounded = match mode {
            IntegerRounding::Down => rational.clone().floor(),
            IntegerRounding::Up => rational.clone().ceil(),
            IntegerRounding::TowardZero => rational.clone().trunc(),
            IntegerRounding::NearestEven => {
                let floor = rational.clone().floor();
                let fraction = rug::Rational::from(rational - &floor);
                let half = rug::Rational::from((1, 2));

                // Break exact half-way ties toward the nearest even integer.
                let round_up = match fraction.cmp(&half) {
                    std::cmp::Ordering::Less => false,
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Equal => floor.numer().is_odd(),
                };
                if round_up { floor + 1u32 } else { floor }
            }
        };

        Real::from_rational(rounded)
    }

    pub(crate) fn clamp_integer(&self, min_value: i128, max_value: i128) -> Option<i128> {
        match self.repr() {
            RealRepr::NegInf => Some(min_value),
            RealRepr::PosInf => Some(max_value),
            RealRepr::Rational(rational) if *rational.denom() == 1 => {
                let integer = rational.numer();
                Some(if *integer < min_value {
                    min_value
                } else if *integer > max_value {
                    max_value
                } else {
                    integer.to_i128().expect("an integer within i128 bounds")
                })
            }
            RealRepr::Rational(_) => None,
        }
    }

    pub(crate) fn try_sub(&self, other: &Real) -> Option<Real> {
        use RealRepr::*;
        match (self.repr(), other.repr()) {
            (Rational(left), Rational(right)) => {
                Some(Real::from_rational(rug::Rational::from(left - right)))
            }
            (PosInf, PosInf) | (NegInf, NegInf) => None,
            (PosInf, _) | (_, NegInf) => Some(Real::pos_inf()),
            (NegInf, _) | (_, PosInf) => Some(Real::neg_inf()),
        }
    }

    pub(crate) fn try_mul(&self, other: &Real) -> Option<Real> {
        use RealRepr::*;
        match (self.repr(), other.repr()) {
            (Rational(left), Rational(right)) => {
                Some(Real::from_rational(rug::Rational::from(left * right)))
            }
            _ => {
                // Leave `0 * ±inf` unfolded; non-zero products with `±inf` follow sign rules.
                let product_sign = self.sign() * other.sign();
                match product_sign {
                    0 => None,
                    sign if sign > 0 => Some(Real::pos_inf()),
                    _ => Some(Real::neg_inf()),
                }
            }
        }
    }

    pub(crate) fn try_div(&self, other: &Real) -> Option<Real> {
        use RealRepr::*;
        match (self.repr(), other.repr()) {
            (Rational(left), Rational(right)) if right.cmp0() != std::cmp::Ordering::Equal => {
                Some(Real::from_rational(rug::Rational::from(left / right)))
            }
            _ => None,
        }
    }

    fn neg_inf() -> Real {
        Real(Arc::new(RealRepr::NegInf))
    }
}

/// Exact rational value of `std::f32::consts::LOG2_E` (`12102203 / 2^23`).
pub(crate) fn f32_log2_e_rational() -> rug::Rational {
    rug::Rational::from((12_102_203, 1 << 23))
}

/// Exact reciprocal of [`f32_log2_e_rational`], used as `ln 2` in folded base-2 lowering so
/// `exp2(x * f32(log2 e))` and `exp2(log2(x))` cancel without rounding drift.
pub(crate) fn f32_recip_log2_e_rational() -> rug::Rational {
    f32_log2_e_rational().recip()
}

/// Sign (`1.0` or `-1.0`) when `real` equals `±std::f32::consts::LOG2_E`.
pub(crate) fn f32_log2_e_sign(real: &Real) -> Option<f64> {
    let RealRepr::Rational(rational) = real.repr() else {
        return None;
    };
    let log2_e = f32_log2_e_rational();
    if *rational == log2_e {
        Some(1.0)
    } else if *rational == -log2_e {
        Some(-1.0)
    } else {
        None
    }
}

/// Whether `rational` equals `std::f32::consts::LN_2` (`1453635 / 2^21`) or the
/// `1 / f32(log2 e)` divisor emitted by folded `log2`.
pub(crate) fn is_folded_ln2_rational(rational: &rug::Rational) -> bool {
    *rational == rug::Rational::from((1_453_635, 1 << 21))
        || *rational == f32_recip_log2_e_rational()
}

impl fmt::Display for Real {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.repr() {
            RealRepr::NegInf => write!(f, "-inf"),
            RealRepr::PosInf => write!(f, "inf"),
            RealRepr::Rational(rational) => {
                // Print dyadic rationals that round-trip through `f64` in decimal; otherwise `p/q`.
                let approx = rational.to_f64();
                if approx.is_finite() && Real::from_f64(approx).as_ref() == Ok(self) {
                    write!(f, "{approx}")
                } else {
                    write!(f, "{rational}")
                }
            }
        }
    }
}
