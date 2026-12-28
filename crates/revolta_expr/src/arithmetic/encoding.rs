//! Exact decoding and encoding between integer bit patterns and real constants.

use std::fmt;

use crate::symbolic_full::{ExprArena, ExprId, Real, Width};

use super::exponent::frexp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatFormat {
    F16,
    Bf16,
    F32,
    F64,
    E4m3,
    E5m2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum F8Format {
    E4m3,
    E5m2,
}

impl From<F8Format> for FloatFormat {
    fn from(format: F8Format) -> FloatFormat {
        match format {
            F8Format::E4m3 => FloatFormat::E4m3,
            F8Format::E5m2 => FloatFormat::E5m2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HalfFormat {
    F16,
    Bf16,
}

impl From<HalfFormat> for FloatFormat {
    fn from(format: HalfFormat) -> FloatFormat {
        match format {
            HalfFormat::F16 => FloatFormat::F16,
            HalfFormat::Bf16 => FloatFormat::Bf16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NanBits {
    pub format: FloatFormat,
    pub bits: u64,
}

impl fmt::Display for NanBits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} bit pattern {:#x} encodes NaN, which Revolta's real-valued model \
             cannot represent",
            self.format, self.bits
        )
    }
}

impl std::error::Error for NanBits {}

impl FloatFormat {
    pub fn width(self) -> Width {
        match self {
            FloatFormat::F16 | FloatFormat::Bf16 => Width(16),
            FloatFormat::F32 => Width(32),
            FloatFormat::F64 => Width(64),
            FloatFormat::E4m3 | FloatFormat::E5m2 => Width(8),
        }
    }

    /// Decode the format's low bits into `f64`, or `None` for NaN.
    pub fn decode(self, bits: u64) -> Option<f64> {
        match self {
            FloatFormat::F32 => return non_nan(f64::from(f32::from_bits(bits as u32))),
            FloatFormat::F64 => return non_nan(f64::from_bits(bits)),
            _ => {}
        }

        let layout = self.layout();
        let sign = if bits & layout.sign_bit() != 0 {
            -1.0
        } else {
            1.0
        };
        let exponent = (bits >> layout.mantissa_bits) & layout.exponent_max();
        let mantissa = bits & layout.mantissa_mask();
        let magnitude = if exponent == layout.exponent_max() && layout.has_infinity {
            if mantissa != 0 {
                return None;
            }
            f64::INFINITY
        } else if exponent == layout.exponent_max() && mantissa == layout.mantissa_mask() {
            return None;
        } else if exponent == 0 {
            mantissa as f64 * 2f64.powi(1 - layout.bias() - layout.mantissa_bits as i32)
        } else {
            let fraction = mantissa as f64 / (layout.mantissa_mask() + 1) as f64;
            (1.0 + fraction) * 2f64.powi(exponent as i32 - layout.bias())
        };
        Some(sign * magnitude)
    }

    /// Encode `value` when representable without rounding.
    pub fn encode(self, value: &Real) -> Option<u64> {
        let layout = self.layout();
        let sign = if *value < Real::zero() {
            layout.sign_bit()
        } else {
            0
        };
        let magnitude = value.abs();
        // Magnitudes at most half the least subnormal round to zero in every rounding mode.
        if magnitude <= self.half_least_subnormal() {
            return Some(sign);
        }
        let magnitude_f64 = magnitude.to_f64();
        let unsigned_bits = match self {
            FloatFormat::F32 => u64::from((magnitude_f64 as f32).to_bits()),
            FloatFormat::F64 => magnitude_f64.to_bits(),
            _ => encode_layout(magnitude_f64, layout)?,
        };
        let encoded_bits = sign | unsigned_bits;
        let round_tripped = Real::from_f64(self.decode(encoded_bits)?).ok()?;
        (round_tripped == *value).then_some(encoded_bits)
    }

    fn layout(self) -> Layout {
        let (exponent_bits, mantissa_bits, has_infinity) = match self {
            FloatFormat::F16 => (5, 10, true),
            FloatFormat::Bf16 => (8, 7, true),
            FloatFormat::F32 => (8, 23, true),
            FloatFormat::F64 => (11, 52, true),
            FloatFormat::E4m3 => (4, 3, false),
            FloatFormat::E5m2 => (5, 2, true),
        };
        Layout {
            exponent_bits,
            mantissa_bits,
            has_infinity,
        }
    }

    fn half_least_subnormal(self) -> Real {
        let layout = self.layout();
        let shift = layout.bias() as u32 + layout.mantissa_bits;
        let denominator = rug::Integer::from(1) << shift;
        Real::from_rational(rug::Rational::from((rug::Integer::from(1), denominator)))
    }
}

pub fn constant(arena: &mut ExprArena, format: FloatFormat, bits: u64) -> Option<ExprId> {
    let value = format.decode(bits)?;
    Some(
        arena
            .float_from_f64(value)
            .expect("decoded float is not NaN"),
    )
}

/// Decode concrete integer bit patterns at `format`, leaving other operands unchanged.
pub fn read(
    arena: &mut ExprArena,
    format: FloatFormat,
    operand: ExprId,
) -> Result<ExprId, NanBits> {
    let Some(raw_bits) = arena.as_int_const(operand) else {
        return Ok(operand);
    };
    let bits = raw_bits as u64;
    constant(arena, format, bits).ok_or(NanBits { format, bits })
}

/// Unpack `(low_lane, high_lane)` from `bits`, returning `None` for NaN or 64-bit lanes.
pub fn decode_pair(bits: u64, lane: FloatFormat) -> Option<(f64, f64)> {
    let lane_width = u32::from(lane.width().0);
    if lane_width >= 64 {
        return None;
    }
    let lane_mask = (1u64 << lane_width) - 1;
    Some((
        lane.decode(bits & lane_mask)?,
        lane.decode((bits >> lane_width) & lane_mask)?,
    ))
}

#[derive(Clone, Copy)]
struct Layout {
    exponent_bits: u32,
    mantissa_bits: u32,
    /// `false` for `E4m3`, whose top exponent code reserves only the all-ones mantissa for NaN.
    has_infinity: bool,
}

impl Layout {
    fn bias(self) -> i32 {
        (1 << (self.exponent_bits - 1)) - 1
    }

    fn exponent_max(self) -> u64 {
        (1 << self.exponent_bits) - 1
    }

    fn mantissa_mask(self) -> u64 {
        (1 << self.mantissa_bits) - 1
    }

    fn sign_bit(self) -> u64 {
        1 << (self.exponent_bits + self.mantissa_bits)
    }
}

fn non_nan(value: f64) -> Option<f64> {
    (!value.is_nan()).then_some(value)
}

fn encode_layout(magnitude: f64, layout: Layout) -> Option<u64> {
    if magnitude.is_infinite() {
        return layout
            .has_infinity
            .then(|| layout.exponent_max() << layout.mantissa_bits);
    }
    let (fraction, exponent) = frexp(magnitude);
    let biased = exponent - 1 + layout.bias();
    let unit = (layout.mantissa_mask() + 1) as f64;
    let (biased_exponent, mantissa) = if biased >= 1 {
        (biased as u64, (fraction * 2.0 - 1.0) * unit)
    } else {
        let shift = layout.bias() - 1 + layout.mantissa_bits as i32;
        (0, magnitude * 2f64.powi(shift))
    };
    if mantissa.fract() != 0.0 || mantissa >= unit {
        return None;
    }
    Some((biased_exponent << layout.mantissa_bits) | mantissa as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test narrow-format bit layouts (`F16`, `Bf16`, `E4m3` without infinity, `E5m2` matching
    // `F16`'s upper byte) and verify `encode` inverts `decode` while rejecting inexact values.
    #[test]
    fn narrow_formats_decode_and_round_trip_through_encode() {
        assert_eq!(FloatFormat::F16.decode(0x7BFF), Some(65504.0));
        assert_eq!(FloatFormat::F16.decode(0x0001), Some(2f64.powi(-24)));
        assert_eq!(FloatFormat::E4m3.decode(0x7e), Some(448.0));
        assert_eq!(FloatFormat::E4m3.decode(0x7f), None);
        for byte in 0..=u8::MAX {
            assert_eq!(
                FloatFormat::E5m2.decode(u64::from(byte)),
                FloatFormat::F16.decode(u64::from(byte) << 8),
            );
        }

        for format in [
            FloatFormat::F16,
            FloatFormat::Bf16,
            FloatFormat::E4m3,
            FloatFormat::E5m2,
        ] {
            for bits in 0..(1u64 << u32::from(format.width().0)) {
                let Some(value) = format.decode(bits) else {
                    continue;
                };
                let real = Real::from_f64(value).unwrap();
                let expected = if value == 0.0 { 0 } else { bits };
                assert_eq!(format.encode(&real), Some(expected));
            }
        }

        let encode_f64 =
            |format: FloatFormat, value: f64| format.encode(&Real::from_f64(value).unwrap());
        assert_eq!(encode_f64(FloatFormat::F32, 0.1), None);
        assert_eq!(encode_f64(FloatFormat::E4m3, -2f64.powi(-10)), Some(0x80));
        assert_eq!(encode_f64(FloatFormat::E4m3, f64::INFINITY), None);
    }
}
