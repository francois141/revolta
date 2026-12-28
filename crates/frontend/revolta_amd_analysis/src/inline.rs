use revolta_expr::arithmetic::encoding::HalfFormat;

pub(crate) fn is_inline_integer(value: i64) -> bool {
    (-16..=64).contains(&value)
}

pub(crate) fn is_inline_float(value: f64) -> bool {
    FLOATS.iter().any(|constant| constant.decimal == value)
}

pub(crate) fn float_values() -> [f64; FLOATS.len()] {
    FLOATS.map(|constant| constant.decimal)
}

#[derive(Clone, Copy)]
pub(crate) enum InlineFormat {
    F32,
    Packed(HalfFormat),
}

impl InlineFormat {
    pub(crate) fn is_inline_word(self, bits: u32) -> bool {
        let integer = i64::from(bits as i32);
        is_inline_integer(integer) || FLOATS.iter().any(|constant| constant.bits(self) == bits)
    }

    pub(crate) fn encode_float(self, f32_bits: u32) -> Option<u32> {
        let constant = FLOATS
            .iter()
            .find(|constant| constant.f32_bits() == f32_bits)?;
        Some(constant.bits(self))
    }
}

struct InlineFloat {
    decimal: f64,
    f16_bits: u16,
    bf16_bits: u16,
}

impl InlineFloat {
    const fn new(decimal: f64, f16_bits: u16, bf16_bits: u16) -> Self {
        Self {
            decimal,
            f16_bits,
            bf16_bits,
        }
    }

    const fn f32_bits(&self) -> u32 {
        (self.decimal as f32).to_bits()
    }

    fn bits(&self, format: InlineFormat) -> u32 {
        match format {
            InlineFormat::F32 => self.f32_bits(),
            InlineFormat::Packed(HalfFormat::F16) => u32::from(self.f16_bits),
            InlineFormat::Packed(HalfFormat::Bf16) => u32::from(self.bf16_bits),
        }
    }
}

// CDNA4's BF16 encoding of 1/(2π) differs from rounding the FP32 value to nearest.
const INV_TWO_PI: InlineFloat = InlineFloat::new(0.15915494, 0x3118, 0x3e22);
pub(crate) const INV_TWO_PI_F32: u32 = INV_TWO_PI.f32_bits();

const FLOATS: [InlineFloat; 9] = [
    InlineFloat::new(0.5, 0x3800, 0x3f00),
    InlineFloat::new(-0.5, 0xb800, 0xbf00),
    InlineFloat::new(1.0, 0x3c00, 0x3f80),
    InlineFloat::new(-1.0, 0xbc00, 0xbf80),
    InlineFloat::new(2.0, 0x4000, 0x4000),
    InlineFloat::new(-2.0, 0xc000, 0xc000),
    InlineFloat::new(4.0, 0x4400, 0x4080),
    InlineFloat::new(-4.0, 0xc400, 0xc080),
    INV_TWO_PI,
];
