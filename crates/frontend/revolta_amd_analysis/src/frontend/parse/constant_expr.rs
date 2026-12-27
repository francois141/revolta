const MAX_DEPTH: usize = 64;
const LOWEST_PRECEDENCE: u8 = 1;

pub(super) fn evaluate(text: &str) -> Option<i64> {
    let mut parser = Parser { rest: text };
    let value = parser.expression(LOWEST_PRECEDENCE, 0)?;

    parser.rest.trim().is_empty().then_some(value)
}

struct Parser<'a> {
    rest: &'a str,
}

impl<'a> Parser<'a> {
    fn expression(&mut self, min_precedence: u8, depth: usize) -> Option<i64> {
        let mut left = self.operand(depth)?;

        while let Some((op, precedence)) = self.take_operator(min_precedence) {
            // Equal precedence stays in this loop, so 8 - 3 - 1 means (8 - 3) - 1.
            let right = self.expression(precedence + 1, depth + 1)?;
            left = apply_binary(op, left, right)?;
        }

        Some(left)
    }

    fn operand(&mut self, depth: usize) -> Option<i64> {
        if depth >= MAX_DEPTH {
            return None;
        }

        self.rest = self.rest.trim_start();
        let first = self.rest.chars().next()?;

        if first.is_ascii_digit() {
            return self.literal();
        }

        self.rest = &self.rest[first.len_utf8()..];
        match first {
            '(' => {
                let value = self.expression(LOWEST_PRECEDENCE, depth + 1)?;
                self.rest = self.rest.trim_start().strip_prefix(')')?;
                Some(value)
            }
            '+' => self.operand(depth + 1),
            '-' => self.operand(depth + 1)?.checked_neg(),
            '!' => Some(i64::from(self.operand(depth + 1)? == 0)),
            '~' => Some(!self.operand(depth + 1)?),
            _ => None,
        }
    }

    fn literal(&mut self) -> Option<i64> {
        let len = self
            .rest
            .bytes()
            .take_while(u8::is_ascii_alphanumeric)
            .count();
        let (token, rest) = self.rest.split_at(len);

        self.rest = rest;

        let (radix, digits) = match token.as_bytes() {
            [b'0', b'x' | b'X', ..] => (16, &token[2..]),
            [b'0', b'b' | b'B', ..] => (2, &token[2..]),
            [b'0', ..] => (8, token),
            _ => (10, token),
        };

        let bits = u64::from_str_radix(digits, radix).ok()?;
        Some(bits as i64)
    }

    fn take_operator(&mut self, min_precedence: u8) -> Option<(&'a str, u8)> {
        let text = self.rest.trim_start();

        for width in [2, 1] {
            let Some((op, rest)) = text.split_at_checked(width) else {
                continue;
            };

            let precedence = match op {
                "||" => 1,
                "&&" => 2,
                "==" | "!=" | "<>" | "<" | "<=" | ">" | ">=" => 3,
                "+" | "-" => 4,
                "&" | "|" | "^" | "!" => 5,
                "*" | "/" | "%" | "<<" | ">>" => 6,
                _ => continue,
            };

            if precedence < min_precedence {
                return None;
            }

            self.rest = rest;
            return Some((op, precedence));
        }

        None
    }
}

fn apply_binary(op: &str, left: i64, right: i64) -> Option<i64> {
    match op {
        "+" => left.checked_add(right),
        "-" => left.checked_sub(right),
        "*" => left.checked_mul(right),
        "/" => left.checked_div(right),
        "%" => left.checked_rem(right),

        "<<" => left.checked_shl(right.try_into().ok()?),
        ">>" => {
            let shift = u32::try_from(right).ok()?;
            let bits = (left as u64).checked_shr(shift)?;
            Some(bits as i64)
        }
        "&" => Some(left & right),
        "|" => Some(left | right),
        "^" => Some(left ^ right),
        "!" => Some(left | !right),

        "==" => Some(comparison_mask(left == right)),
        "!=" | "<>" => Some(comparison_mask(left != right)),
        "<" => Some(comparison_mask(left < right)),
        "<=" => Some(comparison_mask(left <= right)),
        ">" => Some(comparison_mask(left > right)),
        ">=" => Some(comparison_mask(left >= right)),

        "&&" => Some(i64::from(left != 0 && right != 0)),
        "||" => Some(i64::from(left != 0 || right != 0)),
        _ => None,
    }
}

fn comparison_mask(condition: bool) -> i64 {
    if condition { -1 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(cases: &[(&str, i64)]) {
        for &(text, expected) in cases {
            assert_eq!(evaluate(text), Some(expected), "{text}");
        }
    }

    #[test]
    fn reads_decimal_octal_binary_and_hexadecimal_literals() {
        check(&[
            ("0", 0),
            ("10", 10),
            ("010", 8),
            ("0B11", 3),
            ("0x10", 16),
            (" 0x10 + 0B11 + 010 + 1 ", 28),
        ]);
    }

    #[test]
    fn evaluates_signed_arithmetic() {
        check(&[
            ("4+2*3", 10),
            ("(4+2)*3", 18),
            ("8 - 3 - 1", 4),
            ("17 / 4 / 2", 2),
            ("-17 / 4", -4),
            ("-17 % 4", -1),
            ("+2 * -(3 - 5)", 4),
            ("0x100000000 - 0xffffffff", 1),
        ]);
    }

    #[test]
    fn follows_llvm_assembler_precedence_and_logical_right_shift() {
        check(&[
            ("1 + 2 << 3 != 17", 0),
            ("1 | 2 || 0", 1),
            ("1 + 2 << 3", 17),
            ("8 >> 1 * 2", 8),
            ("3 + 2 & 1", 3),
            ("1 | 2 & 2", 2),
            ("7 ^ 3 & 1", 0),
            ("(1 ! 2) & 7", 5),
            ("~1 & 7", 6),
            ("-1 >> 63", 1),
            ("0x8000000000000000 >> 60", 8),
        ]);
    }

    #[test]
    fn distinguishes_comparison_masks_from_logical_values() {
        check(&[
            ("2 + 3 == 5", -1),
            ("(1 != 2) & 7", 7),
            ("2 <> 2", 0),
            ("-2 < 0", -1),
            ("1 <= 1", -1),
            ("3 > 4", 0),
            ("4 >= 5", 0),
            ("!0", 1),
            ("!!4", 1),
            ("3 && 4", 1),
            ("1 || 0 && 0", 1),
        ]);
    }

    #[test]
    fn rejects_incomplete_expressions_and_invalid_arithmetic() {
        for text in [
            "",
            " ",
            "()",
            "(1",
            "1)",
            "1 2",
            "2(3)",
            "0x",
            "0b2",
            "08",
            "1.5",
            "4 +",
            "2 ** 3",
            "1 ~ 2",
            "v2 + 1",
            "1 / 0",
            "1 % 0",
            "1 << -1",
            "1 >> 64",
            "0x10000000000000000",
            "0x7fffffffffffffff + 1",
            "0x8000000000000000 / -1",
        ] {
            assert_eq!(evaluate(text), None, "{text}");
        }
    }

    #[test]
    fn limits_recursion_without_limiting_a_flat_sum() {
        let nested = format!("{}1{}", "(".repeat(4096), ")".repeat(4096));
        assert_eq!(evaluate(&nested), None);
        assert_eq!(evaluate(&format!("{}1", "-".repeat(4096))), None);

        let sum = format!("{}1", "1+".repeat(4095));
        assert_eq!(evaluate(&sum), Some(4096));
    }
}
