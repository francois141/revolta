//! Parse Clang AMD kernels into opcodes, typed operands, and launch settings.
//! Lowering validates opcodes and instruction-specific operand constraints.

mod constant_expr;
mod macros;

use std::collections::BTreeMap;

use super::ast::{
    CachePolicy, Counter, DppSelect, Instruction, Kernel, MaskHalf, Operand, RegFile, SdwaSel,
    SwizzlePattern, WordByte,
};
use crate::inline::{self, is_inline_float};

/// A statement's first word and the rest.
fn word(line: &str) -> (&str, &str) {
    line.split_once(char::is_whitespace)
        .map_or((line, ""), |(head, tail)| (head, tail.trim()))
}

/// Parse an unsigned decimal or hexadecimal integer.
fn integer(text: &str) -> Option<u64> {
    match text.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

/// Parse a signed decimal or hexadecimal integer.
fn signed_integer(text: &str) -> Option<i64> {
    match text.strip_prefix('-') {
        Some(magnitude) => i64::try_from(integer(magnitude)?).ok()?.checked_neg(),
        None => i64::try_from(integer(text)?).ok(),
    }
}

/// Parse a register, register range, integer, inline float, wait counter, memory offset,
/// modifier, or branch target.
fn operand(text: &str) -> Option<Operand> {
    if let Some(value) = signed_integer(text) {
        return Some(Operand::Imm(value));
    }
    match text {
        "vcc" => return Some(Operand::Vcc),
        "exec" => return Some(Operand::Exec),
        "vcc_lo" => return Some(Operand::VccHalf(MaskHalf::Low)),
        "vcc_hi" => return Some(Operand::VccHalf(MaskHalf::High)),
        "exec_lo" => return Some(Operand::ExecHalf(MaskHalf::Low)),
        "exec_hi" => return Some(Operand::ExecHalf(MaskHalf::High)),
        "clamp" => return Some(Operand::Clamp),
        "m0" => return Some(Operand::M0),
        "offen" => return Some(Operand::Offen),
        "off" => return Some(Operand::Off),
        "src_shared_base" => return Some(Operand::SharedBase),
        "lds" => return Some(Operand::Lds),
        // On gfx950 LLVM assembles both spellings with the DPP bound bit set.
        "bound_ctrl:0" | "bound_ctrl:1" => return Some(Operand::BoundCtrl),
        "dst_sel:WORD_0" => return Some(Operand::SdwaDstWord0),
        "dst_sel:WORD_1" => return Some(Operand::SdwaDstWord1),
        "dst_unused:UNUSED_PRESERVE" => return Some(Operand::SdwaDstUnusedPreserve),
        "dst_sel:DWORD" => return Some(Operand::SdwaDstDword),
        "dst_unused:UNUSED_PAD" => return Some(Operand::SdwaDstUnusedPad),
        "dst_unused:UNUSED_SEXT" => return Some(Operand::SdwaDstUnusedSext),
        "sc0" => return Some(Operand::CachePolicy(CachePolicy::Sc0)),
        "sc1" => return Some(Operand::CachePolicy(CachePolicy::Sc1)),
        "nt" => return Some(Operand::CachePolicy(CachePolicy::Nt)),
        _ => {}
    }
    if let Some(byte) = text.strip_prefix("dst_sel:").and_then(sdwa_byte) {
        return Some(Operand::SdwaDstByte(byte));
    }
    for (prefix, make_operand) in [
        ("src0_sel:", Operand::Src0Sel as fn(SdwaSel) -> Operand),
        ("src1_sel:", Operand::Src1Sel),
    ] {
        if let Some(sel) = text.strip_prefix(prefix) {
            let sel = match sel {
                "DWORD" => SdwaSel::Dword,
                "WORD_0" => SdwaSel::Word0,
                "WORD_1" => SdwaSel::Word1,
                _ => SdwaSel::Byte(sdwa_byte(sel)?),
            };
            return Some(make_operand(sel));
        }
    }
    if text.starts_with(".L") {
        return Some(Operand::Label(text.into()));
    }
    if let Some(pattern) = text
        .strip_prefix("offset:swizzle(")
        .and_then(|rest| rest.strip_suffix(')'))
        .and_then(swizzle_pattern)
    {
        return Some(Operand::Swizzle(pattern));
    }
    if let Some(operand) = dpp_operand(text) {
        return Some(operand);
    }
    if let Some(offset) = text.strip_prefix("offset0:") {
        return integer(offset).map(Operand::Offset0);
    }
    if let Some(offset) = text.strip_prefix("offset1:") {
        return integer(offset).map(Operand::Offset1);
    }
    if let Some(table) = text.strip_prefix("bitop3:") {
        return integer(table)
            .and_then(|table| u8::try_from(table).ok())
            .map(Operand::BitOp3);
    }
    for (prefix, make_operand) in [
        ("op_sel:[", Operand::OpSel as fn(Vec<bool>) -> Operand),
        ("op_sel_hi:[", Operand::OpSelHi),
        ("neg_lo:[", Operand::NegLo),
        ("neg_hi:[", Operand::NegHi),
    ] {
        if let Some(bits) = text.strip_prefix(prefix).and_then(|s| s.strip_suffix(']')) {
            let bits = bits
                .split(',')
                .map(|s| match s.trim() {
                    "0" => Some(false),
                    "1" => Some(true),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            return (2..=3).contains(&bits.len()).then(|| make_operand(bits));
        }
    }
    if let Some(source @ (Operand::Reg { .. } | Operand::Abs(_))) =
        text.strip_prefix('-').and_then(operand)
    {
        return Some(Operand::Neg(Box::new(source)));
    }
    if let Some(source @ Operand::Reg { .. }) = text
        .strip_prefix("sext(")
        .and_then(|s| s.strip_suffix(')'))
        .and_then(operand)
    {
        return Some(Operand::Sext(Box::new(source)));
    }
    if let Some(source @ Operand::Reg { .. }) = text
        .strip_prefix('|')
        .and_then(|s| s.strip_suffix('|'))
        .and_then(operand)
    {
        return Some(Operand::Abs(Box::new(source)));
    }
    if text.contains('.') {
        let value = text.parse::<f64>().ok()?;
        return is_inline_float(value).then_some(Operand::InlineFloat((value as f32).to_bits()));
    }
    if let Some(offset) = text.strip_prefix("offset:") {
        return signed_integer(offset).map(Operand::Offset);
    }
    if let Some(fields) = text
        .strip_prefix("hwreg(HW_REG_MODE,")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        let (offset, size) = fields.split_once(',')?;
        let offset = u8::try_from(integer(offset.trim())?).ok()?;
        let size = u8::try_from(integer(size.trim())?).ok()?;
        return Some(Operand::ModeField { offset, size });
    }
    if let Some((name, rest)) = text.strip_suffix(')').and_then(|s| s.split_once('(')) {
        let counter = match name {
            "vmcnt" => Counter::Vm,
            "expcnt" => Counter::Exp,
            "lgkmcnt" => Counter::Lgkm,
            _ => return None,
        };
        let value = integer(rest)?;
        return Some(Operand::Wait { counter, value });
    }

    let file = match text.chars().next()? {
        's' => RegFile::Scalar,
        'v' => RegFile::Vector,
        'a' => RegFile::Accumulator,
        _ => return None,
    };
    let rest = &text[1..];
    let (first, last): (u32, u32) = match rest.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        Some(range) => match range.split_once(':') {
            Some((first, last)) => (register_index(first)?, register_index(last)?),
            None => {
                let index = register_index(range)?;
                (index, index)
            }
        },
        None => {
            let index = rest.parse().ok()?;
            (index, index)
        }
    };
    (first <= last).then_some(Operand::Reg { file, first, last })
}

fn register_index(text: &str) -> Option<u32> {
    constant_expr::evaluate(text)?.try_into().ok()
}

/// A `ds_swizzle_b32` offset in the symbolic forms LLVM prints: `SWAP,n`, `REVERSE,n`,
/// `BROADCAST,size,lane`, `QUAD_PERM,a,b,c,d`, or `BITMASK_PERM,"..."`, whose five characters
/// force a lane bit to 0 or 1, or preserve (`p`) or invert (`i`) it, from bit 4 down.
fn swizzle_pattern(text: &str) -> Option<SwizzlePattern> {
    let (mode, args) = text.split_once(',')?;
    let numbers = args
        .split(',')
        .map(|n| n.parse::<u8>().ok())
        .collect::<Option<Vec<_>>>();
    let bit_mask = |and, or, xor| Some(SwizzlePattern::BitMask { and, or, xor });
    let group = |size: u8| size.is_power_of_two() && (2..=32).contains(&size);
    match (mode, numbers.as_deref()) {
        ("SWAP", Some(&[n])) if n.is_power_of_two() && n <= 16 => bit_mask(31, 0, n),
        ("REVERSE", Some(&[size])) if group(size) => bit_mask(31, 0, size - 1),
        ("BROADCAST", Some(&[size, lane])) if group(size) && lane < size => {
            bit_mask(32 - size, lane, 0)
        }
        ("QUAD_PERM", Some(&[a, b, c, d])) if [a, b, c, d].iter().all(|&lane| lane < 4) => {
            Some(SwizzlePattern::QuadPerm([a, b, c, d]))
        }
        ("BITMASK_PERM", None) => {
            let bits: [u8; 5] = args
                .strip_prefix('"')?
                .strip_suffix('"')?
                .as_bytes()
                .try_into()
                .ok()?;
            let (mut and, mut or, mut xor) = (0, 0, 0);
            for (position, bit) in bits.into_iter().enumerate() {
                let mask = 1 << (4 - position);
                match bit {
                    b'0' => {}
                    b'1' => or |= mask,
                    b'p' => and |= mask,
                    b'i' => {
                        and |= mask;
                        xor |= mask;
                    }
                    _ => return None,
                }
            }
            bit_mask(and, or, xor)
        }
        _ => None,
    }
}

/// An SDWA selector's `BYTE_0` to `BYTE_3`.
fn sdwa_byte(text: &str) -> Option<WordByte> {
    match text {
        "BYTE_0" => Some(WordByte::B0),
        "BYTE_1" => Some(WordByte::B1),
        "BYTE_2" => Some(WordByte::B2),
        "BYTE_3" => Some(WordByte::B3),
        _ => None,
    }
}

fn dpp_operand(text: &str) -> Option<Operand> {
    let select = match text {
        "wave_shl:1" => DppSelect::WaveShl1,
        "wave_rol:1" => DppSelect::WaveRol1,
        "wave_shr:1" => DppSelect::WaveShr1,
        "wave_ror:1" => DppSelect::WaveRor1,
        "row_mirror" => DppSelect::RowMirror,
        "row_half_mirror" => DppSelect::RowHalfMirror,
        "row_bcast:15" => DppSelect::RowBcast15,
        "row_bcast:31" => DppSelect::RowBcast31,
        _ => {
            let (name, value) = text.split_once(':')?;
            if name == "quad_perm" {
                let lanes = value.strip_prefix('[')?.strip_suffix(']')?;
                let lanes = lanes
                    .split(',')
                    .map(|lane| lane.trim().parse::<u8>().ok().filter(|&lane| lane < 4))
                    .collect::<Option<Vec<_>>>()?;
                DppSelect::QuadPerm(lanes.try_into().ok()?)
            } else {
                let value = u8::try_from(integer(value)?).ok()?;
                match name {
                    "row_mask" if value < 16 => return Some(Operand::RowMask(value)),
                    "bank_mask" if value < 16 => return Some(Operand::BankMask(value)),
                    "row_shl" if (1..16).contains(&value) => DppSelect::RowShl(value),
                    "row_shr" if (1..16).contains(&value) => DppSelect::RowShr(value),
                    "row_ror" if (1..16).contains(&value) => DppSelect::RowRor(value),
                    "row_newbcast" if value < 16 => DppSelect::RowNewBcast(value),
                    _ => return None,
                }
            }
        }
    };
    Some(Operand::DppSelect(select))
}

/// The GNU numeric local labels of inline asm: `N:` may be defined repeatedly, and `Nf` and
/// `Nb` name the next and the previous definition of `N`. Each definition gets its own name.
#[derive(Default)]
struct LocalLabels {
    defined: BTreeMap<u64, usize>,
}

impl LocalLabels {
    fn name(n: u64, occurrence: usize) -> String {
        format!(".Llocal{n}_{occurrence}")
    }

    fn define(&mut self, n: u64) -> String {
        let occurrence = self.defined.entry(n).or_insert(0);
        *occurrence += 1;
        Self::name(n, *occurrence - 1)
    }

    /// `None` when `piece` is not a local label reference.
    fn reference(&self, piece: &str) -> Option<Result<String, String>> {
        let (digits, direction) = piece.split_at_checked(piece.len().checked_sub(1)?)?;
        let n: u64 = digits.parse().ok()?;
        let defined = self.defined.get(&n).copied().unwrap_or(0);
        match direction {
            "f" => Some(Ok(Self::name(n, defined))),
            "b" => Some(match defined.checked_sub(1) {
                Some(previous) => Ok(Self::name(n, previous)),
                None => Err(format!("local label {piece:?} has no earlier definition")),
            }),
            _ => None,
        }
    }
}

fn unsupported_operand(piece: &str, line: &str) -> String {
    if piece.contains('.') && piece.parse::<f64>().is_ok() {
        format!(
            "float operand {piece:?} in {line:?} is not one of the inline constants {:?}",
            inline::float_values()
        )
    } else {
        format!("unsupported operand {piece:?} in {line:?}")
    }
}

fn code_lines(source: &str) -> impl Iterator<Item = &str> {
    // Clang uses `;` for assembly comments.
    source
        .lines()
        .map(|line| line.split_once(';').map_or(line, |(code, _)| code).trim())
        .filter(|line| !line.is_empty())
}

pub fn kernel_names(source: &str) -> Vec<String> {
    code_lines(source)
        .filter_map(|line| match word(line) {
            (".amdhsa_kernel", name) if !name.is_empty() => Some(name.to_string()),
            _ => None,
        })
        .collect()
}

pub fn parse_kernel(source: &str, name: &str) -> Result<Kernel, String> {
    let lines: Vec<&str> = code_lines(source).collect();

    // Read the GPU target declared for this assembly file.
    let target = lines
        .iter()
        .find_map(|line| match word(line) {
            (".amdgcn_target", rest) => Some(rest),
            _ => None,
        })
        .ok_or("missing .amdgcn_target")?;
    let target = target
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .filter(|value| !value.contains('"'))
        .ok_or("expected one quoted string after .amdgcn_target")?
        .to_string();

    // The instruction body ends at a section switch or function-end label.
    let entry = lines
        .iter()
        .position(|line| line.strip_suffix(':') == Some(name))
        .ok_or_else(|| format!("kernel {name:?} not found"))?;

    let mut instructions = Vec::new();
    let mut spans = Vec::new();
    let mut labels = BTreeMap::new();
    let mut local_labels = LocalLabels::default();
    let body = &lines[entry + 1..];
    let end = body
        .iter()
        .position(|line| {
            let opcode = word(line).0;
            opcode == ".section" || opcode.starts_with(".Lfunc_end")
        })
        .unwrap_or(body.len());
    for (site, expanded) in macros::expand(&body[..end])? {
        let line = expanded.as_str();
        let (opcode, rest) = word(line);
        // Alignment padding is `s_nop`s, which execute nothing; debug-info directives emit no code.
        if matches!(opcode, ".p2align" | ".file" | ".loc") || opcode.starts_with(".cfi_") {
            continue;
        }
        let label = match line.strip_suffix(':') {
            Some(label) if label.starts_with(".L") => Some(label.to_owned()),
            Some(label) => label.parse().ok().map(|n| local_labels.define(n)),
            None => None,
        };
        if let Some(label) = label {
            if labels.insert(label.clone(), instructions.len()).is_some() {
                return Err(format!("duplicate label {label:?}"));
            }
            continue;
        }
        if opcode.starts_with('.') || line.ends_with(':') {
            return Err(format!("unsupported statement {line:?}"));
        }
        // Accept comma-separated operands and space-separated wait counters.
        if rest.contains(',') && rest.split(',').any(|piece| piece.trim().is_empty()) {
            return Err(format!("empty operand in {line:?}"));
        }
        let mut nesting = 0usize;
        let operands = rest
            .split(|ch: char| {
                match ch {
                    '[' | '(' => nesting += 1,
                    ']' | ')' => nesting = nesting.saturating_sub(1),
                    _ => {}
                }
                nesting == 0 && matches!(ch, ',' | ' ' | '\t')
            })
            .filter(|piece| !piece.is_empty())
            .map(|piece| match local_labels.reference(piece) {
                Some(label) => label.map(Operand::Label),
                None if opcode == "s_set_gpr_idx_on" && piece == "gpr_idx(SRC0)" => {
                    Ok(Operand::Imm(1))
                }
                None if matches!(opcode, "v_mul_f32" | "v_mul_f32_e32" | "v_mul_f32_e64")
                    && piece.contains('.') =>
                {
                    piece
                        .parse::<f32>()
                        .ok()
                        .filter(|x| x.is_finite())
                        .map(|x| Operand::InlineFloat(x.to_bits()))
                        .ok_or_else(|| unsupported_operand(piece, line))
                }
                None => operand(piece).ok_or_else(|| unsupported_operand(piece, line)),
            })
            .collect::<Result<_, _>>()?;
        instructions.push(Instruction {
            opcode: opcode.into(),
            operands,
        });
        // Expanded instructions point back to the original invocation.
        let start = site.as_ptr() as usize - source.as_ptr() as usize;
        spans.push((start, start + site.len()));
    }

    // Read launch settings from the kernel's separate descriptor block.
    let start = lines
        .iter()
        .position(|line| word(line) == (".amdhsa_kernel", name))
        .ok_or_else(|| format!("missing .amdhsa_kernel {name}"))?;
    let mut descriptor = BTreeMap::new();
    for line in &lines[start + 1..] {
        if *line == ".end_amdhsa_kernel" {
            return Ok(Kernel {
                name: name.into(),
                target,
                instructions,
                spans,
                labels,
                descriptor,
            });
        }
        let (head, value) = word(line);
        match (head.strip_prefix(".amdhsa_"), value.parse::<u64>()) {
            (Some(setting), Ok(value)) => {
                if descriptor.insert(setting.into(), value).is_some() {
                    return Err(format!("duplicate descriptor setting {head:?}"));
                }
            }
            _ => {
                return Err(format!(
                    "expected a numeric .amdhsa_ setting, found {line:?}"
                ));
            }
        }
    }
    Err("missing .end_amdhsa_kernel".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use Operand::{Imm, Reg, Wait};

    const COPY: &str = include_str!("../../../../revolta_pipeline/tests/amd/success/copy.s");

    fn sgpr(first: u32, last: u32) -> Operand {
        Reg {
            file: RegFile::Scalar,
            first,
            last,
        }
    }

    fn vgpr(first: u32, last: u32) -> Operand {
        Reg {
            file: RegFile::Vector,
            first,
            last,
        }
    }

    fn instr(opcode: &str, operands: &[Operand]) -> Instruction {
        Instruction {
            opcode: opcode.into(),
            operands: operands.to_vec(),
        }
    }

    #[test]
    fn parses_the_compiled_copy_kernel() {
        let kernel = parse_kernel(COPY, "copy").unwrap();
        assert!(kernel.target.starts_with("amdgcn-amd-amdhsa--gfx950"));
        let lgkm = Wait {
            counter: Counter::Lgkm,
            value: 0,
        };
        let vm = Wait {
            counter: Counter::Vm,
            value: 0,
        };
        assert_eq!(
            kernel.instructions,
            [
                instr("s_load_dwordx4", &[sgpr(0, 3), sgpr(0, 1), Imm(0)]),
                instr("v_lshlrev_b32_e32", &[vgpr(0, 0), Imm(2), vgpr(0, 0)]),
                instr("s_waitcnt", &[lgkm]),
                instr("global_load_dword", &[vgpr(1, 1), vgpr(0, 0), sgpr(0, 1)]),
                instr("s_waitcnt", &[vm]),
                instr("global_store_dword", &[vgpr(0, 0), vgpr(1, 1), sgpr(2, 3)]),
                instr("s_endpgm", &[]),
            ]
        );
        assert_eq!(kernel.descriptor["kernarg_size"], 16);
        assert_eq!(kernel.descriptor["user_sgpr_kernarg_segment_ptr"], 1);
        assert_eq!(kernel.descriptor["system_vgpr_workitem_id"], 0);
    }

    // Test supported operand forms and reject malformed or unsupported modifiers.
    #[test]
    fn parses_operand_forms_and_rejects_others() {
        assert_eq!(operand("0x10"), Some(Imm(16)));
        assert_eq!(operand("s[4:5]"), Some(sgpr(4, 5)));
        assert_eq!(operand("v[29]"), Some(vgpr(29, 29)));
        assert_eq!(operand("v[0x1e:0x1f]"), Some(vgpr(30, 31)));
        assert_eq!(operand("v7"), Some(vgpr(7, 7)));
        let vm3 = Wait {
            counter: Counter::Vm,
            value: 3,
        };
        assert_eq!(operand("vmcnt(3)"), Some(vm3));
        assert_eq!(operand("bound_ctrl:0"), Some(Operand::BoundCtrl));
        assert_eq!(operand("bound_ctrl:1"), Some(Operand::BoundCtrl));
        assert_eq!(operand("-1"), Some(Imm(-1)));
        // Float modifiers wrap registers; negative float constants keep their encoded bits.
        assert_eq!(operand("-v7"), Some(Operand::Neg(Box::new(vgpr(7, 7)))));
        assert_eq!(operand("-s9"), Some(Operand::Neg(Box::new(sgpr(9, 9)))));
        assert_eq!(operand("|v7|"), Some(Operand::Abs(Box::new(vgpr(7, 7)))));
        assert_eq!(operand("|s9|"), Some(Operand::Abs(Box::new(sgpr(9, 9)))));
        assert_eq!(
            operand("-|v7|"),
            Some(Operand::Neg(Box::new(Operand::Abs(Box::new(vgpr(7, 7))))))
        );
        assert_eq!(
            operand("-1.0"),
            Some(Operand::InlineFloat((-1.0f32).to_bits()))
        );
        assert_eq!(
            operand("op_sel_hi:[1,0]"),
            Some(Operand::OpSelHi(vec![true, false]))
        );
        assert_eq!(
            operand("op_sel:[1,0,0]"),
            Some(Operand::OpSel(vec![true, false, false]))
        );
        assert_eq!(
            operand("op_sel_hi:[1,0,1]"),
            Some(Operand::OpSelHi(vec![true, false, true]))
        );
        assert_eq!(
            operand("neg_lo:[0,1]"),
            Some(Operand::NegLo(vec![false, true]))
        );
        assert_eq!(
            operand("neg_hi:[0,0,1]"),
            Some(Operand::NegHi(vec![false, false, true]))
        );
        for bad in [
            "-vcc",
            "-vmcnt(3)",
            "|1|",
            "|1.0|",
            "|vcc|",
            "|v7",
            "v7|",
            "||v7||",
            "--v7",
            "|-v7|",
            "op_sel_hi:[1]",
            "op_sel_hi:[1,0,1,0]",
            "op_sel:[]",
            "neg_lo:[1,]",
            "neg_hi:[0,2]",
            "op_sel_hi:[2,0]",
            "s[3:0]",
            "x0",
            "glc",
            "bound_ctrl:2",
            "vmcnt(x)",
            "--1",
        ] {
            assert_eq!(operand(bad), None, "{bad}");
        }

        // An unsupported modifier must not be dropped from an otherwise supported load.
        let line = "global_load_dword v1, v0, s[0:1]";
        let source = COPY.replacen(line, &format!("{line} glc"), 1);
        assert_ne!(source, COPY, "the load instruction was not found");
        assert_eq!(
            parse_kernel(&source, "copy").unwrap_err(),
            format!("unsupported operand \"glc\" in \"{line} glc\"")
        );

        let line = "v_add_f32_e32 v1, 1.5, v1";
        assert_eq!(
            parse_kernel(&kernel_source(line, ""), "test").unwrap_err(),
            format!(
                "float operand \"1.5\" in {line:?} is not one of the inline constants \
                 [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 0.15915494]"
            )
        );
    }

    fn kernel_source(body: &str, descriptor: &str) -> String {
        format!(
            ".amdgcn_target \"amdgcn-amd-amdhsa--gfx950\"\n\
             test:\n{body}\n.Lfunc_end0:\n\
             .amdhsa_kernel test\n{descriptor}\n.end_amdhsa_kernel\n"
        )
    }

    #[test]
    fn parses_inline_constants_as_f32_bits_or_integer_words() {
        assert_eq!(
            operand("0.15915494"),
            Some(Operand::InlineFloat(0x3e22_f983))
        );
        assert_eq!(operand("0xffffffff"), Some(Imm(0xffff_ffff)));
        assert_eq!(operand("0x3118"), Some(Imm(0x3118)));
        assert_eq!(operand("-0.15915494"), None);
        assert_eq!(operand("0.15915494309189532"), None);
    }

    #[test]
    fn evaluates_register_indices_inside_operands_and_ranges() {
        let body = "v_mov_b32_e32 v[(4 + 2) * 3], v[1+0x3+2]
                    s_mov_b64 s[2*2 : (2 + 3)], s[1+1:2+1]
                    v_add_f32_e64 v0, -|v[(7 - 1) / 2]|, v[1 << 2]";
        let explicit = "v_mov_b32_e32 v18, v6
                        s_mov_b64 s[4:5], s[2:3]
                        v_add_f32_e64 v0, -|v3|, v4";

        let parse = |src| {
            parse_kernel(&kernel_source(src, ""), "test")
                .unwrap()
                .instructions
        };
        assert_eq!(parse(body), parse(explicit));
        assert_eq!(
            operand("a[2*4]"),
            Some(Reg {
                file: RegFile::Accumulator,
                first: 8,
                last: 8
            })
        );
    }

    #[test]
    fn rejects_named_register_indices_even_when_defined_before_the_kernel() {
        let body = kernel_source("v_mov_b32_e32 v0, v[BASE + 1]", "");

        for definition in [".set BASE, 2", ".equ BASE, 2", "BASE = 2"] {
            let source = format!("{definition}\n{body}");
            let error = parse_kernel(&source, "test").unwrap_err();
            assert_eq!(
                error,
                r#"unsupported operand "v[BASE + 1]" in "v_mov_b32_e32 v0, v[BASE + 1]""#
            );
        }
    }

    #[test]
    fn rejects_invalid_register_expressions_as_a_single_operand() {
        for bad in [
            "v[4+]",
            "v[4+v2]",
            "s[3*2:2+1]",
            "v[-1]",
            "v[0xffffffff + 1]",
            "a[4 / (2 - 2)]",
            "v[(2 + 1) * missing]",
            "v[1:2:3]",
            "v1+2",
        ] {
            let line = format!("v_mov_b32_e32 v0, {bad}");
            let error = parse_kernel(&kernel_source(&line, ""), "test").unwrap_err();
            assert_eq!(error, format!("unsupported operand {bad:?} in {line:?}"));
        }
    }

    // Test that commas with a missing operand cause an error,
    // while extra spaces between valid operands are still accepted.
    #[test]
    fn rejects_empty_operands() {
        for line in [
            "global_load_dword ,v1, v0, s[0:1]",
            "global_load_dword v1,, v0, s[0:1]",
            "global_load_dword v1, , v0, s[0:1]",
            "global_load_dword v1, v0, s[0:1],",
            "s_waitcnt vmcnt(0),, lgkmcnt(0)",
            "s_endpgm ,",
        ] {
            assert_eq!(
                parse_kernel(&kernel_source(line, ""), "test").unwrap_err(),
                format!("empty operand in {line:?}")
            );
        }
        let body = "global_load_dword v1,  v0, s[0:1]\n\
                    s_waitcnt vmcnt(0)  lgkmcnt(0)\n\
                    s_endpgm";
        let kernel = parse_kernel(&kernel_source(body, ""), "test").unwrap();
        assert_eq!(
            kernel.instructions,
            [
                instr("global_load_dword", &[vgpr(1, 1), vgpr(0, 0), sgpr(0, 1)]),
                instr(
                    "s_waitcnt",
                    &[
                        Wait {
                            counter: Counter::Vm,
                            value: 0,
                        },
                        Wait {
                            counter: Counter::Lgkm,
                            value: 0,
                        },
                    ],
                ),
                instr("s_endpgm", &[]),
            ]
        );
    }

    // Test that specifying the same descriptor setting twice causes an error,
    // whether the two values agree or differ.
    #[test]
    fn rejects_duplicate_descriptor_settings() {
        for value in [16, 32] {
            let descriptor = format!(".amdhsa_kernarg_size 16\n.amdhsa_kernarg_size {value}");
            assert_eq!(
                parse_kernel(&kernel_source("s_endpgm", &descriptor), "test").unwrap_err(),
                "duplicate descriptor setting \".amdhsa_kernarg_size\""
            );
        }
    }

    #[test]
    fn ignores_comments() {
        let verbose = COPY
            .replacen("\ncopy:\n", "\ncopy: ; @copy\n; %bb.0:\n", 1)
            .replacen(
                ".amdhsa_kernel copy",
                "; .amdhsa_kernel ignored\n.amdhsa_kernel copy; descriptor",
                1,
            );
        assert_ne!(verbose, COPY, "the copy: label was not found");
        assert_eq!(kernel_names(&verbose), ["copy"]);
        let plain = parse_kernel(COPY, "copy").unwrap();
        let kernel = parse_kernel(&verbose, "copy").unwrap();
        assert_eq!(kernel.instructions, plain.instructions);
    }

    #[test]
    fn requires_one_quoted_target_string() {
        let target = "amdgcn-amd-amdhsa--gfx950:xnack-";
        let quoted = format!("\"{target}\"");
        for malformed in [
            target.to_owned(),
            format!("\"{target}"),
            format!("{target}\""),
            format!("\"\"{target}\"\""),
            format!("{quoted} \"extra\""),
        ] {
            let source = COPY.replacen(&quoted, &malformed, 1);
            assert_ne!(source, COPY);
            assert_eq!(
                parse_kernel(&source, "copy").unwrap_err(),
                "expected one quoted string after .amdgcn_target"
            );
        }
        let source = COPY.replacen(&quoted, &format!("{quoted} ; target comment"), 1);
        assert_eq!(parse_kernel(&source, "copy").unwrap().target, target);
    }

    #[test]
    fn rejects_what_it_cannot_represent() {
        assert!(parse_kernel(COPY, "other").is_err());
        // Only Clang's local `.L` labels can mark a branch target.
        let with_label = COPY.replacen("\ncopy:\n", "\ncopy:\nloop:\n", 1);
        assert_ne!(with_label, COPY, "the copy: label was not found");
        assert_eq!(
            parse_kernel(&with_label, "copy").unwrap_err(),
            "unsupported statement \"loop:\""
        );

        // A descriptor cut off before its end marker.
        let unterminated = &COPY[..COPY.find(".end_amdhsa_kernel").unwrap()];
        assert_eq!(
            parse_kernel(unterminated, "copy").unwrap_err(),
            "missing .end_amdhsa_kernel"
        );
    }
}
