use super::error::{EvalError, EvalResult};
use super::fragments::{m16n8k16_f16, m16n8k32_byte};
use super::interp::Interpreter;
use super::record::{IssuedOp, OperandRole};
use super::tcgen05_mma::{
    Major, MatrixDescriptor, OperandFormat, SwizzleMode, decode_matrix_descriptor,
};
use super::value::Value;
use super::warp::Grid;
use super::{ThreadId, WARP_SIZE};
use crate::frontend::ast::ScalarType;
use crate::ir::symbols::RegId;
use crate::ir::{InstrId, LoweredInstr, Operand, WgmmaA};
use revolta_expr::symbolic_full::{ExprId, Real, Type, Width};

const ROWS: u32 = 64;

impl Interpreter<'_> {
    pub(super) fn exec_wgmma_tile(
        &mut self,
        members: &[ThreadId],
        pc: InstrId,
        op: IssuedOp,
        mma: &LoweredInstr,
    ) -> EvalResult<()> {
        let LoweredInstr::WgmmaMmaAsync {
            n,
            ty,
            dst,
            a,
            b_desc,
            enable_input_d,
            trans_a,
            trans_b,
        } = mma
        else {
            unreachable!("expected a lowered wgmma.mma_async");
        };
        let (format, k_dim) = match ty {
            ScalarType::F16 => (OperandFormat::F16, 16),
            ScalarType::E4m3 => (OperandFormat::E4m3, 32),
            _ => unreachable!("unsupported WGMMA format rejected in lowering"),
        };

        let accumulate = self.uniform_concrete(pc, members, enable_input_d, "wgmma scale-d")? != 0;
        let mut shared = |desc, transpose, role, rows, what| {
            let raw = self.uniform_concrete(pc, members, desc, what)? as u64;
            let md = descriptor(pc, raw, transpose)?;
            let major = if transpose { Major::Mn } else { Major::K };
            self.read_mma_operand(
                members[0],
                pc,
                (op, role),
                (&md, major, format),
                rows,
                k_dim,
            )
        };

        let b = shared(b_desc, *trans_b, OperandRole::MmaB, *n, "wgmma b-desc")?;
        let a = match a {
            WgmmaA::Desc(desc) => shared(desc, *trans_a, OperandRole::MmaA, ROWS, "wgmma a-desc")?,
            WgmmaA::Regs(regs) => self.wgmma_register_a(pc, members, regs, *ty, k_dim)?,
        };

        let zero = self.arena.real(Real::zero());
        for (m, a_row) in a.chunks_exact(k_dim).enumerate() {
            for (j, b_row) in b.chunks_exact(k_dim).enumerate() {
                // Each warp owns 16 rows, tiled in m16n8 accumulator fragments.
                let t = members[(m / 16) * 32 + (m % 8) * 4 + (j % 8) / 2];
                let reg = dst[(j / 8) * 4 + (m % 16 / 8) * 2 + j % 2];
                let mut acc = if accumulate {
                    let e = self.scalar_operand(t, pc, &Operand::Reg(reg))?;
                    self.canon_operand(pc, ScalarType::F32, e)?
                } else {
                    zero
                };

                for (&a_e, &b_e) in a_row.iter().zip(b_row) {
                    acc = self.arena.fma(Type::Float(Width(32)), a_e, b_e, acc);
                }
                self.write_reg(t, reg, Value::Scalar(acc));
            }
        }
        Ok(())
    }

    fn wgmma_register_a(
        &mut self,
        pc: InstrId,
        members: &[ThreadId],
        regs: &[RegId; 4],
        ty: ScalarType,
        k_dim: usize,
    ) -> EvalResult<Vec<ExprId>> {
        let mut grid = Grid::new(ROWS as usize, k_dim);
        for (i, &thread) in members.iter().enumerate() {
            let lane = i as u32 % WARP_SIZE;
            let mut elems = match ty {
                ScalarType::F16 => m16n8k16_f16::matrix_a(lane),
                ScalarType::E4m3 => m16n8k32_byte::matrix_a(lane),
                _ => unreachable!("unsupported WGMMA format rejected in lowering"),
            };
            for elem in &mut elems {
                elem.row += (i as u32 / WARP_SIZE) * 16;
            }

            if ty == ScalarType::F16 {
                self.gather_f16_fragment(pc, thread, (regs, ty), &elems, &mut grid)?;
            } else {
                self.gather_byte_fragment(pc, thread, (regs, ty), &elems, &mut grid)?;
            }
        }

        (0..ROWS)
            .flat_map(|m| (0..k_dim as u32).map(move |k| (m, k)))
            .map(|(m, k)| grid.get(m, k, pc))
            .collect()
    }
}

fn descriptor(pc: InstrId, raw: u64, transpose: bool) -> EvalResult<MatrixDescriptor> {
    if raw & !0xc00e_3fff_3fff_3fff != 0 {
        return Err(EvalError::InvalidEncoding {
            pc,
            what: format!("wgmma descriptor {raw:#x} sets reserved bits"),
        });
    }

    // WGMMA uses the same offset and swizzle fields with 14-bit addresses
    // and without the tcgen05 fixed tag at bit 46.
    let md = decode_matrix_descriptor(raw | (1 << 46)).map_err(|e| EvalError::InvalidEncoding {
        pc,
        what: format!("wgmma descriptor {raw:#x}: {e}"),
    })?;
    if md.base_offset != 0 || (transpose && md.swizzle_mode == SwizzleMode::None) {
        return Err(EvalError::Unsupported {
            pc,
            what: "wgmma requires zero base offset and swizzling for MN-major operands".into(),
        });
    }
    Ok(md)
}
