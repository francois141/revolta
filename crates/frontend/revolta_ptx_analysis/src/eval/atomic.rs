//! Relaxed `atom` and `red`: one read-modify-write of one location, at its place in the recorded
//! order. The graph check decides whether another order could give another result.

use std::collections::HashSet;

use revolta_graph::AtomicUpdate;

use crate::eval::ThreadId;
use crate::eval::error::{EvalError, EvalResult};
use crate::eval::interp::{Interpreter, resolve_space};
use crate::eval::value::Value;
use crate::frontend::ast::{AtomOp, ScalarType};
use crate::ir::symbols::RegId;
use crate::ir::types::ScalarTypeExt;
use crate::ir::{AddressSpace, BinOp, CmpOp, InstrId, MemSpace, Operand};
use revolta_expr::symbolic_full::ExprId;

/// What the run's atomics leave to account for later.
#[derive(Debug, Default)]
pub(in crate::eval) struct Atomics {
    first_atomic: Option<InstrId>,
    first_fence: Option<InstrId>,
    /// Bytes of global memory updated by an atomic while other CTAs run the same kernel.
    updated_by_other_ctas: HashSet<u64>,
    /// Bytes of global memory read while other CTAs run the same kernel.
    global_reads: HashSet<u64>,
}

/// An atomic's location and operands.
pub(in crate::eval) struct AtomicAccess<'a> {
    pub op: AtomOp,
    pub result: Option<RegId>,
    pub space: AddressSpace,
    pub base: &'a Operand,
    pub offset: i64,
    pub src: &'a Operand,
    pub swap: Option<&'a Operand>,
    pub ty: ScalarType,
}

impl Interpreter<'_> {
    pub(in crate::eval) fn atomic(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        access: AtomicAccess<'_>,
    ) -> EvalResult<()> {
        self.atomics.first_atomic.get_or_insert(pc);
        self.reject_fenced_atomics(pc)?;

        let addr = self.effective_addr(t, pc, access.base, access.offset)?;
        let (space, addr) = resolve_space(access.space, addr);
        let width = access.ty.size_bytes() as u64;
        if !matches!(space, MemSpace::Global | MemSpace::Shared) {
            return Err(EvalError::Unsupported {
                pc,
                what: format!("an atomic on {space:?} memory"),
            });
        }
        self.check_bounds(t, pc, space, addr, width)?;
        self.check_alignment(t, pc, space, addr, width)?;

        let update = match (access.result, commutative_name(access.op, access.ty)) {
            (None, Some(name)) => AtomicUpdate::Commutative(name),
            _ => AtomicUpdate::OrderSensitive,
        };
        self.record_atomic(t, pc, space, addr, width, update);
        self.note_other_ctas(pc, space, addr, width, update);

        let old = self.mem_value(t, pc, space, addr, width)?;
        let new = self.updated(t, pc, &access, old)?;
        self.put_mem_value(t, pc, space, addr, width, new)?;

        if let Some(result) = access.result {
            let returned = self.canon_loaded(t, pc, access.ty, result, old)?;
            self.write_reg(t, result, returned);
        }
        Ok(())
    }

    /// The value `access` leaves over `old`.
    fn updated(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        access: &AtomicAccess<'_>,
        old: Value,
    ) -> EvalResult<Value> {
        let ty = access.ty;
        if access.op == AtomOp::Exch {
            let new = self.operand_value(t, pc, access.src)?;
            return self.canon_stored(t, pc, ty, None, new);
        }

        let old = self.scalar_value(t, pc, old, Some(ty.bits() / 2))?;
        let src = self.scalar_operand(t, pc, access.src)?;
        let binary = match access.op {
            AtomOp::And => BinOp::And,
            AtomOp::Or => BinOp::Or,
            AtomOp::Xor => BinOp::Xor,
            AtomOp::Add => BinOp::Add,
            AtomOp::Min => BinOp::Min,
            AtomOp::Max => BinOp::Max,
            AtomOp::Cas => {
                let swap = access.swap.expect("lowering gives `cas` its swap value");
                let swap = self.scalar_operand(t, pc, swap)?;
                let equal = self.eval_cmp(pc, CmpOp::Eq, ty, old, src)?;
                let new = match self.arena.as_bool(equal) {
                    Some(true) => swap,
                    Some(false) => old,
                    None => {
                        return Err(EvalError::NotConcrete {
                            thread: t,
                            pc,
                            what: "atom.cas comparison",
                        });
                    }
                };
                return self.canon_stored(t, pc, ty, None, Value::Scalar(new));
            }
            AtomOp::Inc | AtomOp::Dec | AtomOp::Exch => {
                return Err(EvalError::Unsupported {
                    pc,
                    what: format!("atomic operation {:?}", access.op),
                });
            }
        };
        let new: ExprId = self.eval_binop(t, pc, binary, ty, old, src)?;
        self.canon_stored(t, pc, ty, None, Value::Scalar(new))
    }

    pub(in crate::eval) fn note_memory_fence(&mut self, pc: InstrId) -> EvalResult<()> {
        self.atomics.first_fence.get_or_insert(pc);
        self.reject_fenced_atomics(pc)
    }

    /// Fences around relaxed atomics form release and acquire patterns (PTX ISA 8.8), whose
    /// ordering the graph does not record: going on would report false races.
    fn reject_fenced_atomics(&self, pc: InstrId) -> EvalResult<()> {
        let (Some(atomic), Some(fence)) = (self.atomics.first_atomic, self.atomics.first_fence)
        else {
            return Ok(());
        };
        Err(EvalError::Unsupported {
            pc,
            what: format!(
                "memory fences together with relaxed atomics (the fence at {fence}, the atomic at \
                 {atomic}): the synchronization they may form is not modeled"
            ),
        })
    }

    /// Another CTA of the grid may update the same global location at any time.
    fn note_other_ctas(
        &mut self,
        pc: InstrId,
        space: MemSpace,
        addr: u64,
        width: u64,
        update: AtomicUpdate,
    ) {
        if space != MemSpace::Global || self.is_only_cta() {
            return;
        }
        self.atomics
            .updated_by_other_ctas
            .extend(addr..addr + width);

        let read = (addr..addr + width).any(|byte| self.atomics.global_reads.contains(&byte));
        if read || update == AtomicUpdate::OrderSensitive {
            self.depends_on_other_ctas(pc, addr);
        }
    }

    pub(in crate::eval) fn note_global_read(&mut self, pc: InstrId, addr: u64, width: u64) {
        if self.is_only_cta() {
            return;
        }
        self.atomics.global_reads.extend(addr..addr + width);
        if self.updated_by_other_ctas(addr, width) {
            self.depends_on_other_ctas(pc, addr);
        }
    }

    pub(in crate::eval) fn updated_by_other_ctas(&self, addr: u64, width: u64) -> bool {
        let updated = &self.atomics.updated_by_other_ctas;
        !updated.is_empty() && (addr..addr + width).any(|byte| updated.contains(&byte))
    }

    fn depends_on_other_ctas(&mut self, pc: InstrId, addr: u64) {
        self.deferred_error
            .get_or_insert_with(|| EvalError::Unsupported {
                pc,
                what: format!(
                    "a value that the atomics of the grid's other CTAs on global address {addr:#x} \
                     may change (only this CTA's were executed)"
                ),
            });
    }
}

/// The name of an operation whose order among its own kind does not change the final value.
fn commutative_name(op: AtomOp, ty: ScalarType) -> Option<&'static str> {
    let wide = ty.bits() == 64;
    let arithmetic = |narrow, wide_name| if wide { wide_name } else { narrow };
    Some(match (op, ty) {
        (AtomOp::And, _) => "and",
        (AtomOp::Or, _) => "or",
        (AtomOp::Xor, _) => "xor",
        (AtomOp::Add, _) if ty.is_float() => arithmetic("add.f32", "add.f64"),
        (AtomOp::Add, _) => arithmetic("add.i32", "add.i64"),
        (AtomOp::Min, _) if ty.is_float() => arithmetic("min.f32", "min.f64"),
        (AtomOp::Min, _) if ty.is_signed_int() => arithmetic("min.s32", "min.s64"),
        (AtomOp::Min, _) => arithmetic("min.u32", "min.u64"),
        (AtomOp::Max, _) if ty.is_float() => arithmetic("max.f32", "max.f64"),
        (AtomOp::Max, _) if ty.is_signed_int() => arithmetic("max.s32", "max.s64"),
        (AtomOp::Max, _) => arithmetic("max.u32", "max.u64"),
        (AtomOp::Cas | AtomOp::Exch | AtomOp::Inc | AtomOp::Dec, _) => return None,
    })
}
