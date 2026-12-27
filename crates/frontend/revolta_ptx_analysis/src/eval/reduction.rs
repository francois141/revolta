use super::ThreadId;
use super::error::{EvalError, EvalResult};
use super::interp::Interpreter;
use super::memory::MemAccessError;
use super::record::AccessOrigin;
use super::value::Value;
use crate::ir::types::ScalarTypeExt;
use crate::ir::{InstrId, MemSpace, Operand, Reduction};
use revolta_expr::symbolic_full::ExprId;
use revolta_graph::Effect;

impl Interpreter<'_> {
    pub(super) fn reduce_global(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        addr: u64,
        reduction: Reduction,
        src: &Operand,
    ) -> EvalResult<()> {
        let width = reduction.ty().size_bytes() as u64;

        self.check_bounds(t, pc, MemSpace::Global, addr, width)?;
        self.check_alignment(t, pc, MemSpace::Global, addr, width)?;

        let ty = reduction.element_type();

        if !self.config.is_neutral_output(addr, ty) {
            return Err(EvalError::Unsupported {
                pc,
                what: format!(
                    "{} requires a matching {ty:?} output in contains_neutral_element_initially",
                    reduction.name()
                ),
            });
        }

        if reduction.ty().is_packed_pair() {
            let (lo, hi) = self.pair_operand(t, pc, src, ty)?;
            self.reduce_element(t, pc, addr, reduction, lo)?;
            self.reduce_element(t, pc, addr + ty.size_bytes() as u64, reduction, hi)
        } else {
            let value = self.scalar_operand(t, pc, src)?;
            self.reduce_element(t, pc, addr, reduction, value)
        }
    }

    fn reduce_element(
        &mut self,
        t: ThreadId,
        pc: InstrId,
        addr: u64,
        reduction: Reduction,
        value: ExprId,
    ) -> EvalResult<()> {
        let ty = reduction.element_type();

        let width = ty.size_bytes() as u64;
        let value = self.canon_operand(pc, ty, value)?;

        let result = match self.global.read(addr, width) {
            Err(MemAccessError::Uninitialized { .. }) => value,
            Ok(Value::Scalar(previous)) => {
                self.eval_binop(t, pc, reduction.operation(), ty, previous, value)?
            }
            Ok(_) => {
                return Err(EvalError::ValueKindMismatch {
                    thread: t,
                    pc,
                    what: "non-scalar reduction element",
                });
            }
            Err(e) => return Err(EvalError::from_mem_access(t, pc, MemSpace::Global, e)),
        };

        let stored = self.canon_stored(t, pc, ty, None, Value::Scalar(result))?;
        self.global
            .write(addr, width, stored)
            .map_err(|e| EvalError::from_mem_access(t, pc, MemSpace::Global, e))?;

        let group = self.rules.reduction_group(&mut self.graph, reduction);
        self.record_access(
            t,
            pc,
            MemSpace::Global,
            addr,
            width,
            Effect::CommutingWrite(group),
            AccessOrigin::Thread,
        );

        Ok(())
    }
}
