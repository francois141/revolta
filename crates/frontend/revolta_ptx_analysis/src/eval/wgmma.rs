use std::collections::{HashMap, HashSet, VecDeque};

use revolta_graph::AsyncOpId;

use super::async_op::AsyncOpKind;
use super::error::{EvalError, EvalResult};
use super::interp::Interpreter;
use super::tcgen05_mma::CELL_BYTES;
use super::{ThreadId, WARP_SIZE};
use crate::frontend::ast::ScalarType;
use crate::ir::symbols::RegId;
use crate::ir::{InstrId, LoweredInstr, WgmmaA};

pub(super) const WARPGROUP_SIZE: u32 = 4 * WARP_SIZE;

pub(super) fn is_wgmma(instr: Option<&LoweredInstr>) -> bool {
    matches!(
        instr,
        Some(
            LoweredInstr::WgmmaMmaAsync { .. }
                | LoweredInstr::WgmmaFence
                | LoweredInstr::WgmmaCommitGroup
                | LoweredInstr::WgmmaWaitGroup { .. }
        )
    )
}

// One async issue represents all 128 consumers. Restrict that representation
// to tiles published across a full CTA barrier, with a common proxy-fence
// history since the barrier. The graph still checks the actual fence paths.
pub(super) struct Publication {
    written: HashSet<u64>,
    fenced: Vec<bool>,
}

impl Publication {
    pub(super) fn new(threads: u32) -> Self {
        Self {
            written: HashSet::new(),
            fenced: vec![false; threads as usize],
        }
    }

    pub(super) fn write(&mut self, addr: u64, width: u64) {
        self.written
            .extend(addr / CELL_BYTES..(addr + width).div_ceil(CELL_BYTES));
    }

    pub(super) fn barrier(&mut self) {
        self.written.clear();
        self.fenced.fill(false);
    }

    pub(super) fn fence(&mut self, t: ThreadId) {
        self.fenced[t.0 as usize] = true;
    }

    pub(super) fn check_cell(&self, pc: InstrId, addr: u64) -> EvalResult<()> {
        if self.written.contains(&(addr / CELL_BYTES)) {
            return Err(EvalError::Unsupported {
                pc,
                what: format!(
                    "WGMMA shared operand at {addr:#x} needs publication across a full CTA barrier"
                ),
            });
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    MatrixA,
    Accumulator(u32, ScalarType),
}

#[derive(Default)]
pub(super) struct Warpgroup {
    fenced: bool,
    open: Vec<AsyncOpId>,
    groups: VecDeque<Vec<AsyncOpId>>,
    next: u64,
    registers: HashMap<RegId, (Role, u64)>,
}

impl Warpgroup {
    pub(super) fn has_pending_ops(&self) -> bool {
        !self.open.is_empty() || self.groups.iter().any(|ops| !ops.is_empty())
    }

    fn oldest(&self) -> u64 {
        self.next - self.groups.len() as u64
    }

    fn commit(&mut self) {
        self.groups.push_back(std::mem::take(&mut self.open));
        self.next += 1;
    }

    fn fence(&mut self) {
        self.fenced = true;
        let oldest = self.oldest();
        self.registers.retain(|_, (_, group)| *group >= oldest);
    }
}

impl Interpreter<'_> {
    pub(super) fn execute_wgmma(&mut self, pc: InstrId, members: &[ThreadId]) -> EvalResult<()> {
        let instr = self.program.instruction(pc).expect("WGMMA instruction");
        let first = members[0];
        let index = (first.0 / WARPGROUP_SIZE) as usize;
        let group = &self.warpgroups[index];

        // Check before a wait can release registers or a fence can clear their access history.
        if matches!(
            instr,
            LoweredInstr::WgmmaFence | LoweredInstr::WgmmaWaitGroup { .. }
        ) {
            for (&reg, &(_, last)) in &group.registers {
                if last >= group.oldest()
                    && members.iter().any(|&t| self.threads[t].regs.accessed(reg))
                {
                    return Err(EvalError::WarpMismatch {
                        pc,
                        reason: format!(
                            "register {reg} accessed before wgmma.wait_group completed its group"
                        ),
                    });
                }
            }
        }

        self.stats.warp_syncs += 4;
        let (warps, _) = members.as_chunks::<{ WARP_SIZE as usize }>();
        let exits: Vec<_> = warps
            .iter()
            .map(|warp| self.record_warp_op_entry(pc, u32::MAX, warp))
            .collect();
        let group = &mut self.warpgroups[index];

        match instr {
            LoweredInstr::WgmmaFence => {
                group.fence();
                for &t in members {
                    self.threads[t].regs.fence_wgmma();
                }
            }
            LoweredInstr::WgmmaCommitGroup => group.commit(),
            LoweredInstr::WgmmaWaitGroup { pending } => {
                let count = group.groups.len().saturating_sub(*pending as usize);
                for op in group.groups.drain(..count).flatten() {
                    for &exit in &exits {
                        self.graph.track(op, exit);
                    }
                }
            }
            LoweredInstr::WgmmaMmaAsync { dst, a, n, ty, .. } => {
                let publication = self.publication.as_ref().expect("WGMMA program");
                if members.iter().any(|t| {
                    publication.fenced[t.0 as usize] != publication.fenced[first.0 as usize]
                }) {
                    return Err(EvalError::Unsupported {
                        pc,
                        what: "WGMMA with nonuniform shared proxy fences since the CTA barrier"
                            .into(),
                    });
                }
                if !group.fenced {
                    return Err(EvalError::WarpMismatch {
                        pc,
                        reason: "missing wgmma.fence before first wgmma.mma_async".into(),
                    });
                }

                let inputs = match a {
                    WgmmaA::Desc(_) => &[][..],
                    WgmmaA::Regs(regs) => regs.as_slice(),
                };
                let accum = Role::Accumulator(*n, *ty);
                let operands = dst
                    .iter()
                    .map(|r| (*r, accum))
                    .chain(inputs.iter().map(|r| (*r, Role::MatrixA)));
                for (reg, role) in operands {
                    let prior = group.registers.insert(reg, (role, group.next));
                    if prior.is_some_and(|(previous, _)| previous != role || role == Role::MatrixA)
                        || members.iter().any(|&t| self.threads[t].regs.accessed(reg))
                    {
                        return Err(EvalError::WarpMismatch {
                            pc,
                            reason: format!(
                                "WGMMA register {reg} reused without the required wait or fence"
                            ),
                        });
                    }
                }

                let op = self.record_async_issue(first, pc, AsyncOpKind::Wgmma);
                self.warpgroups[index].open.push(op.id);
                self.exec_wgmma_tile(members, pc, op, instr)?;

                // The tile itself only accessed these registers as WGMMA operands.
                for &t in members {
                    let regs = &self.threads[t].regs;
                    for &reg in dst.iter().chain(inputs) {
                        regs.wgmma_access(reg);
                    }
                }
            }
            _ => unreachable!("only WGMMA instructions rendezvous across four warps"),
        }

        for (warp, exit) in warps.iter().zip(exits) {
            self.record_collective_exit(exit, pc, warp);
        }
        self.advance_thread_group(members);
        Ok(())
    }
}
