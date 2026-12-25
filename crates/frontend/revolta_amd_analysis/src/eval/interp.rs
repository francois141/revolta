//! The interpreter of one selected workgroup: its run over every wave, and its execution of
//! vector instructions in one lane of a wave.

use std::collections::BTreeMap;

use id_collections::IdVec;
use revolta_expr::FullOutputs;
use revolta_expr::symbolic_full::{ExprArena, ExprId, Real, Type, Width};
use revolta_graph::{EventGraph, GraphBuilder, Provenance};

use super::declarations::declare_orders;

use crate::ir::{
    Addend64, BranchCondition, BufferLoadDst, CarryOp, DppBound, DppControl, DppOp, DsReadDst,
    DsWriteData, InstrId, LaneMask, LaneReg, LaneRegs, LdsAccesses, LoweredInstr, LoweredKernel,
    ModifiedSrc, Sgpr, Signedness, TransposeElement, Vgpr, Vop3Src, WordHalf,
};

use super::EvalError;
use super::arithm::{
    evaluate_bin_op, evaluate_cmp, evaluate_cmp_e64, evaluate_cmp_f64, evaluate_cmp64,
    evaluate_cndmask, evaluate_cndmask_e64, evaluate_cvt_from_f64, evaluate_cvt_pk_f8_f32,
    evaluate_cvt_to_f64, evaluate_dpp_lane, evaluate_f64_op, evaluate_ldexp_f32,
    evaluate_packed_f32, evaluate_sdwa_cmp, evaluate_ternary_op, evaluate_unary_op,
    evaluate_vop3_bin_op, execute_sdwa_int32_lane,
};
use super::bf16::{execute_bf16_pair_lane, execute_sdwa_lane};
use super::buffer::load_ushort;
use super::global::{ArrayDef, GlobalMemory, OutputArrays, OutputConflict};
use super::launch::{WorkgroupLaunch, grid_workgroups, initialize_waves, vary_workgroup_ids};
use super::lds::{Lds, LdsLaneAccess, LdsRace};
use super::mfma::{
    execute_mfma_16x16x4_f32, execute_mfma_16x16x16_bf16, execute_mfma_16x16x32_bf16,
    execute_mfma_16x16x32_fp8, execute_mfma_16x16x128_fp8, execute_mfma_32x32_f16,
    execute_mfma_32x32x16_bf16, execute_mfma_32x32x64_fp8, execute_mfma_scale_16x16x128_fp8,
    execute_mfma_scale_32x32x64_fp8,
};
use super::scalar::KernargBuffer;
use super::wave::{
    LgkmInFlight, LoadCounter, Status, WaveId, WaveRegisters, WaveState, active_lanes,
    apply_modifiers, concrete_word, lane_bit, same_value, same_word,
};
use super::word::Word;
use super::word_select::word_select;

const F16: Type = Type::Float(Width(16));

/// The selected workgroup's symbolic state: one `WaveState` per wave, holding registers whose
/// values are expressions of `arena`, plus the workgroup's LDS and the execution's event graph.
pub(crate) struct Interpreter<'a> {
    pub(super) arena: ExprArena,
    pub(super) kernarg: KernargBuffer<'a>,
    pub(super) global: GlobalMemory,
    pub(super) lds: Lds,
    pub(super) waves: IdVec<WaveId, WaveState>,
    pub(super) graph: GraphBuilder,
    /// How many workgroups the run covers: one for a selected workgroup, or every workgroup
    /// of the launch grid, X fastest.
    pub(super) workgroups: usize,
    packed_signs: bool,
}

/// A run over every workgroup of a launch grid, as `Interpreter::finish_grid` returns it.
pub(crate) struct GridRun {
    pub graph: EventGraph,
    pub arena: ExprArena,
    /// Each workgroup's output arrays with their written elements.
    pub outputs: Vec<OutputArrays>,
    pub conflicts: Vec<OutputConflict>,
}

/// How the execution of the selected workgroup ended.
#[derive(Debug, PartialEq, Eq)]
pub enum Terminal {
    /// Every wave executed `s_endpgm`.
    Completed,
    /// `wave` could not execute the instruction at `pc`, which ended the run.
    Aborted {
        wave: WaveId,
        pc: InstrId,
        error: EvalError,
    },
}

impl<'a> Interpreter<'a> {
    /// Launch the selected workgroup with `kernarg` as the argument buffer at `launch.kernarg_address`
    /// and `arrays` in global memory, recording the execution's graph under `provenance`. With
    /// `whole_grid`, the run covers every workgroup of `launch.grid_size` instead: each
    /// workgroup-ID register holds every workgroup's coordinate.
    pub(crate) fn new(
        kernel: &LoweredKernel,
        launch: &WorkgroupLaunch,
        kernarg: &'a [u8],
        arrays: &[ArrayDef],
        provenance: Provenance,
        whole_grid: bool,
    ) -> Result<Self, EvalError> {
        let mut arena = ExprArena::new();
        let mut waves = initialize_waves(kernel, launch, &mut arena)?;
        let workgroups = if whole_grid {
            vary_workgroup_ids(kernel, launch.grid_size, &mut waves, &mut arena)?;
            grid_workgroups(launch.grid_size)?
        } else {
            1
        };
        let kernarg = KernargBuffer {
            address: launch.kernarg_address,
            bytes: kernarg,
        };
        let global = GlobalMemory::new(arrays, &kernarg, &mut arena, workgroups)?;
        let lds_size = kernel
            .descriptor
            .get("group_segment_fixed_size")
            .and_then(|&size| u32::try_from(size).ok())
            .and_then(|size| size.checked_add(launch.dynamic_lds_bytes))
            // CDNA4 gives a workgroup up to 160 KiB of LDS.
            .filter(|&size| size <= 160 * 1024)
            .ok_or_else(|| EvalError::Launch {
                message: "expected .amdhsa_group_segment_fixed_size and the dynamic LDS to \
                          total at most 160 KiB"
                    .into(),
            })?;

        let mut graph = GraphBuilder::new(provenance, waves.len() as u32);
        declare_orders(&mut graph);

        Ok(Self {
            packed_signs: arrays
                .iter()
                .any(|array| matches!(array.kind, super::ArrayKind::PackedSigns { .. })),
            arena,
            kernarg,
            global,
            lds: Lds::new(lds_size, workgroups),
            waves,
            graph,
            workgroups,
        })
    }

    /// Run each ready wave until it exits or reaches a barrier, releasing the barrier once
    /// every wave that has not exited waits there; stop at the first instruction a wave cannot
    /// execute. `kernel` must be the kernel `new` launched.
    pub(crate) fn run(&mut self, kernel: &LoweredKernel) -> Terminal {
        loop {
            if let Some(wave) = self.next_ready() {
                let pc = self.waves[wave].pc;
                if let Err(error) = self.step(wave, kernel) {
                    return Terminal::Aborted { wave, pc, error };
                }
            } else if !self.release_barrier() {
                return Terminal::Completed;
            }
        }
    }

    /// Once every wave that has not exited waits at the barrier, make them ready; whether any
    /// wave was released.
    fn release_barrier(&mut self) -> bool {
        let at_barrier = |state: &WaveState| state.status == Status::AtBarrier;
        let exited = |state: &WaveState| state.status == Status::Exited;
        let arrived = |state: &WaveState| at_barrier(state) || exited(state);

        let all_arrived = self.waves.values().all(arrived);
        let any_waiting = self.waves.values().any(at_barrier);
        if !all_arrived || !any_waiting {
            return false;
        }

        self.record_barrier_release();
        for state in self.waves.values_mut() {
            if at_barrier(state) {
                state.status = Status::Ready;
            }
        }
        true
    }

    fn next_ready(&self) -> Option<WaveId> {
        self.waves
            .iter()
            .find(|(_, state)| state.status == Status::Ready)
            .map(|(wave, _)| wave)
    }

    /// Execute the instruction at `wave`'s pc and move past it, or to a taken branch's target.
    pub(super) fn step(&mut self, wave: WaveId, kernel: &LoweredKernel) -> Result<(), EvalError> {
        let pc = self.waves[wave].pc;
        let instruction = kernel
            .instructions
            .get(pc)
            .ok_or(EvalError::MissingEndPgm)?;
        let mut indexed;
        let instruction = match (self.waves[wave].src0_index, instruction) {
            (None, _) | (_, LoweredInstr::Nop | LoweredInstr::SetGprIndex(None)) => instruction,
            (Some(index), _) => {
                indexed = instruction.clone();
                let src = match &mut indexed {
                    LoweredInstr::CvtF16F32 { src, .. }
                    | LoweredInstr::UnaryOp {
                        op: crate::ir::UnaryOp::Mov32,
                        src,
                        ..
                    } => src,
                    _ => return Err(EvalError::UnsupportedInstruction),
                };
                let Vop3Src::Vgpr(reg) = &mut src.src else {
                    return Err(EvalError::UnsupportedInstruction);
                };
                reg.0 = reg
                    .0
                    .checked_add(index)
                    .ok_or(EvalError::UnsupportedInstruction)?;
                &indexed
            }
        };
        let mut next = InstrId(pc.0 + 1);
        match instruction {
            LoweredInstr::SetGprIndex(src) => {
                let state = &mut self.waves[wave];
                state.src0_index = match src {
                    Some(reg) => {
                        let offset = state.registers.read_sgpr_word(&self.arena, *reg)? as u8;
                        state
                            .registers
                            .write_sgpr(Sgpr::M0, self.arena.int(i64::from(offset)))?;
                        Some(offset)
                    }
                    None => None,
                };
            }
            LoweredInstr::EndPgm => {
                // TODO: confirm in the CDNA4 ISA that `s_endpgm` implicitly performs `s_waitcnt 0`,
                // then also complete the wave's vmcnt and expcnt waits here, not only lgkmcnt.
                self.wait_lgkm(wave, pc, 0);
                self.record_exit(wave, pc);
                self.waves[wave].status = Status::Exited;
                return Ok(());
            }
            LoweredInstr::Barrier => {
                self.record_barrier_arrival(wave, pc);
                self.waves[wave].status = Status::AtBarrier;
            }
            LoweredInstr::Branch { target } => next = *target,
            LoweredInstr::CondBranch { condition, target } => {
                if self.branch_taken_in_every_workgroup(wave, *condition)? {
                    next = *target;
                }
            }
            LoweredInstr::WaitCnt { .. } | LoweredInstr::Nop => {
                self.execute_scalar(wave, instruction)?;
            }
            LoweredInstr::DsWrite { .. }
            | LoweredInstr::DsWriteB16 { .. }
            | LoweredInstr::DsAtomic { .. }
            | LoweredInstr::DsRead { .. }
            | LoweredInstr::DsReadTr { .. }
            | LoweredInstr::DsPermute { .. }
            | LoweredInstr::DsSwizzle { .. } => {
                self.reject_under_predicate(wave, instruction)?;
                self.execute_ds(wave, pc, instruction)?;
            }
            LoweredInstr::BufferLoadLds { width, address } => {
                self.reject_under_predicate(wave, instruction)?;
                self.execute_buffer_load_lds(wave, pc, *width, *address)?;
            }
            // Every other instruction computes register values or accesses global memory.
            LoweredInstr::ScalarLoad { .. }
            | LoweredInstr::ScalarBufferLoad { .. }
            | LoweredInstr::MovRelative { .. }
            | LoweredInstr::MovScalar32 { .. }
            | LoweredInstr::MovScalar64 { .. }
            | LoweredInstr::ScalarUnary32 { .. }
            | LoweredInstr::ScalarBitCount64 { .. }
            | LoweredInstr::ScalarFindBit64 { .. }
            | LoweredInstr::ScalarBitSet32 { .. }
            | LoweredInstr::ScalarOp32 { .. }
            | LoweredInstr::ScalarOp64 { .. }
            | LoweredInstr::ExecOp64 { .. }
            | LoweredInstr::ShiftScalar64 { .. }
            | LoweredInstr::BfeI64Scalar { .. }
            | LoweredInstr::ScalarCmp { .. }
            | LoweredInstr::ScalarCmp64 { .. }
            | LoweredInstr::BitCmpScalar64 { .. }
            | LoweredInstr::ReadFirstLane { .. }
            | LoweredInstr::ReadLane { .. }
            | LoweredInstr::WriteLane { .. }
            | LoweredInstr::DivScaleF32 { .. }
            | LoweredInstr::CmpE64 { .. }
            | LoweredInstr::Cmp64 { .. }
            | LoweredInstr::CmpF64 { .. }
            | LoweredInstr::SdwaWord { .. }
            | LoweredInstr::SdwaInt32 { .. }
            | LoweredInstr::Dpp { .. }
            | LoweredInstr::CarryOp32 { .. }
            | LoweredInstr::Mad64 { .. }
            | LoweredInstr::Mfma16x16x4F32 { .. }
            | LoweredInstr::Mfma32x32x32I8 { .. }
            | LoweredInstr::Mfma32x32x8F16 { .. }
            | LoweredInstr::Mfma32x32x16F16 { .. }
            | LoweredInstr::Mfma32x32x64Fp8 { .. }
            | LoweredInstr::Mfma32x32x16Bf16 { .. }
            | LoweredInstr::Mfma16x16x32F16 { .. }
            | LoweredInstr::Mfma16x16x32Bf16 { .. }
            | LoweredInstr::Mfma16x16x128Fp8 { .. }
            | LoweredInstr::Mfma16x16x16Bf16 { .. }
            | LoweredInstr::Mfma16x16x32Fp8 { .. }
            | LoweredInstr::MfmaScale16x16x128Fp8 { .. }
            | LoweredInstr::MfmaScale32x32x64Fp8 { .. }
            | LoweredInstr::Dot2F32F16 { .. }
            | LoweredInstr::FmaMix { .. }
            | LoweredInstr::MaxPkF16 { .. }
            | LoweredInstr::MaxF16 { .. }
            | LoweredInstr::SubBroadcastF16 { .. }
            | LoweredInstr::CvtF32F16 { .. }
            | LoweredInstr::CvtF16F32 { .. }
            | LoweredInstr::CvtF32Fp8 { .. }
            | LoweredInstr::CvtPkF32Fp8 { .. }
            | LoweredInstr::CvtPkRtzF16F32 { .. }
            | LoweredInstr::CvtPkF16F32 { .. }
            | LoweredInstr::GlobalLoadUbyte { .. }
            | LoweredInstr::CvtPkBf16F32 { .. }
            | LoweredInstr::Permlane32Swap { .. }
            | LoweredInstr::Permlane16Swap { .. }
            | LoweredInstr::BinOp { .. }
            | LoweredInstr::TernaryOp { .. }
            | LoweredInstr::Vop3BinOp { .. }
            | LoweredInstr::UnaryOp { .. }
            | LoweredInstr::LdexpF32 { .. }
            | LoweredInstr::Mov64 { .. }
            | LoweredInstr::ShiftAdd64 { .. }
            | LoweredInstr::ShiftRight64 { .. }
            | LoweredInstr::MbcntExec { .. }
            | LoweredInstr::Cmp { .. }
            | LoweredInstr::SdwaCmp { .. }
            | LoweredInstr::CndMask32 { .. }
            | LoweredInstr::CndMask32E64 { .. }
            | LoweredInstr::AccvgprWrite32 { .. }
            | LoweredInstr::AccvgprRead32 { .. }
            | LoweredInstr::AccvgprMov32 { .. }
            | LoweredInstr::FmaF32 { .. }
            | LoweredInstr::FmacF32 { .. }
            | LoweredInstr::DivFmasF32 { .. }
            | LoweredInstr::DivFixupF32 { .. }
            | LoweredInstr::CvtPkF8F32 { .. }
            | LoweredInstr::F64 { .. }
            | LoweredInstr::CvtToF64 { .. }
            | LoweredInstr::CvtFromF64 { .. }
            | LoweredInstr::PackedF32 { .. }
            | LoweredInstr::GlobalLoad { .. }
            | LoweredInstr::AtomicAddF32 { .. }
            | LoweredInstr::AtomicAddReturnU32 { .. }
            | LoweredInstr::BufferAtomicAdd { .. }
            | LoweredInstr::Swap32(..)
            | LoweredInstr::GlobalStore { .. }
            | LoweredInstr::ScratchLoad { .. }
            | LoweredInstr::ScratchStore { .. }
            | LoweredInstr::GlobalStoreHigh16 { .. }
            | LoweredInstr::GlobalLoadUshort { .. }
            | LoweredInstr::GlobalStoreShort { .. }
            | LoweredInstr::BufferLoad { .. }
            | LoweredInstr::BufferStore { .. } => self.execute_guarded(wave, instruction)?,
        }
        self.waves[wave].pc = next;
        Ok(())
    }

    /// Execute a value instruction. One that reads no workgroup-dependent location runs
    /// once; otherwise it runs once per workgroup from the same registers, and each location it
    /// writes keeps every workgroup's result.
    pub(super) fn execute_for_workgroups(
        &mut self,
        wave: WaveId,
        instruction: &LoweredInstr,
    ) -> Result<(), EvalError> {
        if !self.waves[wave].registers.has_varying() {
            return self.execute_value(wave, instruction);
        }

        // Execute once while rejecting workgroup-dependent reads; undo it if one occurs.
        let issued = self.waves[wave].lgkm_in_flight.len();
        let exec = self.waves[wave].exec;
        self.waves[wave].registers.begin_undoable();
        match self.execute_value(wave, instruction) {
            Err(EvalError::DependsOnWorkgroup) => {
                self.waves[wave].registers.undo_execution();
                self.waves[wave].lgkm_in_flight.truncate(issued);
                self.waves[wave].exec = exec;
            }
            result => {
                self.waves[wave].registers.commit();
                return result;
            }
        }

        self.execute_each_workgroup(wave, instruction)
    }

    /// Execute the data operation in each workgroup, retaining each result and counting a load
    /// only once. LDS instructions also use this path because their memory can differ even
    /// when the wave's registers agree.
    pub(super) fn execute_each_workgroup(
        &mut self,
        wave: WaveId,
        instruction: &LoweredInstr,
    ) -> Result<(), EvalError> {
        if self.workgroups == 1 {
            return self.execute_value(wave, instruction);
        }
        let mut results = Vec::with_capacity(self.workgroups);
        let exec = self.waves[wave].exec;
        let mut exec_written = None;
        for workgroup in 0..self.workgroups {
            let issued = self.waves[wave].lgkm_in_flight.len();
            self.waves[wave].registers.begin_workgroup(workgroup);
            self.global.select(Some(workgroup));
            self.lds.select(workgroup);
            // Each workgroup starts from the same EXEC, as it does from the same registers.
            self.waves[wave].exec = exec;
            let outcome = self.execute_value(wave, instruction);
            self.global.select(None);
            self.lds.select(0);
            let writes = self.waves[wave].registers.end_workgroup();
            if workgroup > 0 {
                self.waves[wave].lgkm_in_flight.truncate(issued);
            }
            outcome?;
            // The run keeps one EXEC, so every workgroup must leave the same lanes active.
            let written = self.waves[wave].exec;
            if *exec_written.get_or_insert(written) != written {
                return Err(EvalError::DependsOnWorkgroup);
            }
            results.push(writes);
        }
        self.waves[wave].registers.combine(&self.arena, results);
        Ok(())
    }

    /// Execute the data effects of an instruction; graph recording and DS completion
    /// tracking happen once in `execute_ds`, outside per-workgroup execution.
    fn execute_value(&mut self, wave: WaveId, instruction: &LoweredInstr) -> Result<(), EvalError> {
        match instruction {
            LoweredInstr::ScalarLoad { .. }
            | LoweredInstr::ScalarBufferLoad { .. }
            | LoweredInstr::MovRelative { .. }
            | LoweredInstr::MovScalar32 { .. }
            | LoweredInstr::MovScalar64 { .. }
            | LoweredInstr::ScalarUnary32 { .. }
            | LoweredInstr::ScalarBitCount64 { .. }
            | LoweredInstr::ScalarFindBit64 { .. }
            | LoweredInstr::ScalarBitSet32 { .. }
            | LoweredInstr::ScalarOp32 { .. }
            | LoweredInstr::ScalarOp64 { .. }
            | LoweredInstr::ExecOp64 { .. }
            | LoweredInstr::ShiftScalar64 { .. }
            | LoweredInstr::BfeI64Scalar { .. }
            | LoweredInstr::ScalarCmp { .. }
            | LoweredInstr::ScalarCmp64 { .. }
            | LoweredInstr::BitCmpScalar64 { .. }
            | LoweredInstr::ReadFirstLane { .. }
            | LoweredInstr::ReadLane { .. }
            | LoweredInstr::WriteLane { .. } => self.execute_scalar(wave, instruction),
            LoweredInstr::CmpE64 {
                op,
                dst,
                src0,
                src1,
            } => self.write_comparison(wave, *dst, |arena, registers, lane| {
                evaluate_cmp_e64(arena, registers, lane, *op, *src0, *src1)
            }),
            LoweredInstr::Cmp64 {
                op,
                signedness,
                dst,
                src0,
                src1,
            } => self.write_comparison(wave, *dst, |arena, registers, lane| {
                evaluate_cmp64(arena, registers, lane, *op, *signedness, *src0, *src1)
            }),
            LoweredInstr::CmpF64 {
                op,
                dst,
                src0,
                src1,
            } => self.write_comparison(wave, *dst, |arena, registers, lane| {
                evaluate_cmp_f64(arena, registers, lane, *op, *src0, *src1)
            }),
            LoweredInstr::Cmp { op, src0, src1 } => {
                self.write_comparison(wave, LaneMask::Vcc, |arena, registers, lane| {
                    evaluate_cmp(arena, registers, lane, *op, *src0, *src1)
                })
            }
            LoweredInstr::SdwaCmp { op, dst, srcs } => {
                self.write_comparison(wave, *dst, |arena, registers, lane| {
                    evaluate_sdwa_cmp(arena, registers, lane, *op, *srcs)
                })
            }
            LoweredInstr::Mad64 {
                signedness,
                dst,
                carry,
                src0,
                src1,
                src2,
            } => self.execute_mad64(wave, *signedness, *dst, *carry, *src0, *src1, *src2),
            // A matrix multiply runs in every lane, whatever EXEC holds (CDNA4 §7.1).
            LoweredInstr::Mfma16x16x4F32 {
                dst,
                src_a,
                src_b,
                src_c,
            } => execute_mfma_16x16x4_f32(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
            ),
            LoweredInstr::Mfma16x16x32F16 {
                dst,
                src_a,
                src_b,
                src_c,
            } => super::mfma::execute_mfma_16x16x32_f16(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
            ),
            LoweredInstr::Mfma16x16x32Bf16 {
                dst,
                src_a,
                src_b,
                src_c,
            } => execute_mfma_16x16x32_bf16(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
            ),
            LoweredInstr::Mfma16x16x128Fp8 {
                dst,
                src_a,
                src_b,
                src_c,
            } => execute_mfma_16x16x128_fp8(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
            ),
            LoweredInstr::Mfma16x16x16Bf16 {
                dst,
                src_a,
                src_b,
                src_c,
            } => execute_mfma_16x16x16_bf16(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
            ),
            LoweredInstr::Mfma16x16x32Fp8 {
                dst,
                src_a,
                src_b,
                src_c,
            } => execute_mfma_16x16x32_fp8(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
            ),
            LoweredInstr::MfmaScale16x16x128Fp8 {
                dst,
                src_a,
                src_b,
                src_c,
                scales,
                scale_bytes,
            } => execute_mfma_scale_16x16x128_fp8(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
                *scales,
                *scale_bytes,
            ),
            LoweredInstr::MfmaScale32x32x64Fp8 {
                dst,
                src_a,
                src_b,
                src_c,
                scales,
            } => execute_mfma_scale_32x32x64_fp8(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
                *scales,
            ),
            LoweredInstr::Mfma32x32x32I8 {
                dst,
                src_a,
                src_b,
                src_c,
            } => super::mfma::execute_mfma_i8(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
            ),
            LoweredInstr::Mfma32x32x8F16 {
                dst,
                src_a,
                src_b,
                src_c,
            } => execute_mfma_32x32_f16::<2, 4>(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
            ),
            LoweredInstr::Mfma32x32x16F16 {
                dst,
                src_a,
                src_b,
                src_c,
            } => execute_mfma_32x32_f16::<4, 8>(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
            ),
            LoweredInstr::Mfma32x32x64Fp8 {
                dst,
                src_a,
                src_b,
                src_c,
            } => execute_mfma_32x32x64_fp8(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
            ),
            LoweredInstr::Mfma32x32x16Bf16 {
                dst,
                src_a,
                src_b,
                src_c,
            } => execute_mfma_32x32x16_bf16(
                &mut self.arena,
                &mut self.waves[wave].registers,
                *dst,
                *src_a,
                *src_b,
                *src_c,
            ),
            LoweredInstr::Permlane32Swap { dst, src } => self.permlane_swap(wave, *dst, *src, 32),
            LoweredInstr::Permlane16Swap { dst, src } => self.permlane_swap(wave, *dst, *src, 16),
            LoweredInstr::DivScaleF32 { dst, scaled, src } => {
                let exec = self.waves[wave].exec;
                let registers = &mut self.waves[wave].registers;
                let mut values = Vec::new();
                for lane in active_lanes(exec) {
                    values.push((
                        lane,
                        registers.read_modified_src(&mut self.arena, lane, *src)?,
                    ));
                }
                for (lane, value) in values {
                    registers.write_vgpr(lane, *dst, value)?;
                }
                let clear = vec![self.arena.bool_val(false); 64];
                registers.write_lane_mask(&mut self.arena, *scaled, &clear)
            }
            LoweredInstr::Dpp {
                op,
                dst,
                src0,
                src1,
                control,
            } => self.execute_dpp(wave, *op, *dst, *src0, *src1, *control),
            LoweredInstr::CarryOp32 {
                op,
                dst,
                carry_out,
                src0,
                src1,
                carry_in,
            } => self.execute_carry_op(wave, *op, *dst, *carry_out, *src0, *src1, *carry_in),
            LoweredInstr::DsReadTr {
                dst,
                addr,
                offset,
                element,
            } => self.ds_read_tr(wave, *dst, *addr, *offset, *element),
            LoweredInstr::DsWrite { addr, accesses } => self.ds_write(wave, *addr, *accesses),
            LoweredInstr::DsWriteB16 {
                addr,
                offset,
                src,
                half,
            } => self.ds_write_b16(wave, *addr, *offset, *src, *half),
            LoweredInstr::DsAtomic {
                op,
                dst,
                addr,
                offset,
                src,
            } => self.execute_ds_atomic(wave, *op, *dst, *addr, *offset, *src),
            LoweredInstr::DsSwizzle { dst, src, pattern } => {
                self.execute_ds_swizzle(wave, *dst, *src, *pattern)
            }
            LoweredInstr::DsPermute {
                direction,
                dst,
                addr,
                src,
                offset,
            } => self.execute_ds_permute(wave, *direction, *dst, *addr, *src, *offset),
            // Only the active lanes run these instructions. An inactive lane keeps its registers
            // and accesses no memory (CDNA4 §3.3).
            LoweredInstr::BinOp { .. }
            | LoweredInstr::TernaryOp { .. }
            | LoweredInstr::Vop3BinOp { .. }
            | LoweredInstr::UnaryOp { .. }
            | LoweredInstr::LdexpF32 { .. }
            | LoweredInstr::Mov64 { .. }
            | LoweredInstr::ShiftAdd64 { .. }
            | LoweredInstr::ShiftRight64 { .. }
            | LoweredInstr::MbcntExec { .. }
            | LoweredInstr::CndMask32 { .. }
            | LoweredInstr::CndMask32E64 { .. }
            | LoweredInstr::SdwaWord { .. }
            | LoweredInstr::SdwaInt32 { .. }
            | LoweredInstr::AccvgprWrite32 { .. }
            | LoweredInstr::AccvgprRead32 { .. }
            | LoweredInstr::AccvgprMov32 { .. }
            | LoweredInstr::FmaF32 { .. }
            | LoweredInstr::FmacF32 { .. }
            | LoweredInstr::DivFmasF32 { .. }
            | LoweredInstr::DivFixupF32 { .. }
            | LoweredInstr::CvtPkF8F32 { .. }
            | LoweredInstr::F64 { .. }
            | LoweredInstr::CvtToF64 { .. }
            | LoweredInstr::CvtFromF64 { .. }
            | LoweredInstr::PackedF32 { .. }
            | LoweredInstr::GlobalLoad { .. }
            | LoweredInstr::AtomicAddF32 { .. }
            | LoweredInstr::AtomicAddReturnU32 { .. }
            | LoweredInstr::BufferAtomicAdd { .. }
            | LoweredInstr::Swap32(..)
            | LoweredInstr::GlobalStore { .. }
            | LoweredInstr::ScratchLoad { .. }
            | LoweredInstr::ScratchStore { .. }
            | LoweredInstr::GlobalStoreHigh16 { .. }
            | LoweredInstr::GlobalLoadUshort { .. }
            | LoweredInstr::GlobalStoreShort { .. }
            | LoweredInstr::BufferLoad { .. }
            | LoweredInstr::BufferStore { .. }
            | LoweredInstr::BufferLoadLds { .. }
            | LoweredInstr::Dot2F32F16 { .. }
            | LoweredInstr::FmaMix { .. }
            | LoweredInstr::MaxPkF16 { .. }
            | LoweredInstr::MaxF16 { .. }
            | LoweredInstr::SubBroadcastF16 { .. }
            | LoweredInstr::CvtF32F16 { .. }
            | LoweredInstr::CvtF16F32 { .. }
            | LoweredInstr::CvtF32Fp8 { .. }
            | LoweredInstr::CvtPkF32Fp8 { .. }
            | LoweredInstr::CvtPkRtzF16F32 { .. }
            | LoweredInstr::CvtPkF16F32 { .. }
            | LoweredInstr::GlobalLoadUbyte { .. }
            | LoweredInstr::CvtPkBf16F32 { .. }
            | LoweredInstr::DsRead { .. } => {
                for lane in active_lanes(self.waves[wave].exec) {
                    self.execute_lane(wave, lane, instruction)?;
                }
                Ok(())
            }
            // `step` executes control and wait instructions itself.
            LoweredInstr::SetGprIndex(_)
            | LoweredInstr::EndPgm
            | LoweredInstr::Barrier
            | LoweredInstr::Branch { .. }
            | LoweredInstr::CondBranch { .. }
            | LoweredInstr::WaitCnt { .. }
            | LoweredInstr::Nop => Err(EvalError::UnsupportedInstruction),
        }
    }

    /// `s_waitcnt lgkmcnt(outstanding)` at `pc`. DS instructions return in issue order, so all but
    /// the last `outstanding` completed. Scalar loads return in any order, so only a wait for 0
    /// completes them (CDNA3 ISA §4.4).
    pub(super) fn wait_lgkm(&mut self, wave: WaveId, pc: InstrId, outstanding: usize) {
        let state = &mut self.waves[wave];
        let is_ds = |instruction: &LgkmInFlight| matches!(instruction, LgkmInFlight::Ds { .. });
        let ds_in_flight = state.lgkm_in_flight.iter().filter(|i| is_ds(i)).count();
        let mut ds_completed = ds_in_flight.saturating_sub(outstanding);

        let mut ds_ops = Vec::new();
        for instruction in std::mem::take(&mut state.lgkm_in_flight) {
            match instruction {
                LgkmInFlight::Ds { op, dst, lanes } if ds_completed > 0 => {
                    ds_completed -= 1;
                    state.registers.finish_ds_load(&dst, lanes);
                    ds_ops.push(op);
                }
                LgkmInFlight::Scalar { dst } if outstanding == 0 => {
                    state.registers.finish_scalar_load(&dst);
                }
                pending => state.lgkm_in_flight.push_back(pending),
            }
        }
        self.record_lgkm_wait(wave, pc, outstanding, &ds_ops);
    }

    /// Whether a branch is taken, which must be alike in every workgroup. A condition that
    /// differs between workgroups is evaluated in each; differing outcomes are rejected.
    fn branch_taken_in_every_workgroup(
        &mut self,
        wave: WaveId,
        condition: BranchCondition,
    ) -> Result<bool, EvalError> {
        match self.branch_taken(wave, condition) {
            Err(EvalError::DependsOnWorkgroup) => {}
            result => return result,
        }
        let mut taken = None;
        for workgroup in 0..self.workgroups {
            self.waves[wave].registers.set_view(Some(workgroup));
            let outcome = self.branch_taken(wave, condition);
            self.waves[wave].registers.set_view(None);
            let outcome = outcome?;
            if *taken.get_or_insert(outcome) != outcome {
                return Err(EvalError::DependsOnWorkgroup);
            }
        }
        taken.ok_or(EvalError::DependsOnWorkgroup)
    }

    /// Whether `condition` holds for `wave`, with SCC and VCC read in the viewed workgroup.
    fn branch_taken(&self, wave: WaveId, condition: BranchCondition) -> Result<bool, EvalError> {
        let registers = &self.waves[wave].registers;
        match condition {
            BranchCondition::Scc0 => Ok(!registers.read_scc()?),
            BranchCondition::Scc1 => registers.read_scc(),
            BranchCondition::VccNz => Ok(registers.read_vcc_mask(&self.arena)? != 0),
            BranchCondition::VccZ => Ok(registers.read_vcc_mask(&self.arena)? == 0),
            BranchCondition::ExecZ => Ok(self.waves[wave].exec == 0),
            BranchCondition::ExecNz => Ok(self.waves[wave].exec != 0),
        }
    }

    /// Every active lane's result is computed before `dst` and `carry` are written, as either
    /// may overlap a source.
    #[allow(clippy::too_many_arguments)]
    fn execute_mad64(
        &mut self,
        wave: WaveId,
        signedness: Signedness,
        dst: [Vgpr; 2],
        carry: [Sgpr; 2],
        src0: Vop3Src,
        src1: Vop3Src,
        src2: Addend64,
    ) -> Result<(), EvalError> {
        let exec = self.waves[wave].exec;
        let registers = &mut self.waves[wave].registers;

        let mut results = Vec::with_capacity(64);
        for lane in active_lanes(exec) {
            let a = registers.read_src(&mut self.arena, lane, src0)?;
            let b = registers.read_src(&mut self.arena, lane, src1)?;
            let (addend_low, addend_high) = match src2 {
                Addend64::Vgprs([low, high]) => {
                    let low = registers.read_vgpr(&self.arena, lane, low)?;
                    let high = match registers.read_vgpr(&self.arena, lane, high) {
                        Err(EvalError::UninitializedVgpr { .. } | EvalError::Bf16Halves { .. }) => {
                            None
                        }
                        read => Some(read?),
                    };
                    (low, high)
                }
                Addend64::Inline(value) => {
                    let bits = value as u64;
                    let low = self.arena.int(i64::from(bits as u32));
                    let high = self.arena.int(i64::from((bits >> 32) as u32));
                    (low, Some(high))
                }
            };

            let word =
                |value| concrete_word(&self.arena, value).ok_or(EvalError::SymbolicWord { lane });
            let widen = |word: u32| match signedness {
                Signedness::Unsigned => i128::from(word),
                Signedness::Signed => i128::from(word as i32),
            };
            let product_plus_low =
                widen(word(a)?) * widen(word(b)?) + i128::from(word(addend_low)?);
            // The low result word depends on the low words alone, so a compiler may leave
            // another value, or none, in the addend's high register when it uses only the low word.
            let sum = addend_high
                .and_then(|high| concrete_word(&self.arena, high))
                .map(|high| product_plus_low + (widen(high) << 32));
            results.push((lane, product_plus_low as u32, sum));
        }

        // The carry mask is fully written, as VCC is: an inactive lane's bit stays clear
        // (CDNA4 §3.9). It is unknown if any active lane's carry is, and always for a signed op,
        // whose carry out Revolta does not model.
        let carries = match signedness {
            Signedness::Unsigned => results.iter().try_fold(0u64, |mask, (lane, _, sum)| {
                sum.map(|sum| mask | u64::from(sum >> 64 != 0) << lane)
            }),
            Signedness::Signed => None,
        };

        for (lane, low, sum) in results {
            let low = self.arena.int(i64::from(low));
            registers.write_vgpr(lane, dst[0], low)?;
            match sum {
                Some(sum) => {
                    let high = self.arena.int(i64::from((sum >> 32) as u32));
                    registers.write_vgpr(lane, dst[1], high)?;
                }
                None => registers.write_unknown_vgpr(lane, dst[1])?,
            }
        }
        match carries {
            Some(carries) => registers.write_sgpr_pair(&mut self.arena, carry, carries),
            None => registers.write_unknown_sgpr_pair(carry),
        }
    }

    /// Evaluate a comparison in every active lane before writing `dst`, which may overlap a
    /// source.
    fn write_comparison(
        &mut self,
        wave: WaveId,
        dst: LaneMask,
        evaluate: impl Fn(&mut ExprArena, &WaveRegisters, usize) -> Result<ExprId, EvalError>,
    ) -> Result<(), EvalError> {
        let exec = self.waves[wave].exec;
        let registers = &mut self.waves[wave].registers;
        let conditions = (0..64)
            .map(|lane| {
                if lane_bit(exec, lane) {
                    evaluate(&mut self.arena, registers, lane)
                } else {
                    // The mask is fully written: an inactive lane's bit is clear (CDNA4 §3.9).
                    Ok(self.arena.bool_val(false))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        registers.write_lane_mask(&mut self.arena, dst, &conditions)
    }

    /// Execute one instruction for an active lane of `wave` selected by the caller.
    pub(crate) fn execute_lane(
        &mut self,
        wave: WaveId,
        lane: usize,
        instruction: &LoweredInstr,
    ) -> Result<(), EvalError> {
        let exec = self.waves[wave].exec;
        let registers = &mut self.waves[wave].registers;
        if self.packed_signs
            && let Some(result) =
                super::signs::execute(&mut self.arena, registers, lane, instruction)
        {
            return result;
        }
        if let Some(result) = execute_bf16_pair_lane(&mut self.arena, registers, lane, instruction)
        {
            return result;
        }
        match instruction {
            LoweredInstr::SdwaWord { .. } => {
                execute_sdwa_lane(&mut self.arena, registers, lane, instruction)
            }
            LoweredInstr::SdwaInt32 { .. } => {
                execute_sdwa_int32_lane(&mut self.arena, registers, lane, instruction)
            }
            LoweredInstr::BinOp {
                op,
                dst,
                src0,
                src1,
            } => {
                let result = evaluate_bin_op(&mut self.arena, registers, lane, *op, *src0, *src1)?;
                registers.write_vgpr(lane, *dst, result)
            }
            LoweredInstr::Dot2F32F16 { dst, a, b, acc } => {
                let a = registers.f16_pair(lane, *a)?;
                let b = registers.f16_pair(lane, *b)?;
                let mut sum = registers.read_f32_src(&mut self.arena, lane, *acc)?;
                for (x, y) in a.into_iter().zip(b) {
                    sum = self.arena.fma(Type::Float(Width(32)), x, y, sum);
                }
                registers.write_vgpr(lane, *dst, sum)
            }
            LoweredInstr::FmaMix {
                dst,
                a,
                b,
                acc,
                halves,
                output,
            } => {
                let a = halves[0].select(registers.f16_pair(lane, *a)?);
                let b = halves[1].select(registers.f16_pair(lane, *b)?);
                let c = registers.read_f32_src(&mut self.arena, lane, *acc)?;
                let value = self.arena.fma(Type::Float(Width(32)), a, b, c);
                let Some(half) = output else {
                    return registers.write_vgpr(lane, *dst, value);
                };

                // Preserve the other half. Bits from an unrepresentable word must
                // stay undefined until another instruction overwrites them.
                let kept = match registers.read_vgpr_word(lane, *dst) {
                    Ok(Word::Bf16 { low, high }) => [low, high],
                    Ok(_) | Err(EvalError::UninitializedVgpr { .. }) => [self.arena.undefined(); 2],
                    Err(error) => return Err(error),
                };
                let word = match half {
                    WordHalf::Low => Word::Bf16 {
                        low: value,
                        high: kept[1],
                    },
                    WordHalf::High => Word::Bf16 {
                        low: kept[0],
                        high: value,
                    },
                };
                registers.write_vgpr_word(lane, *dst, word)
            }
            LoweredInstr::MaxPkF16 { dst, src, other } => {
                let [a, b] = registers.f16_pair(lane, *src)?;
                let [c, d] = match other {
                    Some(reg) => registers.f16_pair(lane, *reg)?,
                    None => [self.arena.real(Real::zero()); 2],
                };
                let low = self.arena.max(F16, a, c);
                let high = self.arena.max(F16, b, d);
                registers.write_vgpr_word(lane, *dst, Word::Bf16 { low, high })
            }
            LoweredInstr::MaxF16 { dst, a, b } => {
                let low = self.arena.max(
                    F16,
                    registers.f16_pair(lane, *a)?[0],
                    registers.f16_pair(lane, *b)?[0],
                );
                let high = self.arena.real(Real::zero());
                registers.write_vgpr_word(lane, *dst, Word::Bf16 { low, high })
            }
            LoweredInstr::SubBroadcastF16 { dst, pair, scalar } => {
                let value = registers.f16_pair(lane, *scalar)?[0];
                let [low, high] = registers
                    .f16_pair(lane, *pair)?
                    .map(|x| self.arena.sub(F16, x, value));
                registers.write_vgpr_word(lane, *dst, Word::Bf16 { low, high })
            }
            LoweredInstr::CvtF32F16 { dst, src, half } => {
                let value = half.select(registers.f16_pair(lane, src.src)?);
                let value = apply_modifiers(&mut self.arena, F16, value, src.abs, src.neg);
                registers.write_vgpr(lane, *dst, value)
            }
            LoweredInstr::CvtF16F32 { dst, src, half } => {
                let value = registers.read_modified_src(&mut self.arena, lane, *src)?;
                let (low, high) = match half {
                    WordHalf::Low => (value, self.arena.real(Real::zero())),
                    WordHalf::High => (registers.f16_pair(lane, *dst)?[0], value),
                };
                registers.write_vgpr_word(lane, *dst, Word::pack_f16(&mut self.arena, low, high))
            }
            LoweredInstr::GlobalLoadUbyte { dst, address } => {
                let start = registers.global_address(&self.arena, lane, *address)?;
                let Word::E4m3(bytes) = self.global.load_dword(start & !3, &mut self.arena)? else {
                    return Err(EvalError::UnsupportedInstruction);
                };
                let mut data = [self.arena.real(Real::zero()); 4];
                data[0] = bytes[(start & 3) as usize];
                registers.start_vector_load(
                    lane,
                    &[LaneReg::Vgpr(*dst)],
                    &[Word::E4m3(data)],
                    LoadCounter::Vm,
                )
            }
            LoweredInstr::CvtF32Fp8 { dst, src } => {
                let value = registers.fp8_element(&mut self.arena, lane, *src, 0)?;
                registers.write_vgpr(lane, *dst, value)
            }
            LoweredInstr::CvtPkF32Fp8 { dst, src, half } => {
                let i = match half {
                    WordHalf::Low => 0,
                    WordHalf::High => 2,
                };
                let a = registers.fp8_element(&mut self.arena, lane, *src, i)?;
                let b = registers.fp8_element(&mut self.arena, lane, *src, i + 1)?;
                registers.write_vgpr(lane, dst[0], a)?;
                registers.write_vgpr(lane, dst[1], b)
            }
            LoweredInstr::CvtPkRtzF16F32 { dst, srcs }
            | LoweredInstr::CvtPkF16F32 { dst, srcs } => {
                let low = registers.read_f32(&mut self.arena, lane, srcs[0])?;
                let high = registers.read_f32(&mut self.arena, lane, srcs[1])?;
                registers.write_vgpr_word(lane, *dst, Word::pack_f16(&mut self.arena, low, high))
            }
            LoweredInstr::CvtPkBf16F32 { dst, srcs } => {
                // A word that is no f32, such as the don't-care register a compiler packs into a
                // half it never reads (a lane mask included), gives an undefined half, an error
                // only if a result uses it.
                let mut half = |src| match registers.read_modified_src(&mut self.arena, lane, src) {
                    Err(
                        EvalError::InvalidFloatSgpr(_)
                        | EvalError::InvalidFloatVgpr { .. }
                        | EvalError::InvalidFloatConstant(_)
                        | EvalError::SymbolicSgpr(_),
                    ) => Ok(self.arena.undefined()),
                    read => read,
                };
                let low = half(srcs[0])?;
                let high = half(srcs[1])?;
                registers.write_vgpr_word(lane, *dst, Word::Bf16 { low, high })
            }
            LoweredInstr::BufferLoadLds { width, address } => {
                self.buffer_load_lds(wave, lane, *width, *address)
            }
            LoweredInstr::TernaryOp { op, dst, srcs } => {
                let result = evaluate_ternary_op(&mut self.arena, registers, lane, *op, *srcs)?;
                registers.write_vgpr(lane, *dst, result)
            }
            LoweredInstr::Vop3BinOp {
                op,
                dst,
                src0,
                src1,
            } => {
                let result =
                    evaluate_vop3_bin_op(&mut self.arena, registers, lane, *op, *src0, *src1)?;
                registers.write_vgpr(lane, *dst, result)
            }
            LoweredInstr::UnaryOp { op, dst, src } => {
                let result = evaluate_unary_op(&mut self.arena, registers, lane, *op, *src)?;
                registers.write_vgpr(lane, *dst, result)
            }
            LoweredInstr::LdexpF32 { dst, src0, src1 } => {
                let result = evaluate_ldexp_f32(&mut self.arena, registers, lane, *src0, *src1)?;
                registers.write_vgpr(lane, *dst, result)
            }
            LoweredInstr::Mov64 { dst, src } => {
                registers.move_words(&mut self.arena, lane, *dst, *src)
            }
            LoweredInstr::MbcntExec { half, dst, src } => {
                let base = registers.read_src(&mut self.arena, lane, *src)?;
                let base =
                    concrete_word(&self.arena, base).ok_or(EvalError::SymbolicWord { lane })?;

                let lower_active = exec & ((1 << lane) - 1);
                let count = base.wrapping_add(half.of(lower_active).count_ones());
                let count = self.arena.int(i64::from(count));
                registers.write_vgpr(lane, *dst, count)
            }
            LoweredInstr::ShiftRight64 {
                signedness,
                dst,
                src,
                shift,
            } => {
                let value = registers.read_concrete_pair(&mut self.arena, lane, *src)?;
                let shift = registers.read_src(&mut self.arena, lane, *shift)?;
                let shift =
                    concrete_word(&self.arena, shift).ok_or(EvalError::SymbolicWord { lane })? % 64;

                let result = match signedness {
                    Signedness::Unsigned => value >> shift,
                    Signedness::Signed => ((value as i64) >> shift) as u64,
                };
                registers.write_concrete_pair(&mut self.arena, lane, *dst, result)
            }
            LoweredInstr::ShiftAdd64 {
                dst,
                src,
                shift,
                addend,
            } => {
                let value = registers.read_concrete_pair(&mut self.arena, lane, *src)?;
                let shift = registers.read_src(&mut self.arena, lane, *shift)?;
                let shift =
                    concrete_word(&self.arena, shift).ok_or(EvalError::SymbolicWord { lane })?;
                let (shift, addend) = match addend {
                    Some(_) if shift > 4 => return Err(EvalError::UnsupportedInstruction),
                    Some(addend) => (
                        shift,
                        registers.read_concrete_pair(&mut self.arena, lane, *addend)?,
                    ),
                    None => (shift % 64, 0),
                };
                let result = (value << shift).wrapping_add(addend);
                registers.write_concrete_pair(&mut self.arena, lane, *dst, result)
            }
            LoweredInstr::F64 { dst, op } => {
                let result = evaluate_f64_op(&mut self.arena, registers, lane, *op)?;
                registers.write_f64(lane, *dst, result)
            }
            LoweredInstr::CvtToF64 { op, dst, src } => {
                let result = evaluate_cvt_to_f64(&mut self.arena, registers, lane, *op, *src)?;
                registers.write_f64(lane, *dst, result)
            }
            LoweredInstr::CvtFromF64 { op, dst, src } => {
                let result = evaluate_cvt_from_f64(&mut self.arena, registers, lane, *op, *src)?;
                registers.write_vgpr(lane, *dst, result)
            }
            LoweredInstr::CndMask32 { dst, src0, src1 } => {
                let result = evaluate_cndmask(&mut self.arena, registers, lane, *src0, *src1)?;
                registers.write_vgpr(lane, *dst, result)
            }
            LoweredInstr::CndMask32E64 {
                dst,
                src0,
                src1,
                mask,
            } => {
                let result =
                    evaluate_cndmask_e64(&mut self.arena, registers, lane, *src0, *src1, *mask)?;
                registers.write_vgpr(lane, *dst, result)
            }
            LoweredInstr::AccvgprWrite32 { dst, src } => {
                let dst = LaneReg::Agpr(*dst);
                if let Vop3Src::Vgpr(src) = *src {
                    return registers.copy_lane_reg(lane, dst, LaneReg::Vgpr(src));
                }
                let value = registers.read_src(&mut self.arena, lane, *src)?;
                registers.write_lane_reg(lane, dst, value)
            }
            LoweredInstr::AccvgprRead32 { dst, src } => {
                registers.copy_lane_reg(lane, LaneReg::Vgpr(*dst), LaneReg::Agpr(*src))
            }
            LoweredInstr::AccvgprMov32 { dst, src } => {
                registers.copy_lane_reg(lane, LaneReg::Agpr(*dst), LaneReg::Agpr(*src))
            }
            LoweredInstr::DivFmasF32 { dst, srcs } => {
                let vcc = registers.read_vcc(lane)?;
                if self.arena.as_bool(vcc) != Some(false) {
                    return Err(EvalError::UnsupportedInstruction);
                }
                let [a, b, c] = srcs;
                let a = registers.read_modified_src(&mut self.arena, lane, *a)?;
                let b = registers.read_modified_src(&mut self.arena, lane, *b)?;
                let c = registers.read_modified_src(&mut self.arena, lane, *c)?;
                let result = self.arena.fma(Type::Float(Width(32)), a, b, c);
                registers.write_vgpr(lane, *dst, result)
            }
            LoweredInstr::DivFixupF32 { dst, quotient } => {
                let value = registers.read_modified_src(&mut self.arena, lane, *quotient)?;
                registers.write_vgpr(lane, *dst, value)
            }
            LoweredInstr::FmaF32 {
                dst,
                src0,
                src1,
                src2,
            } => {
                let a = registers.read_modified_src(&mut self.arena, lane, *src0)?;
                let b = registers.read_modified_src(&mut self.arena, lane, *src1)?;
                let c = registers.read_modified_src(&mut self.arena, lane, *src2)?;
                let result = self.arena.fma(Type::Float(Width(32)), a, b, c);
                registers.write_vgpr(lane, *dst, result)
            }
            LoweredInstr::CvtPkF8F32 {
                format,
                dst,
                srcs,
                half,
            } => {
                let result = evaluate_cvt_pk_f8_f32(
                    &mut self.arena,
                    registers,
                    lane,
                    *format,
                    *dst,
                    *srcs,
                    *half,
                )?;
                registers.write_vgpr_word(lane, *dst, result)
            }
            LoweredInstr::FmacF32 { dst, src0, src1 } => {
                let a = registers.read_f32_src0(&mut self.arena, lane, *src0)?;
                let b = registers.read_f32(&mut self.arena, lane, *src1)?;
                let c = registers.read_f32(&mut self.arena, lane, *dst)?;
                let result = self.arena.fma(Type::Float(Width(32)), a, b, c);
                registers.write_vgpr(lane, *dst, result)
            }
            LoweredInstr::PackedF32 { dst, op } => {
                let [low, high] = evaluate_packed_f32(&mut self.arena, registers, lane, *op)?;
                registers.write_vgpr(lane, dst[0], low)?;
                registers.write_vgpr(lane, dst[1], high)
            }
            LoweredInstr::GlobalLoad { dst, address } => {
                registers.global_load(&mut self.arena, &self.global, lane, &dst.regs(), *address)
            }
            LoweredInstr::GlobalStoreHigh16 { src, address } => {
                let start = registers.global_address(&self.arena, lane, *address)?;
                let high = high_half(&mut self.arena, registers.read_lane_word(lane, *src)?)
                    .ok_or(EvalError::InvalidBf16Output { address: start })?;
                self.global.store_bf16(start, high)?;
                registers.count_vm_store(lane);
                Ok(())
            }
            LoweredInstr::GlobalLoadUshort { dst, address } => {
                let start = registers.global_address(&self.arena, lane, *address)?;
                let value = load_ushort(&self.global, &mut self.arena, lane, start)?;
                registers.start_vector_load(lane, &[*dst], &[value], LoadCounter::Vm)
            }
            LoweredInstr::GlobalStoreShort { src, address } => {
                let start = registers.global_address(&self.arena, lane, *address)?;
                let [low, _] = registers
                    .read_lane_word(lane, *src)?
                    .bf16_halves(&mut self.arena)
                    .ok_or(EvalError::InvalidBf16Output { address: start })?;
                self.global.store_bf16(start, low)?;
                registers.count_vm_store(lane);
                Ok(())
            }
            LoweredInstr::ScratchLoad { dst, offset } => {
                registers.scratch_load(lane, &dst.regs(), *offset)
            }
            LoweredInstr::ScratchStore { src, offset } => {
                registers.scratch_store(lane, &src.regs(), *offset)?;
                registers.count_vm_store(lane);
                Ok(())
            }
            LoweredInstr::Swap32(a, b) => {
                let left = registers.read_vgpr_word(lane, *a)?;
                let right = registers.read_vgpr_word(lane, *b)?;
                registers.write_vgpr_word(lane, *a, right)?;
                registers.write_vgpr_word(lane, *b, left)
            }
            LoweredInstr::AtomicAddF32 { src, address } => {
                let start = registers.global_address(&self.arena, lane, *address)?;
                let value = registers.read_f32(&mut self.arena, lane, *src)?;
                self.global.atomic_add_f32(&mut self.arena, start, value)?;
                registers.count_vm_store(lane);
                Ok(())
            }
            LoweredInstr::AtomicAddReturnU32 { dst, address, src } => {
                let start = registers.global_address(&self.arena, lane, *address)?;
                let addend = registers.read_vgpr(&self.arena, lane, *src)?;
                let addend =
                    concrete_word(&self.arena, addend).ok_or(EvalError::SymbolicWord { lane })?;
                let previous = self.global.atomic_add_u32(start, addend)?;
                let previous = Word::Value(self.arena.int(i64::from(previous)));
                registers.start_vector_load(
                    lane,
                    &[LaneReg::Vgpr(*dst)],
                    &[previous],
                    LoadCounter::Vm,
                )
            }
            LoweredInstr::BufferAtomicAdd { data, address } => {
                self.buffer_atomic_add(wave, lane, *address, *data)?;
                self.waves[wave].registers.count_vm_store(lane);
                Ok(())
            }
            LoweredInstr::GlobalStore { src, address } => {
                registers.global_store(
                    &mut self.arena,
                    &mut self.global,
                    lane,
                    &src.regs(),
                    *address,
                )?;
                registers.count_vm_store(lane);
                Ok(())
            }
            LoweredInstr::BufferLoad {
                dst: BufferLoadDst::Ushort(dst),
                address,
            } => self.buffer_load_ushort(wave, lane, *address, *dst),
            LoweredInstr::BufferLoad { dst, address } => {
                self.buffer_load(wave, lane, *address, &dst.regs())
            }
            LoweredInstr::BufferStore { src, address } => {
                match src {
                    crate::ir::BufferStoreSrc::Short(reg) => {
                        self.buffer_store_short(wave, lane, *address, *reg)?
                    }
                    _ => self.buffer_store(wave, lane, *address, &src.regs())?,
                }
                self.waves[wave].registers.count_vm_store(lane);
                Ok(())
            }
            LoweredInstr::DsRead { addr, accesses } => self.ds_read(wave, lane, *addr, *accesses),
            _ => Err(EvalError::UnsupportedInstruction),
        }
    }

    /// `lane`'s byte address: its address VGPR plus `offset` modulo 2^32, as compilers fold
    /// offsets onto negative bases.
    pub(super) fn lds_address(
        &self,
        wave: WaveId,
        lane: usize,
        address_reg: Vgpr,
        offset: u32,
    ) -> Result<u64, EvalError> {
        let registers = &self.waves[wave].registers;
        let base = registers.read_concrete_address_vgpr(&self.arena, lane, address_reg)?;
        Ok(u64::from(base.wrapping_add(offset)))
    }

    /// Store every active lane's accesses, lane after lane and each lane's in order. Two lanes
    /// storing one word in one instruction land in no specified order, so that is a race unless
    /// they store the same value (Triton's reductions store a uniform value from every lane).
    pub(super) fn ds_write(
        &mut self,
        wave: WaveId,
        address_reg: Vgpr,
        accesses: LdsAccesses<DsWriteData>,
    ) -> Result<(), EvalError> {
        let pc = self.waves[wave].pc;
        let mut writers: BTreeMap<u32, (LdsLaneAccess, Word)> = BTreeMap::new();
        for lane in active_lanes(self.waves[wave].exec) {
            let access = LdsLaneAccess { wave, lane, pc };
            for (offset, data) in accesses.accesses() {
                let start_address = self.lds_address(wave, lane, address_reg, offset)?;
                let registers = &self.waves[wave].registers;
                let mut values = Vec::new();
                for source_reg in data.regs() {
                    let value = registers.read_lane_word(lane, source_reg)?;
                    values.push(value);
                }
                let addresses = self
                    .lds
                    .word_addresses(start_address, values.len() as u32)?;
                for (address, &value) in addresses.into_iter().zip(&values) {
                    if let Some((earlier, stored)) = writers.insert(address, (access, value))
                        && earlier.lane != lane
                        && !same_word(&self.arena, stored, value)
                    {
                        let race = LdsRace {
                            address,
                            earlier,
                            later: access,
                        };
                        return Err(EvalError::LdsRace(race));
                    }
                }
                self.lds.write(start_address, &values)?;
            }
        }
        Ok(())
    }

    /// Each active lane's `half` of `src` replaces one half of an LDS word; an unwritten
    /// word's other half is undefined. Two lanes storing one half race, as in `ds_write`, unless
    /// they store the same value.
    pub(super) fn ds_write_b16(
        &mut self,
        wave: WaveId,
        address_reg: Vgpr,
        offset: u16,
        src: LaneReg,
        half: WordHalf,
    ) -> Result<(), EvalError> {
        let pc = self.waves[wave].pc;
        let mut writers: BTreeMap<u64, (LdsLaneAccess, ExprId)> = BTreeMap::new();
        for lane in active_lanes(self.waves[wave].exec) {
            let access = LdsLaneAccess { wave, lane, pc };
            let address = self.lds_address(wave, lane, address_reg, u32::from(offset))?;
            let value = self.stored_half(wave, lane, src, half)?;
            if let Some((earlier, stored)) = writers.insert(address, (access, value))
                && earlier.lane != lane
                && !same_value(&self.arena, stored, value)
            {
                let address = address as u32;
                return Err(EvalError::LdsRace(LdsRace {
                    address,
                    earlier,
                    later: access,
                }));
            }
            self.lds.write_bf16(&mut self.arena, address, value)?;
        }
        Ok(())
    }

    /// The bf16 `half` of `lane`'s `src` that a 16-bit LDS store writes.
    pub(super) fn stored_half(
        &mut self,
        wave: WaveId,
        lane: usize,
        src: LaneReg,
        half: WordHalf,
    ) -> Result<ExprId, EvalError> {
        let word = self.waves[wave].registers.read_lane_word(lane, src)?;
        match half {
            WordHalf::Low => word.bf16_halves(&mut self.arena).map(|[low, _]| low),
            WordHalf::High => high_half(&mut self.arena, word),
        }
        .ok_or(EvalError::NotBf16 { lane })
    }

    /// Load every access's words, pending until `lgkmcnt` establishes the read's completion.
    pub(super) fn ds_read(
        &mut self,
        wave: WaveId,
        lane: usize,
        address_reg: Vgpr,
        accesses: LdsAccesses<DsReadDst>,
    ) -> Result<(), EvalError> {
        let mut destinations = Vec::new();
        let mut values = Vec::new();

        for (offset, destination) in accesses.accesses() {
            let start_address = self.lds_address(wave, lane, address_reg, offset)?;
            let destination_regs = destination.regs();
            let word_count = destination_regs.len() as u32;
            let loaded_values = self.lds.read(start_address, word_count)?;

            destinations.extend(destination_regs);
            values.extend(loaded_values);
        }

        self.waves[wave].registers.start_vector_load(
            lane,
            &destinations,
            &values,
            LoadCounter::Lgkm,
        )
    }

    /// `ds_read_b64_tr_b8` and `ds_read_b64_tr_b16`: each lane receives eight bytes of
    /// `element`s, transposed within its group of 16 lanes, as two words in `dst`. The lane
    /// mapping is that of Triton's and FlyDSL's CDNA4 backends; the ISA requires every lane active.
    fn ds_read_tr(
        &mut self,
        wave: WaveId,
        dst: LaneRegs<2>,
        addr: Vgpr,
        offset: u16,
        element: TransposeElement,
    ) -> Result<(), EvalError> {
        if self.waves[wave].exec != u64::MAX {
            return Err(EvalError::InactiveLanes);
        }
        let addresses = (0..64)
            .map(|lane| self.lds_address(wave, lane, addr, u32::from(offset)))
            .collect::<Result<Vec<_>, _>>()?;

        let mut loaded = Vec::with_capacity(64);
        for lane in 0..64 {
            let address = |e: usize| {
                let (source, byte) = transpose_source(element, lane, e);
                addresses[source] + byte
            };
            let words = match element {
                TransposeElement::B8 => {
                    let mut bytes = [self.arena.undefined(); 8];
                    for (e, byte) in bytes.iter_mut().enumerate() {
                        *byte = self.lds.read_e4m3(&mut self.arena, address(e), lane)?;
                    }
                    let [low, high] =
                        [0, 4].map(|first| Word::E4m3(std::array::from_fn(|i| bytes[first + i])));
                    [low, high]
                }
                TransposeElement::B16 => {
                    let mut halves = [self.arena.undefined(); 4];
                    for (e, half) in halves.iter_mut().enumerate() {
                        *half = self.lds.read_bf16(&mut self.arena, address(e), lane)?;
                    }
                    [
                        Word::Bf16 {
                            low: halves[0],
                            high: halves[1],
                        },
                        Word::Bf16 {
                            low: halves[2],
                            high: halves[3],
                        },
                    ]
                }
            };
            loaded.push(words);
        }

        let registers = &mut self.waves[wave].registers;
        for (lane, words) in loaded.into_iter().enumerate() {
            registers.start_vector_load(lane, &dst.regs(), &words, LoadCounter::Lgkm)?;
        }
        Ok(())
    }

    /// Every lane's sources and carry in are read before `dst` or `carry_out` is written, since
    /// either may overlap a source.
    #[allow(clippy::too_many_arguments)]
    fn execute_carry_op(
        &mut self,
        wave: WaveId,
        op: CarryOp,
        dst: Vgpr,
        carry_out: LaneMask,
        src0: Vop3Src,
        src1: Vop3Src,
        carry_in: Option<LaneMask>,
    ) -> Result<(), EvalError> {
        let exec = self.waves[wave].exec;
        let registers = &mut self.waves[wave].registers;
        let mut results = Vec::with_capacity(64);
        for lane in active_lanes(exec) {
            let a = registers.read_src(&mut self.arena, lane, src0)?;
            let b = registers.read_src(&mut self.arena, lane, src1)?;
            let word =
                |value| concrete_word(&self.arena, value).ok_or(EvalError::SymbolicWord { lane });
            let (a, b) = (word(a)?, word(b)?);
            let carry = match carry_in {
                Some(mask) => {
                    let condition = registers.read_lane_condition(&mut self.arena, lane, mask)?;
                    self.arena
                        .as_bool(condition)
                        .ok_or(EvalError::SymbolicWord { lane })?
                }
                None => false,
            };
            results.push((lane, op.apply(a, b, carry)));
        }
        let mut carries = vec![self.arena.bool_val(false); 64];
        for &(lane, (value, carry)) in &results {
            let value = self.arena.int(i64::from(value));
            registers.write_vgpr(lane, dst, value)?;
            carries[lane] = self.arena.bool_val(carry);
        }
        registers.write_lane_mask(&mut self.arena, carry_out, &carries)
    }

    /// A source lane that is out of range or inactive gives 0 under `bound_ctrl:1`, else its
    /// reader keeps its destination (CDNA4 ISA §6.3.6).
    fn execute_dpp(
        &mut self,
        wave: WaveId,
        op: DppOp,
        dst: Vgpr,
        src0: ModifiedSrc<Vgpr>,
        src1: ModifiedSrc,
        control: DppControl,
    ) -> Result<(), EvalError> {
        let exec = self.waves[wave].exec;
        let active = |lane: usize| exec >> lane & 1 == 1;
        let registers = &self.waves[wave].registers;
        let mut results = Vec::new();
        for lane in (0..64).filter(|&lane| active(lane) && control.writes(lane)) {
            let source = control
                .select
                .source_lane(lane)
                .filter(|&source| active(source));
            let word = match (source, control.bound) {
                (Some(source), _) => registers.read_vgpr_word(source, src0.src)?,
                (None, DppBound::Zero) => Word::Value(self.arena.int(0)),
                (None, DppBound::Keep) => continue,
            };
            let result = evaluate_dpp_lane(&mut self.arena, registers, lane, op, word, src0, src1)?;
            results.push((lane, result));
        }
        let registers = &mut self.waves[wave].registers;
        for (lane, word) in results {
            registers.write_vgpr_word(lane, dst, word)?;
        }
        Ok(())
    }

    /// Swap each odd group of `width` lanes of `dst` with the even group of `src` before it.
    /// Only active lanes write. What an active lane reads from an inactive partner depends on
    /// the fetch-inactive and bound-control bits, so that exchange is rejected.
    fn permlane_swap(
        &mut self,
        wave: WaveId,
        dst: Vgpr,
        src: Vgpr,
        width: usize,
    ) -> Result<(), EvalError> {
        let exec = self.waves[wave].exec;
        if let Some(lane) = active_lanes(exec).find(|&lane| !lane_bit(exec, lane ^ width)) {
            return Err(EvalError::InactiveSwapPartner {
                lane,
                partner: lane ^ width,
            });
        }

        let registers = &mut self.waves[wave].registers;
        let mut moves = Vec::with_capacity(64);
        for lane in active_lanes(exec) {
            if (lane / width).is_multiple_of(2) {
                moves.push((lane, src, registers.read_vgpr_word(lane + width, dst)?));
            } else {
                moves.push((lane, dst, registers.read_vgpr_word(lane - width, src)?));
            }
        }
        for (lane, reg, word) in moves {
            registers.write_vgpr_word(lane, reg, word)?;
        }
        Ok(())
    }

    /// End a run over a whole grid, keeping each workgroup's outputs and their conflicts.
    pub(crate) fn finish_grid(self, terminal: revolta_graph::Terminal) -> GridRun {
        let outputs = self.global.workgroup_outputs(&self.arena);
        let conflicts = self.global.conflicts(&self.arena);
        GridRun {
            graph: self.graph.finish(terminal),
            arena: self.arena,
            outputs,
            conflicts,
        }
    }

    /// The event graph and output elements, together with the arena holding their expressions.
    pub(crate) fn finish(self, terminal: revolta_graph::Terminal) -> (EventGraph, FullOutputs) {
        (
            self.graph.finish(terminal),
            self.global.into_outputs(self.arena),
        )
    }
}

/// The lane whose address supplies element `e` of `lane` in a transposing read, and the
/// element's byte offset there. With `n` elements in a lane's eight bytes, it is lane
/// `16 / n * e + (lane % 16) / n` of `lane`'s group of 16, at its `lane % n`th element.
fn transpose_source(element: TransposeElement, lane: usize, e: usize) -> (usize, u64) {
    let (per_lane, bytes) = match element {
        TransposeElement::B8 => (8, 1),
        TransposeElement::B16 => (4, 2),
    };
    let source = 16 * (lane / 16) + 16 / per_lane * e + (lane % 16) / per_lane;
    (source, (bytes * (lane % per_lane)) as u64)
}

/// A word's high half as a bf16 real: a pair's, a concrete word's bits, a word select's per
/// branch, or a symbolic f32's, which this model takes exactly, as it takes
/// `v_cvt_pk_bf16_f32`'s rounding.
pub(super) fn high_half(arena: &mut ExprArena, word: Word) -> Option<ExprId> {
    match word {
        Word::I8(_) | Word::I32Dot { .. } | Word::Signs(_) | Word::E4m3(_) => None,
        Word::Bf16 { high, .. } => Some(high),
        Word::Value(value) => match word_select(arena, value) {
            Some((condition, then, otherwise)) => {
                let then = high_half(arena, Word::Value(then))?;
                let otherwise = high_half(arena, Word::Value(otherwise))?;
                Some(arena.select(Type::Float(Width(16)), condition, then, otherwise))
            }
            None if concrete_word(arena, value).is_none() => Some(value),
            None => word.bf16_halves(arena).map(|[_, high]| high),
        },
    }
}
