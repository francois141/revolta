//! DS instructions as the LDS performs them for one wave: issued in order into the wave's
//! `lgkmcnt` queue, which `Interpreter::wait_lgkm` completes. Their data moves at issue; a read's
//! or lane exchange's destinations stay pending until it completes.

use crate::ir::{
    BufferAddress, BufferLdsWidth, InstrId, LaneReg, LdsAtomicOp, LoweredInstr, PermuteDirection,
    SwizzlePattern, Vgpr,
};

use super::arithm::bin_op_values;
use super::wave::{LgkmInFlight, LoadCounter, WaveId, active_lanes, lane_bit};
use super::word::Word;
use super::{EvalError, Interpreter};

impl Interpreter<'_> {
    /// Issue the DS instruction at `pc` for the active lanes of `wave`, in flight until a wait
    /// completes it. Its words enter the event graph before any lane runs, so an access the run
    /// rejects still appears in the graph.
    pub(super) fn execute_ds(
        &mut self,
        wave: WaveId,
        pc: InstrId,
        instruction: &LoweredInstr,
    ) -> Result<(), EvalError> {
        let op = self.record_ds_issue(wave, pc, instruction)?;
        self.execute_each_workgroup(wave, instruction)?;
        let dst = match instruction {
            LoweredInstr::DsPermute { dst, .. } | LoweredInstr::DsSwizzle { dst, .. } => {
                vec![*dst]
            }
            LoweredInstr::DsRead { accesses, .. } => accesses
                .accesses()
                .into_iter()
                .flat_map(|(_, destination)| destination.regs())
                .collect(),
            LoweredInstr::DsReadTr { dst, .. } => dst.regs().to_vec(),
            LoweredInstr::DsAtomic { dst, .. } => dst.map(LaneReg::Vgpr).into_iter().collect(),
            LoweredInstr::DsWrite { .. } | LoweredInstr::DsWriteB16 { .. } => Vec::new(),
            _ => unreachable!("only DS instructions are issued to the LDS"),
        };
        let lanes = self.waves[wave].exec;
        self.waves[wave]
            .lgkm_in_flight
            .push_back(LgkmInFlight::Ds { op, dst, lanes });
        Ok(())
    }

    /// Gather or scatter register values across the wave's active lanes, pending until an LGKM
    /// wait completes the exchange.
    pub(super) fn execute_ds_permute(
        &mut self,
        wave: WaveId,
        direction: PermuteDirection,
        dst: LaneReg,
        addr: Vgpr,
        src: LaneReg,
        offset: u16,
    ) -> Result<(), EvalError> {
        let exec = self.waves[wave].exec;
        let registers = &mut self.waves[wave].registers;
        let mut values = Vec::with_capacity(64);

        // CDNA4 §12.12: bits [7:2] of the address select a lane; no LDS memory is accessed.
        let mut selected = Vec::with_capacity(64);
        for lane in active_lanes(exec) {
            let address = registers.read_concrete_address_vgpr(&self.arena, lane, addr)?;
            selected.push((
                lane,
                ((address.wrapping_add(u32::from(offset)) >> 2) & 63) as usize,
            ));
        }

        // Read every source before changing destinations, which may overlap `addr` or `src`.
        match direction {
            // EXEC applies to the source read as well: an inactive source lane delivers 0.
            PermuteDirection::Backward => {
                for (lane, source_lane) in selected {
                    let value = if lane_bit(exec, source_lane) {
                        registers.read_lane_word(source_lane, src)?
                    } else {
                        Word::Value(self.arena.int(0))
                    };
                    values.push((lane, value));
                }
            }
            // A lane no active lane writes receives 0; of several writers the highest lane wins.
            PermuteDirection::Forward => {
                let mut pushed = vec![None; 64];
                for (lane, target_lane) in selected {
                    pushed[target_lane] = Some(registers.read_lane_word(lane, src)?);
                }
                for lane in active_lanes(exec) {
                    let value = pushed[lane].unwrap_or_else(|| Word::Value(self.arena.int(0)));
                    values.push((lane, value));
                }
            }
        }

        for (lane, value) in values {
            registers.start_vector_load(lane, &[dst], &[value], LoadCounter::Lgkm)?;
        }
        Ok(())
    }

    /// Update each active lane's LDS word in lane order. The event graph rejects a result that
    /// another order of the atomics could change.
    pub(super) fn execute_ds_atomic(
        &mut self,
        wave: WaveId,
        op: LdsAtomicOp,
        dst: Option<Vgpr>,
        addr: Vgpr,
        offset: u16,
        src: Vgpr,
    ) -> Result<(), EvalError> {
        for lane in active_lanes(self.waves[wave].exec) {
            let address = self.lds_address(wave, lane, addr, u32::from(offset))?;
            let previous = self.lds.read(address, 1)?[0];
            let word = previous
                .value(&self.arena)
                .ok_or(EvalError::SymbolicWord { lane })?;

            let registers = &mut self.waves[wave].registers;
            let data = registers.read_vgpr(&self.arena, lane, src)?;
            let updated = bin_op_values(&mut self.arena, lane, op.bin_op(), word, data)?;
            self.lds.write(address, &[Word::Value(updated)])?;

            if let Some(dst) = dst {
                let dst = [LaneReg::Vgpr(dst)];
                registers.start_vector_load(lane, &dst, &[previous], LoadCounter::Lgkm)?;
            }
        }
        Ok(())
    }

    /// `ds_swizzle_b32`, pending as `ds_bpermute_b32` is; an inactive source lane delivers 0
    /// there too.
    pub(super) fn execute_ds_swizzle(
        &mut self,
        wave: WaveId,
        dst: LaneReg,
        src: Vgpr,
        pattern: SwizzlePattern,
    ) -> Result<(), EvalError> {
        let exec = self.waves[wave].exec;
        let registers = &mut self.waves[wave].registers;
        let mut values = Vec::with_capacity(64);
        for lane in active_lanes(exec) {
            let source_lane = pattern.source_lane(lane);
            let value = if lane_bit(exec, source_lane) {
                registers.read_vgpr_word(source_lane, src)?
            } else {
                Word::Value(self.arena.int(0))
            };
            values.push((lane, value));
        }
        for (lane, value) in values {
            registers.start_vector_load(lane, &[dst], &[value], LoadCounter::Lgkm)?;
        }
        Ok(())
    }

    /// Issue a buffer load to LDS for the active lanes of `wave`: its LDS words enter the event
    /// graph, then each workgroup's data lands at issue, and each lane counts it under `vmcnt`.
    pub(super) fn execute_buffer_load_lds(
        &mut self,
        wave: WaveId,
        pc: InstrId,
        width: BufferLdsWidth,
        address: BufferAddress,
    ) -> Result<(), EvalError> {
        let instruction = LoweredInstr::BufferLoadLds { width, address };
        self.execute_each_workgroup(wave, &instruction)?;
        // The graph records the first workgroup's words, as it does for DS writes.
        self.lds.select(0);
        let exec = self.waves[wave].exec;
        let mut writes = Vec::new();
        for lane in active_lanes(exec) {
            let start = self.lds_load_address(wave, lane, width, address.imm_offset)?;
            let addresses = self.lds.word_addresses(start, width.words())?;
            let words = self.lds.read(start, width.words())?;
            writes.extend(
                addresses
                    .into_iter()
                    .zip(words.into_iter().map(Word::stored)),
            );
        }
        let op = self.record_lds_load_issue(wave, pc, writes);
        for lane in active_lanes(exec) {
            self.waves[wave].registers.start_lds_load(lane, op);
        }
        Ok(())
    }
}
