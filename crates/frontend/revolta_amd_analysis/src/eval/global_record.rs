//! Global-memory effects collected before an instruction can overwrite its address registers.

use std::collections::BTreeMap;

use revolta_graph::{
    AsyncOpId, Effect, Footprint, OrdinaryAccess, ProgramPoint, Space, StoredValue, ThreadIdx,
    Value,
};

use crate::ir::{BufferLoadDst, BufferStoreSrc, InstrId, LaneReg, LoweredInstr, ScalarLoadDst};

use super::buffer::BufferRange;
use super::declarations::VM_COUNTER;
use super::global::GlobalRace;
use super::global_value::StoreValues;
use super::interp::high_half;
use super::wave::{LgkmInFlight, WaveId, active_lanes};
use super::{EvalError, Interpreter};

fn access(address: u64, width: u32, effect: Effect) -> OrdinaryAccess {
    OrdinaryAccess {
        space: Space::Global,
        footprint: Footprint::Bytes {
            addr: address,
            width,
        },
        effect,
    }
}

fn scalar_words(dst: ScalarLoadDst) -> u32 {
    match dst {
        ScalarLoadDst::Dword(_) => 1,
        ScalarLoadDst::Dwordx2(_) => 2,
        ScalarLoadDst::Dwordx4(_) => 4,
        ScalarLoadDst::Dwordx8(_) => 8,
        ScalarLoadDst::Dwordx16(_) => 16,
    }
}

impl Interpreter<'_> {
    pub(super) fn execute_global(
        &mut self,
        wave: WaveId,
        pc: InstrId,
        instruction: &LoweredInstr,
    ) -> Result<(), EvalError> {
        let effects = self.global_effects(wave, pc, instruction)?;
        if effects.is_empty() {
            return self.execute_for_workgroups(wave, instruction);
        }

        let issuer = ThreadIdx(wave.0);
        let point = ProgramPoint(pc.0);
        if matches!(instruction, LoweredInstr::ScalarLoad { .. }) {
            let op = self
                .graph
                .async_issue(issuer, point, "scalar memory", "scalar_memory");
            for effect in effects {
                self.graph.ordinary_async_effect(op, issuer, effect);
            }

            self.execute_for_workgroups(wave, instruction)?;
            let Some(LgkmInFlight::Scalar { op: recorded, .. }) =
                self.waves[wave].lgkm_in_flight.back_mut()
            else {
                unreachable!("a scalar load counted one LGKM operation");
            };
            *recorded = Some(op);
        } else {
            let op = self
                .graph
                .async_issue(issuer, point, "vector memory", "vector_memory");
            for effect in effects {
                self.record_vm_effect(op, wave, effect);
            }

            self.execute_for_workgroups(wave, instruction)?;
            let lanes = self.waves[wave].exec;
            self.waves[wave].registers.attach_vm_op(lanes, op);
        }
        Ok(())
    }

    pub(super) fn record_vm_effect(&mut self, op: AsyncOpId, wave: WaveId, effect: OrdinaryAccess) {
        let event = self
            .graph
            .ordinary_async_effect(op, ThreadIdx(wave.0), effect);
        self.graph.annotate(event, VM_COUNTER, Value::text("vmcnt"));
    }

    fn global_access_start(
        &self,
        wave: WaveId,
        lane: usize,
        instruction: &LoweredInstr,
        bytes: u64,
    ) -> Result<Option<u64>, EvalError> {
        let start = match instruction {
            LoweredInstr::ScalarLoad { base, offset, .. } => {
                let address = self.scalar_load_address(wave, *base, *offset)?;
                if self.kernarg.contains(address) {
                    return Ok(None);
                }
                address
            }
            LoweredInstr::GlobalLoad { address, .. }
            | LoweredInstr::GlobalLoadUshort { address, .. }
            | LoweredInstr::GlobalStore { address, .. }
            | LoweredInstr::GlobalStoreShort { address, .. }
            | LoweredInstr::GlobalStoreHigh16 { address, .. } => self.waves[wave]
                .registers
                .global_address(&self.arena, lane, *address)?,
            LoweredInstr::BufferLoad { address, .. }
            | LoweredInstr::BufferStore { address, .. }
            | LoweredInstr::BufferLoadLds { address, .. } => {
                match self.buffer_byte_range(wave, lane, *address, bytes)? {
                    BufferRange::Inside(start) => start,
                    BufferRange::Outside => return Ok(None),
                }
            }
            _ => unreachable!("only global-memory instructions have global effects"),
        };

        // Graph footprints require a representable exclusive byte end.
        start.checked_add(bytes).ok_or(EvalError::AddressOverflow)?;
        Ok(Some(start))
    }

    /// Each workgroup's global footprints share the common wave control flow and waits.
    pub(super) fn global_effects(
        &mut self,
        wave: WaveId,
        pc: InstrId,
        instruction: &LoweredInstr,
    ) -> Result<Vec<OrdinaryAccess>, EvalError> {
        let (width, sources) = match instruction {
            LoweredInstr::ScalarLoad { dst, .. } => (4 * scalar_words(*dst), Vec::new()),
            LoweredInstr::GlobalLoad { dst, .. } => (4 * dst.regs().len() as u32, Vec::new()),
            LoweredInstr::GlobalLoadUshort { .. } => (2, Vec::new()),
            LoweredInstr::GlobalStore { src, .. } => (4, src.regs()),
            LoweredInstr::GlobalStoreShort { src, .. }
            | LoweredInstr::GlobalStoreHigh16 { src, .. } => (2, vec![*src]),
            LoweredInstr::BufferLoad {
                dst: BufferLoadDst::Ushort(_),
                ..
            } => (2, Vec::new()),
            LoweredInstr::BufferLoad { dst, .. } => (4 * dst.regs().len() as u32, Vec::new()),
            LoweredInstr::BufferStore {
                src: BufferStoreSrc::Short(reg),
                ..
            } => (2, vec![*reg]),
            LoweredInstr::BufferStore { src, .. } => (4, src.regs()),
            LoweredInstr::BufferLoadLds { width, .. } => (4 * width.words(), Vec::new()),
            _ => unreachable!("only global-memory instructions have global effects"),
        };

        if !matches!(instruction, LoweredInstr::ScalarLoad { .. }) {
            self.reject_under_predicate(wave, instruction)?;
        }

        let mut effects = Vec::new();
        for workgroup in 0..self.workgroups {
            self.waves[wave].registers.set_view(Some(workgroup));
            let result =
                self.global_workgroup_effects(wave, pc, instruction, width, &sources, workgroup);
            self.waves[wave].registers.set_view(None);
            effects.extend(result?);
        }
        Ok(effects)
    }

    fn global_workgroup_effects(
        &mut self,
        wave: WaveId,
        pc: InstrId,
        instruction: &LoweredInstr,
        width: u32,
        sources: &[LaneReg],
        workgroup: usize,
    ) -> Result<Vec<OrdinaryAccess>, EvalError> {
        let lanes = match instruction {
            LoweredInstr::ScalarLoad { .. } => 1,
            _ => self.waves[wave].exec,
        };
        let bytes = u64::from(width) * sources.len().max(1) as u64;
        let mut effects = Vec::new();
        let mut writers = BTreeMap::new();
        let mut values = StoreValues::default();

        for lane in active_lanes(lanes) {
            let Some(start) = self.global_access_start(wave, lane, instruction, bytes)? else {
                continue;
            };

            if sources.is_empty() {
                effects.push(access(start, width, Effect::Read));
                continue;
            }

            for (index, &source) in sources.iter().enumerate() {
                let address = start + u64::from(width) * index as u64;
                let word = self.waves[wave].registers.read_lane_word(lane, source)?;
                let stored = if width == 2 {
                    let half = if matches!(instruction, LoweredInstr::GlobalStoreHigh16 { .. }) {
                        high_half(&mut self.arena, word)
                    } else {
                        word.bf16_halves(&mut self.arena).map(|[low, _]| low)
                    }
                    .ok_or(EvalError::InvalidBf16Output { address })?;
                    StoredValue::Scalar(half)
                } else {
                    word.stored()
                };

                for offset in 0..width {
                    let byte = address + u64::from(offset);
                    if let Some(&(earlier, earlier_address, earlier_stored)) = writers.get(&byte)
                        && earlier != lane
                        && (earlier_address != address
                            || !values.same(&self.arena, earlier_stored, stored))
                    {
                        return Err(EvalError::GlobalRace(GlobalRace {
                            address: byte,
                            wave,
                            pc,
                            lanes: [earlier, lane],
                            workgroup,
                        }));
                    }
                    writers.insert(byte, (lane, address, stored));
                }

                effects.push(access(address, width, Effect::Write(stored)));
            }
        }
        Ok(effects)
    }
}
