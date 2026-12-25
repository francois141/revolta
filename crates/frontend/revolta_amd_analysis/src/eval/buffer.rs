//! Raw buffer loads and stores for a single lane.
//! A buffer resource defines the base address and bounds of each access to global memory.

use crate::ir::{
    BufferAddress, BufferAtomicAddData, BufferImmOffset, BufferLdsWidth, LaneReg, ScalarSrc, Sgpr,
};

use revolta_expr::symbolic_full::{ExprArena, Real};

use super::global::GlobalMemory;
use super::wave::{LoadCounter, WaveId, concrete_word};
use super::word::Word;
use super::{EvalError, Interpreter};

/// The fields of a buffer resource that an untyped raw access uses: the 48-bit base address
/// and the buffer's size in bytes, its `num_records`. A raw access's address and range check
/// ignore the stride, whatever it is (CDNA4 ISA §9.1.5).
struct BufferResource {
    base: u64,
    size: u64,
}

impl BufferResource {
    /// Where the `access_size` bytes at `offset` lie; an element past the end in part is outside.
    fn locate(&self, offset: u64, access_size: u64) -> Result<BufferRange, EvalError> {
        if offset + access_size > self.size {
            return Ok(BufferRange::Outside);
        }
        let start = self
            .base
            .checked_add(offset)
            .ok_or(EvalError::AddressOverflow)?;
        Ok(BufferRange::Inside(start))
    }
}

/// Where a lane's access lies relative to the buffer.
enum BufferRange {
    /// The global address of its first byte.
    Inside(u64),
    Outside,
}

impl Interpreter<'_> {
    /// Decode the resource in four SGPRs, rejecting a swizzled or thread-indexed one, whose
    /// addressing this model does not cover.
    fn buffer_resource(&self, wave: WaveId, rsrc: [Sgpr; 4]) -> Result<BufferResource, EvalError> {
        let registers = &self.waves[wave].registers;
        let base_low = registers.read_sgpr_word(&self.arena, rsrc[0])?;
        let word1 = registers.read_sgpr_word(&self.arena, rsrc[1])?;
        let num_records = registers.read_sgpr_word(&self.arena, rsrc[2])?;
        let word3 = registers.read_sgpr_word(&self.arena, rsrc[3])?;

        // Word 1 contains the upper address bits, stride, and swizzle flag.
        let base_high = word1 & 0xffff;
        let swizzle_enabled = (word1 >> 31) != 0;
        let add_tid_enabled = ((word3 >> 23) & 1) != 0;

        if swizzle_enabled {
            return Err(EvalError::UnsupportedBufferResource {
                reason: "swizzling enabled",
            });
        }
        if add_tid_enabled {
            return Err(EvalError::UnsupportedBufferResource {
                reason: "ADD_TID_ENABLE set",
            });
        }

        Ok(BufferResource {
            base: u64::from(base_low) | (u64::from(base_high) << 32),
            size: u64::from(num_records),
        })
    }

    /// Locate each of the `word_count` words `lane` accesses: a dword load or store of several
    /// words is range-checked per word (CDNA4 ISA §9.1.5.1). A word of such an access that
    /// straddles the buffer's end is an error, as the manual leaves it open.
    fn buffer_words_ranges(
        &self,
        wave: WaveId,
        lane: usize,
        address: BufferAddress,
        word_count: u64,
    ) -> Result<Vec<BufferRange>, EvalError> {
        let (resource, start) = self.buffer_offset(wave, lane, address)?;

        (0..word_count)
            .map(|index| {
                let offset = start + 4 * index;
                if word_count > 1 && offset < resource.size && offset + 4 > resource.size {
                    return Err(EvalError::PartialBufferAccess {
                        buffer_offset: offset,
                    });
                }
                resource.locate(offset, 4)
            })
            .collect()
    }

    /// Locate an access of one element of at most a word, `access_size` bytes.
    fn buffer_element_range(
        &self,
        wave: WaveId,
        lane: usize,
        address: BufferAddress,
        access_size: u64,
    ) -> Result<BufferRange, EvalError> {
        let (resource, offset) = self.buffer_offset(wave, lane, address)?;
        resource.locate(offset, access_size)
    }

    /// The resource of `lane`'s access and the access's byte offset into it.
    fn buffer_offset(
        &self,
        wave: WaveId,
        lane: usize,
        address: BufferAddress,
    ) -> Result<(BufferResource, u64), EvalError> {
        let resource = self.buffer_resource(wave, address.rsrc)?;
        let registers = &self.waves[wave].registers;
        let vgpr_offset = match address.vgpr_offset {
            Some(reg) => registers.read_concrete_address_vgpr(&self.arena, lane, reg)?,
            None => 0,
        };
        let soffset = match address.soffset {
            ScalarSrc::Sgpr(reg) => registers.read_sgpr_word(&self.arena, reg)?,
            ScalarSrc::Const(bits) => bits,
        };

        let offset = u64::from(vgpr_offset) + u64::from(soffset) + address.imm_offset.bytes();
        Ok((resource, offset))
    }

    /// The `count` words of the buffer `rsrc` describes from byte `offset`, each word past its
    /// end zero, as a scalar buffer load range-checks each word; a word straddling the end is
    /// an error.
    pub(super) fn scalar_buffer_words(
        &mut self,
        wave: WaveId,
        rsrc: [Sgpr; 4],
        offset: u64,
        count: usize,
    ) -> Result<Vec<Word>, EvalError> {
        let resource = self.buffer_resource(wave, rsrc)?;
        (0..count as u64)
            .map(|index| {
                let start = offset + 4 * index;
                if start >= resource.size {
                    return Ok(Word::Value(self.arena.int(0)));
                }
                if start + 4 > resource.size {
                    return Err(EvalError::PartialBufferAccess {
                        buffer_offset: start,
                    });
                }
                let address = resource
                    .base
                    .checked_add(start)
                    .ok_or(EvalError::AddressOverflow)?;
                self.global.load_dword(address, &mut self.arena)
            })
            .collect()
    }

    /// Load 16 bits zero-extended: a bf16 element as the low half of a word whose high half is
    /// +0, or the 16 bits of a concrete word; zero outside the buffer.
    pub(super) fn buffer_load_ushort(
        &mut self,
        wave: WaveId,
        lane: usize,
        address: BufferAddress,
        dst: LaneReg,
    ) -> Result<(), EvalError> {
        let value = match self.buffer_element_range(wave, lane, address, 2)? {
            BufferRange::Outside => Word::Value(self.arena.int(0)),
            BufferRange::Inside(start) => load_ushort(&self.global, &mut self.arena, lane, start)?,
        };
        self.waves[wave]
            .registers
            .start_vector_load(lane, &[dst], &[value], LoadCounter::Vm)
    }

    /// Load one word per register of `dst`, zero outside the buffer, pending until `vmcnt`
    /// establishes the load's completion.
    pub(super) fn buffer_load(
        &mut self,
        wave: WaveId,
        lane: usize,
        address: BufferAddress,
        dst: &[LaneReg],
    ) -> Result<(), EvalError> {
        let values = self.buffer_words(wave, lane, address, dst.len() as u64)?;
        self.waves[wave]
            .registers
            .start_vector_load(lane, dst, &values, LoadCounter::Vm)
    }

    /// `lane`'s `word_count` words of a buffer load, zero outside the buffer.
    fn buffer_words(
        &mut self,
        wave: WaveId,
        lane: usize,
        address: BufferAddress,
        word_count: u64,
    ) -> Result<Vec<Word>, EvalError> {
        self.buffer_words_ranges(wave, lane, address, word_count)?
            .into_iter()
            .map(|range| match range {
                BufferRange::Inside(start) => self.global.load_dword(start, &mut self.arena),
                BufferRange::Outside => Ok(Word::Value(self.arena.int(0))),
            })
            .collect()
    }

    /// The LDS byte address of `lane`'s words in a load to LDS: `M0[17:0]` plus the immediate
    /// offset, which the memory address also adds, plus the lane's share (CDNA4 ISA §9.1.9).
    pub(super) fn lds_load_address(
        &self,
        wave: WaveId,
        lane: usize,
        width: BufferLdsWidth,
        imm_offset: BufferImmOffset,
    ) -> Result<u64, EvalError> {
        let m0 = self.waves[wave]
            .registers
            .read_sgpr_word(&self.arena, Sgpr::M0)?;
        let lane_bytes = match width {
            BufferLdsWidth::Dword => 4,
            BufferLdsWidth::Dwordx4 => 16,
        };
        Ok(u64::from(m0 & 0x3ffff) + imm_offset.bytes() + lane_bytes * lane as u64)
    }

    /// Write `lane`'s words of a load to LDS, which lands at issue; the event graph orders its
    /// readers after the `vmcnt` wait that completes it.
    pub(super) fn buffer_load_lds(
        &mut self,
        wave: WaveId,
        lane: usize,
        width: BufferLdsWidth,
        address: BufferAddress,
    ) -> Result<(), EvalError> {
        let words = self.buffer_words(wave, lane, address, u64::from(width.words()))?;
        let lds_address = self.lds_load_address(wave, lane, width, address.imm_offset)?;
        self.lds.write(lds_address, &words)
    }

    /// Store the low bf16 half of `src` as one element of a bf16 output; nothing outside the
    /// buffer.
    pub(super) fn buffer_store_short(
        &mut self,
        wave: WaveId,
        lane: usize,
        address: BufferAddress,
        src: LaneReg,
    ) -> Result<(), EvalError> {
        let BufferRange::Inside(start) = self.buffer_element_range(wave, lane, address, 2)? else {
            return Ok(());
        };
        let word = self.waves[wave].registers.read_lane_word(lane, src)?;
        let [low, _] = word
            .bf16_halves(&mut self.arena)
            .ok_or(EvalError::InvalidBf16Output { address: start })?;
        self.global.store_bf16(start, low)
    }

    /// Store the word of each register of `src`; a word outside the buffer is dropped.
    pub(super) fn buffer_store(
        &mut self,
        wave: WaveId,
        lane: usize,
        address: BufferAddress,
        src: &[LaneReg],
    ) -> Result<(), EvalError> {
        let word_count = src.len() as u64;
        let ranges = self.buffer_words_ranges(wave, lane, address, word_count)?;

        for (range, &reg) in ranges.into_iter().zip(src) {
            let BufferRange::Inside(word_address) = range else {
                continue;
            };
            let value = self.waves[wave].registers.read_lane_word(lane, reg)?;
            self.global
                .store_dword(word_address, value, &mut self.arena)?;
        }
        Ok(())
    }

    /// Add a lane's data to the output word it addresses, unless the word is out of range.
    pub(super) fn buffer_atomic_add(
        &mut self,
        wave: WaveId,
        lane: usize,
        address: BufferAddress,
        data: BufferAtomicAddData,
    ) -> Result<(), EvalError> {
        let start = match self.buffer_element_range(wave, lane, address, 4)? {
            BufferRange::Inside(start) => start,
            BufferRange::Outside => return Ok(()),
        };

        let registers = &self.waves[wave].registers;
        match data {
            BufferAtomicAddData::F32(src) => {
                let value = registers.read_f32(&mut self.arena, lane, src)?;
                self.global.atomic_add_f32(&mut self.arena, start, value)
            }
            BufferAtomicAddData::PkBf16(src) => {
                let [low, high] =
                    registers.read_bf16_halves(&mut self.arena, lane, LaneReg::Vgpr(src))?;
                self.global.atomic_add_bf16(&mut self.arena, start, low)?;
                self.global
                    .atomic_add_bf16(&mut self.arena, start + 2, high)
            }
        }
    }
}

/// The 16 bits at the 2-byte aligned `start`, zero-extended: a bf16 element as the low half of
/// a word whose high half is +0, or the 16 bits of a concrete word.
pub(super) fn load_ushort(
    global: &GlobalMemory,
    arena: &mut ExprArena,
    lane: usize,
    start: u64,
) -> Result<Word, EvalError> {
    let high_half = start % 4 == 2;
    Ok(match global.load_dword(start - start % 4, arena)? {
        Word::I8(_) | Word::I32Dot { .. } | Word::Signs(_) => {
            return Err(EvalError::UnsupportedInstruction);
        }
        Word::E4m3(bytes) => {
            let i = if high_half { 2 } else { 0 };
            let zero = arena.real(Real::zero());
            Word::E4m3([bytes[i], bytes[i + 1], zero, zero])
        }
        Word::Bf16 { low, high } => Word::Bf16 {
            low: if high_half { high } else { low },
            high: arena.real(Real::zero()),
        },
        Word::Value(value) => {
            let bits = concrete_word(arena, value).ok_or(EvalError::NotBf16 { lane })?;
            let half = if high_half { bits >> 16 } else { bits & 0xffff };
            Word::Value(arena.int(i64::from(half)))
        }
    })
}
