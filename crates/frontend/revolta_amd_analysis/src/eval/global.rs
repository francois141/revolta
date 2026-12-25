//! Global memory: the launch's input arrays, which scalar and vector loads read, and output
//! arrays, which vector stores write.

use std::collections::BTreeMap;
use std::sync::Arc;

use revolta_expr::FullOutputs;
use revolta_expr::symbolic_full::{ExprArena, ExprId, StringId};

use super::EvalError;
use super::scalar::KernargBuffer;
use super::wave::{as_f32, concrete_word};
use super::word::Word;

/// How each 32-bit output element is interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputType {
    F32,
    InOutF32,
    AtomicSumF32,
    U32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArrayKind {
    Input,
    /// Each word packs 32 consecutive rows, LSB first, with 0 = -1 and 1 = +1.
    PackedSigns {
        columns: u32,
    },
    /// A read-only input of concrete words, one per `Element::Word` element: integer data
    /// such as counts and indices, which symbolic elements cannot address or divide.
    Integers(Arc<[u32]>),
    /// Concrete words, one per `Element::Word` element, that the kernel may also store and
    /// atomically add to, such as the flags and counters of a protocol between workgroups.
    /// A workgroup reads its own concrete writes over these initial words.
    Flags(Arc<[u32]>),
    Output(OutputType),
}

/// How an array's bytes hold its elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Element {
    /// A 32-bit word per element, read and written whole; an output's `OutputType` says how a
    /// stored word is interpreted.
    Word,
    /// A bf16 real per two bytes, two to a word, the lower address in the low half. Every
    /// element is a real, so an output's `OutputType` must be `F32`.
    Bf16,
    E4m3,
    I8,
}

impl Element {
    fn bytes(self) -> u64 {
        match self {
            Element::Word => 4,
            Element::Bf16 => 2,
            Element::E4m3 | Element::I8 => 1,
        }
    }
}

/// An array in global memory: element `i` is at `base + i * element bytes`. An input
/// element's value is its symbol. An in-place output reads its input symbol until
/// the workgroup writes that element. Other outputs start unwritten.
#[derive(Debug, Clone)]
pub struct ArrayDef {
    pub name: String,
    pub base: u64,
    pub len: u64,
    pub kind: ArrayKind,
    pub element: Element,
}

/// An array whose name is interned in the interpreter's arena.
#[derive(Debug)]
struct Region {
    name: StringId,
    base: u64,
    len: u64,
    kind: ArrayKind,
    element: Element,
}

impl Region {
    /// The index of the first element of the word at `address`, if the word lies in the array.
    /// A bf16 word may start at any element: ROCm runs gfx9 queues in unaligned access mode.
    fn element_at(&self, address: u64) -> Option<u64> {
        let offset = address.checked_sub(self.base)?;
        if !offset.is_multiple_of(self.element.bytes()) {
            return None;
        }
        let index = offset / self.element.bytes();
        let elements_per_word = 4 / self.element.bytes();
        (index + elements_per_word <= self.len).then_some(index)
    }

    /// The index of the element that starts at `address`, if there is one.
    fn index_of_element(&self, address: u64) -> Option<u64> {
        let offset = address.checked_sub(self.base)?;
        let bytes = self.element.bytes();
        let index = offset / bytes;
        (offset.is_multiple_of(bytes) && index < self.len).then_some(index)
    }
}

/// The arrays of a launch, disjoint from each other and from the argument buffer.
#[derive(Debug)]
pub(super) struct GlobalMemory {
    regions: Vec<Region>,
    /// The argument buffer's address and bytes: read-only device memory that vector loads may
    /// also read, as OpenCL's `get_local_size` reads a group size it selects at run time.
    kernarg: (u64, Vec<u8>),
    /// Each workgroup's written output elements by address; a selected workgroup's run has one.
    written: Vec<BTreeMap<u64, ExprId>>,
    /// Each workgroup's writes to `Flags` words by address.
    flag_writes: Vec<BTreeMap<u64, u32>>,
    /// The workgroup a store applies to; `None` applies it to every workgroup.
    selected: Option<usize>,
}

/// Every output array with its written elements, in index order.
pub(crate) type OutputArrays = Vec<(String, Vec<(u64, ExprId)>)>;

/// An output element that more than one workgroup stores.
pub(crate) struct OutputConflict {
    pub array: String,
    pub index: u64,
    /// The first workgroup to store the element and a later one that also stores it.
    pub workgroups: [usize; 2],
}

impl GlobalMemory {
    /// Validate `arrays` and intern their names in `arena`.
    pub fn new(
        arrays: &[ArrayDef],
        kernarg: &KernargBuffer,
        arena: &mut ExprArena,
        workgroups: usize,
    ) -> Result<Self, EvalError> {
        check_unique_names(arrays)?;
        let mut ranges = vec![kernarg_range(kernarg)?];
        for array in arrays {
            if let ArrayKind::PackedSigns { columns } = array.kind
                && (array.element != Element::Word
                    || columns == 0
                    || !array.len.is_multiple_of(u64::from(columns))
                    || array.len.checked_mul(32).is_none())
            {
                return Err(launch_error(format!(
                    "{} needs complete rows of packed sign words",
                    array_label(array)
                )));
            }
            if array.kind == ArrayKind::Output(OutputType::InOutF32)
                && array.element != Element::Word
            {
                return Err(launch_error(format!(
                    "{} needs f32 words",
                    array_label(array)
                )));
            }
            if array.element == Element::Bf16 && array.kind == ArrayKind::Output(OutputType::U32) {
                let label = array_label(array);
                return Err(launch_error(format!(
                    "{label} holds bf16 reals, not u32 words"
                )));
            }
            if let ArrayKind::Integers(words) | ArrayKind::Flags(words) = &array.kind
                && (array.element != Element::Word || words.len() as u64 != array.len)
            {
                let label = array_label(array);
                return Err(launch_error(format!(
                    "{label} needs exactly one 32-bit word per element"
                )));
            }
            ranges.push(array_range(array)?);
        }
        check_disjoint(&ranges)?;

        let mut regions = Vec::new();
        for array in arrays {
            regions.push(Region {
                name: arena.intern_string(array.name.clone()),
                base: array.base,
                len: array.len,
                kind: array.kind.clone(),
                element: array.element,
            });
        }
        Ok(Self {
            regions,
            kernarg: (kernarg.address, kernarg.bytes.to_vec()),
            written: vec![BTreeMap::new(); workgroups],
            flag_writes: vec![BTreeMap::new(); workgroups],
            selected: None,
        })
    }

    /// The input word at `address`: its element's symbol, or the two symbols of a bf16 array.
    pub fn load_dword(&self, address: u64, arena: &mut ExprArena) -> Result<Word, EvalError> {
        for region in &self.regions {
            let Some(index) = region.element_at(address) else {
                continue;
            };
            if let ArrayKind::Integers(words) = &region.kind {
                return Ok(Word::Value(arena.int(i64::from(words[index as usize]))));
            }
            if let ArrayKind::Flags(words) = &region.kind {
                let word = self.flag_word(address, words[index as usize]);
                return Ok(Word::Value(arena.int(i64::from(word))));
            }
            if let ArrayKind::PackedSigns { columns } = region.kind {
                return Ok(Word::Signs(super::signs::SignWord::new(
                    region.name,
                    index,
                    columns,
                )));
            }
            if region.kind == ArrayKind::Output(OutputType::InOutF32) {
                let written = self
                    .written
                    .get(self.selected.unwrap_or(0))
                    .ok_or(EvalError::GlobalRead { address })?;
                let value = written
                    .get(&address)
                    .copied()
                    .unwrap_or_else(|| arena.input_element(region.name, index));
                return Ok(Word::Value(value));
            }
            if region.kind == ArrayKind::Input {
                return Ok(match region.element {
                    Element::I8 => Word::I8(std::array::from_fn(|i| {
                        arena.input_element(region.name, index + i as u64)
                    })),
                    Element::E4m3 => Word::E4m3(std::array::from_fn(|i| {
                        arena.input_element(region.name, index + i as u64)
                    })),
                    Element::Word => Word::Value(arena.input_element(region.name, index)),
                    Element::Bf16 => Word::Bf16 {
                        low: arena.input_element(region.name, index),
                        high: arena.input_element(region.name, index + 1),
                    },
                });
            }
        }
        if let Some(word) = self.load_kernarg(address) {
            return Ok(Word::Value(arena.int(i64::from(word))));
        }
        self.load_written(address)
            .ok_or(EvalError::GlobalRead { address })
    }

    /// The argument word at `address`, if all four of its bytes are in the argument buffer.
    fn load_kernarg(&self, address: u64) -> Option<u32> {
        let (base, bytes) = &self.kernarg;
        let start = usize::try_from(address.checked_sub(*base)?).ok()?;
        let word = bytes.get(start..start.checked_add(4)?)?;
        Some(u32::from_le_bytes(word.try_into().expect("four bytes")))
    }

    /// An output word this workgroup has already stored in full, read back as it was stored.
    fn load_written(&self, address: u64) -> Option<Word> {
        let region = self.regions.iter().find(|region| {
            matches!(
                region.kind,
                ArrayKind::Output(OutputType::F32 | OutputType::U32)
            ) && region.element_at(address).is_some()
        })?;
        let written = self.written.get(self.selected.unwrap_or(0))?;
        Some(match region.element {
            Element::E4m3 | Element::I8 => return None,
            Element::Word => Word::Value(*written.get(&address)?),
            Element::Bf16 => Word::Bf16 {
                low: *written.get(&address)?,
                high: *written.get(&(address + 2))?,
            },
        })
    }

    /// Record one element of a bf16 output at the 2-byte aligned `address`.
    pub fn store_bf16(&mut self, address: u64, value: ExprId) -> Result<(), EvalError> {
        let is_bf16_output = |region: &&Region| {
            matches!(region.kind, ArrayKind::Output(_)) && region.element == Element::Bf16
        };
        self.regions
            .iter()
            .filter(is_bf16_output)
            .find_map(|region| region.index_of_element(address))
            .ok_or(EvalError::GlobalWrite { address })?;
        let workgroups = match self.selected {
            Some(workgroup) => workgroup..workgroup + 1,
            None => 0..self.written.len(),
        };
        for workgroup in workgroups {
            if let Some(written) = self.written.get_mut(workgroup) {
                written.insert(address, value);
            }
        }
        Ok(())
    }

    // A non-returning atomic sum onto the value this workgroup stored to the word or, in an
    // `AtomicSumF32` output, onto zero. The selected CTA's contribution is independent of the
    // order of additions over the reals.
    pub fn atomic_add_f32(
        &mut self,
        arena: &mut ExprArena,
        address: u64,
        value: ExprId,
    ) -> Result<(), EvalError> {
        let initially_zero = self.regions.iter().any(|r| {
            r.kind == ArrayKind::Output(OutputType::AtomicSumF32) && r.element_at(address).is_some()
        });
        let stored_f32 = self.regions.iter().any(|r| {
            r.kind == ArrayKind::Output(OutputType::F32)
                && r.element == Element::Word
                && r.element_at(address).is_some()
        });
        if !initially_zero && !stored_f32 {
            return Err(EvalError::GlobalWrite { address });
        }
        self.add_to_written(arena, address, value, initially_zero)
    }

    /// `atomic_add_f32` for the bf16 element at the 2-byte aligned `address`, onto the value
    /// this workgroup stored to it.
    pub fn atomic_add_bf16(
        &mut self,
        arena: &mut ExprArena,
        address: u64,
        value: ExprId,
    ) -> Result<(), EvalError> {
        let is_bf16_output = |region: &Region| {
            matches!(region.kind, ArrayKind::Output(OutputType::F32))
                && region.element == Element::Bf16
                && region.index_of_element(address).is_some()
        };
        if !self.regions.iter().any(is_bf16_output) {
            return Err(EvalError::GlobalWrite { address });
        }
        self.add_to_written(arena, address, value, false)
    }

    /// Add `value` to the single analyzed workgroup's written element at `address`, which
    /// starts at zero when `initially_zero` and must otherwise have been stored.
    fn add_to_written(
        &mut self,
        arena: &mut ExprArena,
        address: u64,
        value: ExprId,
        initially_zero: bool,
    ) -> Result<(), EvalError> {
        use revolta_expr::symbolic_full::{Type, Width};
        let [written] = self.written.as_mut_slice() else {
            return Err(EvalError::GlobalWrite { address });
        };
        match written.get_mut(&address) {
            Some(sum) => *sum = arena.add(Type::Float(Width(32)), *sum, value),
            None if initially_zero => {
                written.insert(address, value);
            }
            None => return Err(EvalError::AtomicAddToUnstoredOutput { address }),
        }
        Ok(())
    }

    /// A `Flags` word as the analyzed workgroup last wrote it, or its initial value.
    fn flag_word(&self, address: u64, initial: u32) -> u32 {
        let written = self.flag_writes.get(self.selected.unwrap_or(0));
        written
            .and_then(|written| written.get(&address))
            .copied()
            .unwrap_or(initial)
    }

    fn is_flag(&self, address: u64) -> bool {
        self.regions.iter().any(|region| {
            matches!(region.kind, ArrayKind::Flags(_)) && region.element_at(address).is_some()
        })
    }

    /// Store a concrete word to the `Flags` word at `address`.
    fn store_flag(&mut self, address: u64, word: u32) {
        let workgroups = match self.selected {
            Some(workgroup) => workgroup..workgroup + 1,
            None => 0..self.flag_writes.len(),
        };
        for workgroup in workgroups {
            if let Some(written) = self.flag_writes.get_mut(workgroup) {
                written.insert(address, word);
            }
        }
    }

    /// Add `addend` to the `Flags` word at `address`, wrapping, and return its previous value.
    pub fn atomic_add_u32(&mut self, address: u64, addend: u32) -> Result<u32, EvalError> {
        let initial = self
            .regions
            .iter()
            .find_map(|region| match &region.kind {
                ArrayKind::Flags(words) => region
                    .element_at(address)
                    .map(|index| words[index as usize]),
                _ => None,
            })
            .ok_or(EvalError::GlobalWrite { address })?;
        let previous = self.flag_word(address, initial);
        self.store_flag(address, previous.wrapping_add(addend));
        Ok(previous)
    }

    /// Interpret a stored word according to the output's elements and record their
    /// mathematical values. Output elements cannot be loaded; a later store replaces them.
    pub fn store_dword(
        &mut self,
        address: u64,
        word: Word,
        arena: &mut ExprArena,
    ) -> Result<(), EvalError> {
        if self.is_flag(address) {
            let flag = word
                .value(arena)
                .and_then(|value| concrete_word(arena, value))
                .ok_or(EvalError::InvalidIntegerOutput { address })?;
            self.store_flag(address, flag);
            return Ok(());
        }
        let (element, output_type) = self
            .regions
            .iter()
            .find_map(|region| match region.kind {
                ArrayKind::Output(ty) if region.element_at(address).is_some() => {
                    Some((region.element, ty))
                }
                _ => None,
            })
            .ok_or(EvalError::GlobalWrite { address })?;

        // Decode float constants without changing real expressions; integer outputs need known bits.
        let elements = match (element, word) {
            (Element::E4m3 | Element::I8, _) => return Err(EvalError::GlobalWrite { address }),
            (Element::Bf16, word) => {
                let [low, high] = word
                    .bf16_halves(arena)
                    .ok_or(EvalError::InvalidBf16Output { address })?;
                vec![(address, low), (address + 2, high)]
            }
            (Element::Word, word) => {
                let value = word
                    .value(arena)
                    .ok_or(EvalError::InvalidFloatOutput { address })?;
                let value = match output_type {
                    OutputType::AtomicSumF32 => return Err(EvalError::GlobalWrite { address }),
                    OutputType::F32 | OutputType::InOutF32 => {
                        as_f32(arena, value).ok_or(EvalError::InvalidFloatOutput { address })?
                    }
                    OutputType::U32 => {
                        concrete_word(arena, value)
                            .ok_or(EvalError::InvalidIntegerOutput { address })?;
                        value
                    }
                };
                vec![(address, value)]
            }
        };
        let workgroups = match self.selected {
            Some(workgroup) => workgroup..workgroup + 1,
            None => 0..self.written.len(),
        };
        for workgroup in workgroups {
            if let Some(written) = self.written.get_mut(workgroup) {
                written.extend(elements.iter().copied());
            }
        }
        Ok(())
    }

    /// Apply later stores to `workgroup` only, or to every workgroup for `None`.
    pub fn select(&mut self, workgroup: Option<usize>) {
        self.selected = workgroup;
    }

    /// Export the first workgroup's output arrays with only their written elements.
    pub fn into_outputs(self, arena: ExprArena) -> FullOutputs {
        let outputs = match self.written.first() {
            Some(written) => self.outputs_of(written, &arena),
            None => Vec::new(),
        };
        FullOutputs { arena, outputs }
    }

    /// Each workgroup's output arrays with only their written elements.
    pub fn workgroup_outputs(&self, arena: &ExprArena) -> Vec<OutputArrays> {
        self.written
            .iter()
            .map(|written| self.outputs_of(written, arena))
            .collect()
    }

    /// Every output element a later workgroup stores after an earlier one stored it.
    pub fn conflicts(&self, arena: &ExprArena) -> Vec<OutputConflict> {
        let mut first_writer = BTreeMap::new();
        let mut conflicts = Vec::new();
        for (workgroup, written) in self.written.iter().enumerate() {
            for &address in written.keys() {
                let Some(&first) = first_writer.get(&address) else {
                    first_writer.insert(address, workgroup);
                    continue;
                };
                // Only output elements are ever written, so each address names one.
                for region in &self.regions {
                    if let Some(index) = region.index_of_element(address) {
                        conflicts.push(OutputConflict {
                            array: arena.string(region.name).to_owned(),
                            index,
                            workgroups: [first, workgroup],
                        });
                    }
                }
            }
        }
        conflicts
    }

    /// Every output array with the elements `written` holds, in index order.
    fn outputs_of(&self, written: &BTreeMap<u64, ExprId>, arena: &ExprArena) -> OutputArrays {
        self.regions
            .iter()
            .filter(|region| matches!(region.kind, ArrayKind::Output(_)))
            .map(|region| {
                let elements = written
                    .iter()
                    .filter_map(|(&address, &value)| {
                        region.index_of_element(address).map(|index| (index, value))
                    })
                    .collect();
                (arena.string(region.name).to_owned(), elements)
            })
            .collect()
    }
}

/// The bytes `start..end` of the argument buffer or of an array, labeled for errors.
struct ByteRange {
    label: String,
    start: u64,
    end: u64,
}

impl ByteRange {
    /// `end` is `None` when the range would end past the address space.
    fn new(label: String, start: u64, end: Option<u64>) -> Result<Self, EvalError> {
        match end {
            Some(end) => Ok(Self { label, start, end }),
            None => Err(launch_error(format!("{label} ends past the address space"))),
        }
    }

    /// An empty range shares no byte with any range.
    fn overlaps(&self, other: &ByteRange) -> bool {
        let shared_start = self.start.max(other.start);
        let shared_end = self.end.min(other.end);
        shared_start < shared_end
    }
}

fn kernarg_range(kernarg: &KernargBuffer) -> Result<ByteRange, EvalError> {
    let end = kernarg.address.checked_add(kernarg.bytes.len() as u64);
    ByteRange::new(
        "the kernel argument buffer".to_owned(),
        kernarg.address,
        end,
    )
}

fn array_range(array: &ArrayDef) -> Result<ByteRange, EvalError> {
    let label = array_label(array);
    if !array.base.is_multiple_of(4) {
        return Err(launch_error(format!("{label} must start 4-byte aligned")));
    }
    let end = match array.len.checked_mul(array.element.bytes()) {
        Some(size) => array.base.checked_add(size),
        None => None,
    };
    ByteRange::new(label, array.base, end)
}

fn check_unique_names(arrays: &[ArrayDef]) -> Result<(), EvalError> {
    for (i, array) in arrays.iter().enumerate() {
        for earlier in &arrays[..i] {
            if earlier.name == array.name {
                let label = array_label(array);
                return Err(launch_error(format!("{label} is declared twice")));
            }
        }
    }
    Ok(())
}

fn check_disjoint(ranges: &[ByteRange]) -> Result<(), EvalError> {
    for (i, first) in ranges.iter().enumerate() {
        for second in &ranges[i + 1..] {
            if first.overlaps(second) {
                let message = format!("{} and {} overlap", first.label, second.label);
                return Err(launch_error(message));
            }
        }
    }
    Ok(())
}

fn array_label(array: &ArrayDef) -> String {
    format!("array {:?}", array.name)
}

fn launch_error(message: String) -> EvalError {
    EvalError::Launch { message }
}
