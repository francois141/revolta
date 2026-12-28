//! Execution error types: an instruction the interpreter cannot execute.

use std::fmt;

use crate::ir::{Index, InstrId};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    // =========================================================================
    // Memory Errors
    // =========================================================================
    /// An element of a tile or of a kernel-allocated HBM tensor read before any
    /// instruction wrote it, whose value reaches an output.
    UninitializedRead {
        instr: InstrId,
        tensor: String,
        index: Index,
    },

    /// An element read after a write through another tile placed over its bytes.
    ClobberedRead {
        instr: InstrId,
        tensor: String,
        index: Index,
        /// The instruction whose write clobbered it, and the tile it wrote.
        by: InstrId,
        through: String,
    },

    /// A tensor-indirection offset that is not a concrete integer within its data's
    /// free extent.
    IndirectOffset {
        instr: InstrId,
        tensor: String,
        index: Index,
        extent: u64,
    },

    /// Two rows a DMA scatters to one element with values not shown equal, whose writes land
    /// in no specified order.
    ScatteredTwice {
        instr: InstrId,
        tensor: String,
        index: Index,
    },

    /// A gathered column whose offset the NKI docs' `index[i % 16, i // 16]` and the
    /// rows of its partition's 16-partition group give differently: which one the
    /// hardware reads the docs leave open.
    IndirectReadings {
        instr: InstrId,
        partition: u64,
        column: u64,
        offsets: [u64; 2],
    },

    /// A register loaded from an element that does not hold the concrete integer the
    /// trace took it to hold, so the trace's loops and accesses are not this run's.
    RegisterValue {
        instr: InstrId,
        tensor: String,
        traced: i64,
        held: Option<i64>,
    },

    /// A Tensor Engine transpose (`is_transpose=True`) whose moving operand is not the
    /// identity, which the mode requires.
    NotIdentity {
        instr: InstrId,
        tensor: String,
        index: Index,
    },

    /// An element an instruction branches on whose value is not a concrete number.
    NotConcrete {
        instr: InstrId,
        tensor: String,
        index: Index,
    },

    /// A matmul operand that `is_stationary_onezero` or `is_moving_onezero` promises holds
    /// only 0s and 1s, but holds another or a symbolic value.
    NotZeroOne {
        instr: InstrId,
        tensor: String,
        index: Index,
    },

    /// Elements of a tensor the kernel allocates and returns that nothing wrote, from
    /// `first` on in row-major order.
    UnwrittenOutput {
        tensor: String,
        first: Index,
        unwritten: u64,
        elements: u64,
    },

    // =========================================================================
    // Shape Errors
    // =========================================================================
    /// A tensor whose element count overflows `u64`.
    ElementCountOverflow { instr: InstrId, tensor: String },
}

impl EvalError {
    /// The instruction the run stopped at; none if it ran to its end.
    pub fn instr(&self) -> Option<InstrId> {
        match self {
            Self::UninitializedRead { instr, .. }
            | Self::ClobberedRead { instr, .. }
            | Self::IndirectOffset { instr, .. }
            | Self::ScatteredTwice { instr, .. }
            | Self::IndirectReadings { instr, .. }
            | Self::NotIdentity { instr, .. }
            | Self::NotZeroOne { instr, .. }
            | Self::RegisterValue { instr, .. }
            | Self::NotConcrete { instr, .. }
            | Self::ElementCountOverflow { instr, .. } => Some(*instr),
            Self::UnwrittenOutput { .. } => None,
        }
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UninitializedRead {
                instr,
                tensor,
                index,
            } => write!(
                f,
                "instruction {}: `{tensor}{index}` is read before it is written",
                instr.0
            ),
            Self::ClobberedRead {
                instr,
                tensor,
                index,
                by,
                through,
            } => write!(
                f,
                "instruction {}: `{tensor}{index}` is read after instruction {} wrote \
                 `{through}`, which `address=` places over its bytes",
                instr.0, by.0
            ),
            Self::IndirectOffset {
                instr,
                tensor,
                index,
                extent,
            } => write!(
                f,
                "instruction {}: `{tensor}{index}` is not a concrete integer offset below {extent}",
                instr.0
            ),
            Self::ScatteredTwice {
                instr,
                tensor,
                index,
            } => write!(
                f,
                "instruction {}: two rows scatter values not shown equal to `{tensor}{index}`, in no specified order",
                instr.0
            ),
            Self::IndirectReadings {
                instr,
                partition,
                column,
                offsets: [docs, group],
            } => write!(
                f,
                "instruction {}: column {column} of partition {partition} gathers offset {docs} \
                 from the index's first rows but {group} from its partition group's",
                instr.0
            ),
            Self::NotIdentity {
                instr,
                tensor,
                index,
            } => write!(
                f,
                "instruction {}: a transpose's moving operand `{tensor}` is not the identity at \
                 {index}",
                instr.0
            ),
            Self::NotZeroOne {
                instr,
                tensor,
                index,
            } => write!(
                f,
                "instruction {}: matmul operand `{tensor}` is promised to hold only 0s and 1s, \
                 not its element at {index}",
                instr.0
            ),
            Self::RegisterValue {
                instr,
                tensor,
                traced,
                held,
            } => match held {
                Some(held) => write!(
                    f,
                    "instruction {}: a register loaded from `{tensor}` holds {held}, not the \
                     {traced} the trace took",
                    instr.0
                ),
                None => write!(
                    f,
                    "instruction {}: a register loaded from `{tensor}` holds no concrete \
                     integer, so the trace's {traced} is unchecked",
                    instr.0
                ),
            },
            Self::NotConcrete {
                instr,
                tensor,
                index,
            } => write!(
                f,
                "instruction {}: `{tensor}{index}` is not a concrete number",
                instr.0
            ),
            Self::UnwrittenOutput {
                tensor,
                first,
                unwritten,
                elements,
            } => write!(
                f,
                "{unwritten} of the {elements} elements of the returned tensor `{tensor}` are \
                 never written, first {first}"
            ),
            Self::ElementCountOverflow { instr, tensor } => write!(
                f,
                "instruction {}: the element count of `{tensor}` overflows u64",
                instr.0
            ),
        }
    }
}

impl std::error::Error for EvalError {}
