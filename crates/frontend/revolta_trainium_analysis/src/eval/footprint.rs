//! The memory each instruction reads and writes, as runs of consecutive locations: the
//! footprints an event graph's accesses carry. They are static, so a gather reads its
//! whole `data` and `index` regions, a superset of the elements its offsets select.

use std::ops::Range;

use id_collections::IdVec;

use crate::ir::{
    Accumulation, ArithOp, CopySource, ElementOp, Index, InstrId, LoweredInstr, LoweredKernel,
    Memory, Reduction, ScalarOperand, ScalarStep, TensorId, TensorRegion,
};

use super::alias;
use super::interp::DynamicAccesses;

/// The bytes between consecutive partitions of a placed tile's location: more than any
/// partition holds, so `partition * PARTITION_STRIDE + byte` never wraps into the next.
pub const PARTITION_STRIDE: u64 = 1 << 32;

/// The partitions each GpSimd core spans; `nonzero_with_count` uses the first of each.
pub const GPSIMD_PARTITIONS: u64 = 16;

/// The address space an access's runs are in. Only placed tiles share one, since only
/// `address=` can put two tensors over the same storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Location {
    /// A placed tile's memory, by byte: `partition * PARTITION_STRIDE + byte`.
    Placed(Memory),
    /// An unplaced tile or an HBM tensor of its own, by row-major element offset.
    Elements(TensorId),
}

/// How an access touches its locations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Read,
    Write,
    /// Folds a value into each element: a read, then a write.
    Accumulate(Reducer),
    /// Orders the accesses of every core around it, touching none itself: `core_barrier`.
    Synchronize,
}

/// What an accumulation folds into its location.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reducer {
    /// `nc_matmul`'s `dst` unless `accumulate=False`: it adds its product to each element
    /// (an element's first write overwrites under `accumulate=None`).
    Matmul,
    /// A `tensor_tensor` whose `dst` is one of its operands' regions, under an associative
    /// and commutative `op`: mamba's `acc = acc + x`.
    Elementwise(ArithOp),
}

/// One operand's footprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Access {
    pub mode: Mode,
    pub tensor: TensorId,
    pub location: Location,
    /// Disjoint, non-adjacent and ascending.
    pub runs: Vec<Range<u64>>,
}

/// Each instruction's accesses: its reads in operand order, then its writes.
pub fn footprints(kernel: &LoweredKernel) -> IdVec<InstrId, Vec<Access>> {
    footprints_resolving(kernel, &DynamicAccesses::default())
}

/// `footprints`, a dynamic DMA `resolved` holds touching only the HBM elements it moved.
pub fn footprints_resolving(
    kernel: &LoweredKernel,
    resolved: &DynamicAccesses,
) -> IdVec<InstrId, Vec<Access>> {
    kernel.instructions.map_refs(|instr, instruction| {
        let mut accesses = accesses(kernel, instruction);
        let rows = match instruction {
            LoweredInstr::DmaGather { rows, .. } | LoweredInstr::DmaScatter { rows, .. } => rows,
            _ => return accesses,
        };
        if let Some(moved) = resolved.0.get(&instr) {
            let hbm = rows.tensor.tensor;
            for access in accesses.iter_mut().filter(|access| access.tensor == hbm) {
                *access = element_runs(kernel, access.mode, hbm, moved);
            }
        }
        accesses
    })
}

fn accesses(kernel: &LoweredKernel, instruction: &LoweredInstr) -> Vec<Access> {
    let access = |mode, region: &TensorRegion| footprint(kernel, mode, region);
    let scalars = |operands: &[Option<&ScalarOperand>]| -> Vec<Access> {
        operands
            .iter()
            .flatten()
            .filter_map(|operand| match operand {
                ScalarOperand::Constant(_) => None,
                ScalarOperand::Broadcast(tile) => Some(access(Mode::Read, tile)),
            })
            .collect()
    };
    let reduced = |reduce: &Option<Reduction>| {
        reduce
            .iter()
            .map(|Reduction { res, .. }| access(Mode::Write, res))
            .collect::<Vec<_>>()
    };
    match instruction {
        LoweredInstr::Mov { dst, src, .. } => {
            vec![access(Mode::Read, src), access(Mode::Write, dst)]
        }
        LoweredInstr::RangeSelect {
            dst,
            on_true,
            bounds,
            reduce,
            ..
        } => [
            vec![
                access(Mode::Read, on_true),
                access(Mode::Read, &bounds[0]),
                access(Mode::Read, &bounds[1]),
                access(Mode::Write, dst),
            ],
            reduced(reduce),
        ]
        .concat(),
        LoweredInstr::SelectReduce {
            dst,
            predicate,
            on_true,
            on_false,
            reduce,
            ..
        } => [
            vec![access(Mode::Read, predicate), access(Mode::Read, on_true)],
            scalars(&[Some(on_false)]),
            vec![access(Mode::Write, dst)],
            reduced(reduce),
        ]
        .concat(),
        LoweredInstr::Memset { dst, .. }
        | LoweredInstr::Identity { dst }
        | LoweredInstr::Iota { dst, .. } => {
            vec![access(Mode::Write, dst)]
        }
        LoweredInstr::NonzeroWithCount { dst, src, .. } => vec![
            gpsimd_rows(kernel, Mode::Read, src),
            gpsimd_rows(kernel, Mode::Write, dst),
        ],
        LoweredInstr::Gather { dst, data, index } => vec![
            access(Mode::Read, data),
            access(Mode::Read, index),
            access(Mode::Write, dst),
        ],
        LoweredInstr::DmaGather { dst, rows } => vec![
            access(Mode::Read, &rows.tensor),
            access(Mode::Read, &rows.index),
            access(Mode::Write, dst),
        ],
        LoweredInstr::DmaScatter { rows, src } => vec![
            access(Mode::Read, src),
            access(Mode::Read, &rows.index),
            access(Mode::Write, &rows.tensor),
        ],
        LoweredInstr::Arith { op, dst, lhs, rhs } => {
            let other = if dst == lhs {
                Some(rhs)
            } else if dst == rhs {
                Some(lhs)
            } else {
                None
            };

            match other.zip(accumulator(*op)) {
                Some((other, op)) => vec![
                    access(Mode::Read, other),
                    access(Mode::Accumulate(Reducer::Elementwise(op)), dst),
                ],
                None => vec![
                    access(Mode::Read, lhs),
                    access(Mode::Read, rhs),
                    access(Mode::Write, dst),
                ],
            }
        }
        LoweredInstr::Activation {
            dst,
            data,
            scale,
            bias,
            reduce,
            ..
        } => [
            vec![access(Mode::Read, data)],
            scalars(&[scale.as_ref(), bias.as_ref()]),
            vec![access(Mode::Write, dst)],
            reduced(reduce),
        ]
        .concat(),
        LoweredInstr::Reduce { dst, data, .. } => {
            vec![access(Mode::Read, data), access(Mode::Write, dst)]
        }
        LoweredInstr::TensorScalar {
            dst,
            data,
            first,
            second,
            reduce,
        } => [
            vec![access(Mode::Read, data)],
            scalars(&[
                Some(&first.operand),
                second.as_ref().map(|step: &ScalarStep| &step.operand),
            ]),
            vec![access(Mode::Write, dst)],
            reduced(reduce),
        ]
        .concat(),
        LoweredInstr::ScalarTensorTensor {
            dst,
            data,
            operand0,
            operand1,
            reduce,
            ..
        } => [
            vec![access(Mode::Read, data)],
            scalars(&[Some(operand0)]),
            vec![access(Mode::Read, operand1), access(Mode::Write, dst)],
            reduced(reduce),
        ]
        .concat(),
        LoweredInstr::PartitionReduce { dst, data, .. } => {
            vec![access(Mode::Read, data), access(Mode::Write, dst)]
        }
        LoweredInstr::Cumulative {
            dst, src, initial, ..
        } => [
            vec![access(Mode::Read, src)],
            scalars(&[initial.as_ref()]),
            vec![access(Mode::Write, dst)],
        ]
        .concat(),
        LoweredInstr::Scan {
            dst,
            data0,
            data1,
            initial,
            ..
        } => [
            vec![access(Mode::Read, data0), access(Mode::Read, data1)],
            scalars(&[Some(initial)]),
            vec![access(Mode::Write, dst)],
        ]
        .concat(),
        LoweredInstr::Matmul {
            dst,
            stationary,
            moving,
            accumulation,
            ..
        } => {
            let mode = match accumulation {
                Accumulation::Overwrite => Mode::Write,
                Accumulation::FirstOverwrites | Accumulation::Accumulate => {
                    Mode::Accumulate(Reducer::Matmul)
                }
            };
            vec![
                access(Mode::Read, stationary),
                access(Mode::Read, moving),
                access(mode, dst),
            ]
        }
        LoweredInstr::Transpose { dst, data, .. } => {
            vec![access(Mode::Read, data), access(Mode::Write, dst)]
        }
        // Whole regions, though a mask may skip partitions: more conflicts, never fewer.
        // `dst` is read too: where the predicate does not copy, its element stays.
        LoweredInstr::CopyPredicated {
            dst,
            src,
            predicate,
            ..
        } => {
            let src = match src {
                CopySource::Tile(src) => Some(access(Mode::Read, src)),
                CopySource::Constant(_) => None,
            };
            [
                src.into_iter().collect(),
                vec![
                    access(Mode::Read, predicate),
                    access(Mode::Read, dst),
                    access(Mode::Write, dst),
                ],
            ]
            .concat()
        }
        LoweredInstr::Shuffle { dst, src, .. } => {
            vec![access(Mode::Read, src), access(Mode::Write, dst)]
        }
        LoweredInstr::DmaSum { dst, srcs } => vec![
            access(Mode::Read, &srcs[0]),
            access(Mode::Read, &srcs[1]),
            access(Mode::Write, dst),
        ],
        LoweredInstr::CoreBarrier { data } => vec![access(Mode::Synchronize, data)],
        LoweredInstr::RegisterLoad { src, .. } => vec![access(Mode::Read, src)],
    }
}

/// `op` if `dst = dst op x` folds `x` into `dst` associatively and commutatively. Listed per
/// op, so a new `ArithOp` cannot become an accumulation without a decision.
fn accumulator(op: ElementOp) -> Option<ArithOp> {
    let ElementOp::Arith(op) = op else {
        return None;
    };
    match op {
        ArithOp::Add | ArithOp::Multiply | ArithOp::Maximum | ArithOp::Minimum => Some(op),
        ArithOp::Subtract => None,
    }
}

fn element_runs(kernel: &LoweredKernel, mode: Mode, tensor: TensorId, moved: &[Index]) -> Access {
    let shape = &kernel.tensors[tensor].shape;
    let starts = moved
        .iter()
        .map(|index| {
            let offset = shape.offset(index);
            offset..offset + 1
        })
        .collect();
    Access {
        mode,
        tensor,
        location: Location::Elements(tensor),
        runs: merged(starts),
    }
}

fn merged(mut starts: Vec<Range<u64>>) -> Vec<Range<u64>> {
    starts.sort_by_key(|run| run.start);
    let mut runs: Vec<Range<u64>> = Vec::new();
    for run in starts {
        match runs.last_mut() {
            Some(last) if run.start <= last.end => last.end = last.end.max(run.end),
            _ => runs.push(run),
        }
    }
    runs
}

fn footprint(kernel: &LoweredKernel, mode: Mode, region: &TensorRegion) -> Access {
    indexed_footprint(kernel, mode, region.tensor, elements(region))
}

/// The rows of `region` at partitions 0, 16, ..., 112, the only ones a GpSimd core reads
/// or writes in `nonzero_with_count`.
fn gpsimd_rows(kernel: &LoweredKernel, mode: Mode, region: &TensorRegion) -> Access {
    let rows = region
        .shape
        .indices()
        .filter(|local| local.0[0] % GPSIMD_PARTITIONS == 0)
        .map(|local| region.element(&local));
    indexed_footprint(kernel, mode, region.tensor, rows)
}

fn indexed_footprint(
    kernel: &LoweredKernel,
    mode: Mode,
    tensor_id: TensorId,
    indices: impl Iterator<Item = Index>,
) -> Access {
    let tensor = &kernel.tensors[tensor_id];
    let (location, starts): (Location, Vec<Range<u64>>) = match tensor.address {
        Some(address) => (
            Location::Placed(tensor.memory),
            indices
                .map(|index| {
                    let (partition, bytes) = alias::element_bytes(tensor, &index)
                        .expect("a placed tensor's element covers bytes");
                    let base = partition * PARTITION_STRIDE;
                    base + bytes.start..base + bytes.start + address.element_bytes
                })
                .collect(),
        ),
        None => (
            Location::Elements(tensor_id),
            indices
                .map(|index| {
                    let offset = tensor.shape.offset(&index);
                    offset..offset + 1
                })
                .collect(),
        ),
    };
    Access {
        mode,
        tensor: tensor_id,
        location,
        runs: merged(starts),
    }
}

fn elements(region: &TensorRegion) -> impl Iterator<Item = Index> + '_ {
    region.shape.indices().map(|local| region.element(&local))
}
