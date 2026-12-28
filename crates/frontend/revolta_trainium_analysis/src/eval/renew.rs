//! The tiles an `nl.fori_loop`'s body declares, allocated afresh at each of its iterations.

use std::collections::BTreeMap;

use crate::frontend::ast::{LoopId, LoopIteration, Origin};
use crate::ir::{LoweredKernel, TensorId};

/// For each loop whose body declares tiles: those tiles, and the iteration, with the
/// iterations enclosing it, of the last instruction run inside the loop.
pub(super) struct Renewals {
    loops: BTreeMap<LoopId, (Vec<TensorId>, Vec<LoopIteration>)>,
}

impl Renewals {
    pub(super) fn new(kernel: &LoweredKernel) -> Self {
        let mut loops: BTreeMap<LoopId, (Vec<TensorId>, Vec<LoopIteration>)> = BTreeMap::new();
        for (id, tensor) in kernel.tensors.iter() {
            if let Some(loop_id) = tensor.renewed_by {
                loops.entry(loop_id).or_default().0.push(id);
            }
        }
        Self { loops }
    }

    /// The tiles allocated afresh before an instruction at `origin` runs: those of each loop
    /// it enters a new iteration of.
    pub(super) fn entered(&mut self, origin: &Origin) -> Vec<TensorId> {
        let mut renewed = Vec::new();
        for (depth, iteration) in origin.loops.iter().enumerate() {
            let Some((tiles, last)) = self.loops.get_mut(&iteration.loop_id) else {
                continue;
            };
            let current = &origin.loops[..=depth];
            if last.as_slice() != current {
                *last = current.to_vec();
                renewed.extend_from_slice(tiles);
            }
        }
        renewed
    }
}
