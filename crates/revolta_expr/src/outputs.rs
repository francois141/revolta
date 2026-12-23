//! Written output elements per array in full (`FullOutputs`) and lowered (`SymbolicOutputs`) form.

use id_collections::Id;

use crate::symbolic::{ExprArena, ExprId};
use crate::{lower, symbolic_full};

/// The full arena a producer built plus, per output array, the written elements as
/// `(index, root expression)` sorted by index.
#[derive(Debug, Clone, Default)]
pub struct FullOutputs {
    pub arena: symbolic_full::ExprArena,
    pub outputs: Vec<(String, Vec<(u64, symbolic_full::ExprId)>)>,
}

impl FullOutputs {
    pub fn lower(&self, lowering: lower::Lowering) -> Result<SymbolicOutputs, lower::LowerError> {
        lower::lower(self, lowering)
    }
}

/// The expression arena plus, per output array, the written elements as
/// `(index, root expression)` sorted by index. Only written elements appear.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct SymbolicOutputs {
    pub arena: ExprArena,
    pub outputs: Vec<(String, Vec<(u64, ExprId)>)>,
}

impl SymbolicOutputs {
    pub fn validate(&self) -> Result<(), String> {
        self.arena.validate()?;
        let n_nodes = self.arena.node_count();
        for (name, elems) in &self.outputs {
            for &(index, root) in elems {
                if root.to_index() as usize >= n_nodes {
                    return Err(format!(
                        "output '{}' element {} references expression {} but the arena has {} nodes",
                        name,
                        index,
                        root.to_index(),
                        n_nodes
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn array(&self, array_name: &str) -> Option<&[(u64, ExprId)]> {
        self.outputs
            .iter()
            .find(|(name, _)| name == array_name)
            .map(|(_, elements)| elements.as_slice())
    }

    pub fn element(&self, array_name: &str, index: u64) -> Option<ExprId> {
        let elements = self.array(array_name)?;
        elements
            .binary_search_by_key(&index, |&(element_index, _)| element_index)
            .ok()
            .map(|slot| elements[slot].1)
    }
}

pub fn sample_limit(element_count: usize, max_elements: u64) -> usize {
    match max_elements {
        0 => element_count,
        limit => usize::try_from(limit).map_or(element_count, |limit| element_count.min(limit)),
    }
}

pub fn sample_prefix<T>(elements: &[T], max_elements: u64) -> &[T] {
    &elements[..sample_limit(elements.len(), max_elements)]
}
