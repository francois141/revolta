//! Stage 4, the spec at concrete dims: the reference every backend checks a kernel's outputs
//! against.

use std::collections::HashMap;
use std::fmt;

use revolta_expr::SymbolicOutputs;
use revolta_expr::lower::Lowering;
use revolta_spec::{InstantiateErrorKind, OutputSpec, ParsedSpec, SpecEnv, SpecError};

use crate::backend::NotProved;

/// A spec at concrete dims: for each array it defines, the value of every element.
#[derive(Debug)]
pub struct Spec {
    env: SpecEnv,
    outputs: Vec<OutputSpec>,
    arrays: Vec<String>,
}

#[derive(Debug)]
pub enum InvalidSpec {
    Instantiate(InstantiateErrorKind),
    NoOutputs,
}

impl Spec {
    pub(crate) fn new(
        parsed: &ParsedSpec,
        dims: &HashMap<String, u64>,
    ) -> Result<Self, InvalidSpec> {
        let (env, outputs) =
            revolta_spec::instantiate(parsed, dims).map_err(InvalidSpec::Instantiate)?;

        let mut arrays: Vec<String> = Vec::new();
        for output in &parsed.outputs {
            if !arrays.contains(&output.array) {
                arrays.push(output.array.clone());
            }
        }

        if arrays.is_empty() {
            return Err(InvalidSpec::NoOutputs);
        }

        Ok(Self {
            env,
            outputs,
            arrays,
        })
    }

    /// The arrays the spec defines, in declaration order: the arrays a kernel is checked on.
    pub fn arrays(&self) -> &[String] {
        &self.arrays
    }

    /// The spec's elements under `lowering`: every one, or the first `sample` of each array
    /// (a Sum-heavy spec over a big footprint is impractical to unroll).
    pub(crate) fn unfold(
        &self,
        sample: u64,
        lowering: Lowering,
    ) -> Result<SymbolicOutputs, SpecError> {
        let full = revolta_spec::unfold(&self.outputs, &self.env, sample)?;

        Ok(full.lower_as(lowering)?)
    }

    /// `kernel` writes exactly the spec's indices of each array, else the first it does not:
    /// each spec output defines every flat index of its shape but its `unwritten` elements.
    pub(crate) fn same_indices(&self, kernel: &SymbolicOutputs) -> Result<(), NotProved> {
        let footprint = revolta_spec::footprint(&self.outputs, &self.env).map_err(|e| {
            let reason = format!("building spec: {e}");
            NotProved::Failed { reason }
        })?;

        let mismatch_of = |name: &String| {
            let mut expected: Vec<u64> = footprint
                .iter()
                .filter(|(array, _)| array == name)
                .flat_map(|(_, indices)| indices.iter().copied())
                .collect();

            expected.sort_unstable();
            expected.dedup();

            let written: Vec<u64> = kernel
                .outputs
                .iter()
                .find(|(array, _)| array == name)
                .map_or_else(Vec::new, |(_, elements)| {
                    elements.iter().map(|&(index, _)| index).collect()
                });

            let unwritten = absent_from(&expected, &written);
            let unexpected = absent_from(&written, &expected);
            let same_indices = unwritten.is_empty() && unexpected.is_empty();

            (!same_indices).then(|| NotProved::IndexSetMismatch {
                array: name.clone(),
                unwritten,
                unexpected,
            })
        };

        match self.arrays.iter().find_map(mismatch_of) {
            Some(mismatch) => Err(mismatch),
            None => Ok(()),
        }
    }
}

/// The `indices` that `sorted`, in ascending order, does not hold.
fn absent_from(indices: &[u64], sorted: &[u64]) -> Vec<u64> {
    indices
        .iter()
        .copied()
        .filter(|index| sorted.binary_search(index).is_err())
        .collect()
}

impl fmt::Display for InvalidSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Instantiate(e) => write!(f, "{e}"),
            Self::NoOutputs => write!(f, "spec declares no output equations to check"),
        }
    }
}

impl std::error::Error for InvalidSpec {}
